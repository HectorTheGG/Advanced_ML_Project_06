#!/usr/bin/env python3
"""
Plot image embeddings in 2D together with the decision regions of the
model's image classifier head.

Architecture-independent: the only thing taken from the checkpoint is the
linear classifier head (`image_head.mlp.0.{weight,bias}`), so this works for
the Base_Base AudioEncoder-style model, the LoRA-ResNet18 model, or anything
else whose head is a single Linear layer on top of L2-normalised embeddings.

Inputs
------
- test_image_embeddings.json produced by the embedding script:
      {"image_name": [[embedding...], "class_name"], ...}
- the checkpoint (for the classifier head only)
- name2idx.pkl (class name -> head output index)

Methods
-------
pca  : EXACT slice. PCA is invertible, so every pixel (x, y) of the plot is
       mapped back to a 512-d point (mean + x*PC1 + y*PC2), re-normalised onto
       the unit sphere (the head only ever sees unit vectors) and classified
       by the real head. The coloured regions are therefore the true decision
       regions of the model, restricted to the 2D plane spanned by PC1/PC2.
umap / tsne : NOT invertible. The regions are a SURROGATE: a kNN is fit on the
       2D coordinates using the model's *predictions* (not the ground truth)
       as labels. It shows where the model's predictions live in the map, not
       the true decision surface.

Usage
-----
python plot_decision_boundary.py --method pca
python plot_decision_boundary.py --method umap --annotate
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D


DEFAULT_DATASET_DIR = Path("/home/ai_aml_06/datasets")
DEFAULT_RUN_DIR = Path("/home/ai_aml_06/runs/Base_Base")
DEFAULT_CHECKPOINT = DEFAULT_RUN_DIR / "checkpoints" / "best_model.pt"
DEFAULT_EMBEDDINGS = DEFAULT_RUN_DIR / "test_image_embeddings.json"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_label_mapping(path):
    with open(path, "rb") as f:
        label2idx = pickle.load(f)
    if not isinstance(label2idx, dict):
        raise TypeError(f"Expected {path} to contain a dict {{class_name: index}}.")
    return label2idx


def load_embeddings(json_path, label2idx):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    names, vectors, class_names = [], [], []
    for name, (embedding, class_name) in data.items():
        names.append(name)
        vectors.append(embedding)
        class_names.append(class_name)

    X = np.asarray(vectors, dtype=np.float32)
    unknown = sorted(set(class_names) - set(label2idx))
    if unknown:
        raise ValueError(f"Classes in the JSON missing from name2idx.pkl: {unknown}")
    y = np.array([label2idx[c] for c in class_names], dtype=np.int64)
    return names, X, y


def load_classifier_head(checkpoint_path, head_name="image_head"):
    """Return (W [n_classes, dim], b [n_classes]) as float32 numpy arrays."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    # Tolerate DataParallel / compiled prefixes.
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    w_key, b_key = f"{head_name}.mlp.0.weight", f"{head_name}.mlp.0.bias"
    if w_key not in state or b_key not in state:
        head_keys = [k for k in state if "head" in k]
        raise KeyError(f"Could not find {w_key}/{b_key}. Head-like keys: {head_keys}")

    W = state[w_key].float().numpy()
    b = state[b_key].float().numpy()
    return W, b


# ---------------------------------------------------------------------------
# Classifier + projection
# ---------------------------------------------------------------------------

def l2_normalize(x, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def predict(embeddings, W, b):
    """Class indices the head would output. Embeddings are re-normalised
    because the encoder always feeds the head unit-length vectors."""
    logits = l2_normalize(embeddings) @ W.T + b
    return logits.argmax(axis=1)


def reduce_to_2d(X, method, seed):
    """Returns (Z [N,2], reducer-or-None, description string)."""
    if method == "pca":
        from sklearn.decomposition import PCA

        reducer = PCA(n_components=2, random_state=seed)
        Z = reducer.fit_transform(X)
        var = reducer.explained_variance_ratio_
        return Z, reducer, f"PCA (PC1 {var[0]:.1%}, PC2 {var[1]:.1%} of variance)"

    if method == "umap":
        try:
            import umap
        except ImportError as e:
            raise ImportError("method 'umap' requires: pip install umap-learn") from e
        reducer = umap.UMAP(n_components=2, metric="cosine", random_state=seed)
        return reducer.fit_transform(X), None, "UMAP (cosine)"

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = float(min(30, max(5, (len(X) - 1) / 3)))
        Z = TSNE(
            n_components=2, init="pca", metric="cosine",
            perplexity=perplexity, random_state=seed,
        ).fit_transform(X)
        return Z, None, f"t-SNE (perplexity {perplexity:.0f})"

    raise ValueError(f"Unknown method: {method}")


def compute_regions(Z, X, W, b, reducer, method, resolution, margin=0.08,
                    chunk=20000, knn_k=15):
    """Classify every pixel of a 2D grid. Returns (xx, yy, label_grid, fidelity)."""
    span = Z.max(axis=0) - Z.min(axis=0)
    lo, hi = Z.min(axis=0) - margin * span, Z.max(axis=0) + margin * span
    xs = np.linspace(lo[0], hi[0], resolution)
    ys = np.linspace(lo[1], hi[1], resolution)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]

    model_pred = predict(X, W, b)  # what the head says for the real embeddings

    if method == "pca":
        labels = np.empty(len(grid), dtype=np.int64)
        for i in range(0, len(grid), chunk):
            labels[i:i + chunk] = predict(reducer.inverse_transform(grid[i:i + chunk]), W, b)
        # How faithful is the 2D slice? Classify each point *as seen in the
        # plane* (its off-plane residual is discarded) and compare with the
        # head's real prediction on the full embedding.
        slice_pred = predict(reducer.inverse_transform(Z), W, b)
        fidelity = float((slice_pred == model_pred).mean())
    else:
        from sklearn.neighbors import KNeighborsClassifier

        knn = KNeighborsClassifier(n_neighbors=knn_k).fit(Z, model_pred)
        labels = knn.predict(grid)
        fidelity = float(knn.score(Z, model_pred))  # training agreement (optimistic)

    return xx, yy, labels.reshape(xx.shape), fidelity


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_colors(n_classes, seed):
    if n_classes <= 10:
        colors = plt.get_cmap("tab10")(np.arange(n_classes))
    elif n_classes <= 20:
        colors = plt.get_cmap("tab20")(np.arange(n_classes))
    else:
        colors = plt.get_cmap("gist_rainbow")(np.linspace(0, 1, n_classes, endpoint=False))
        colors = colors[np.random.default_rng(seed).permutation(n_classes)]
    return colors


def plot_embeddings_with_decision_boundary(
    embeddings_json,
    checkpoint,
    labels_path,
    output_path,
    method="pca",
    head_name="image_head",
    resolution=300,
    annotate=False,
    seed=42,
    show_legend=None,
):
    """Reduce embeddings to 2D, draw the classifier's decision regions
    behind them, and save the figure. Returns a dict with the results."""
    label2idx = load_label_mapping(labels_path)
    idx2name = {v: k for k, v in label2idx.items()}
    names, X, y_true = load_embeddings(embeddings_json, label2idx)
    W, b = load_classifier_head(checkpoint, head_name)

    n_classes, dim = W.shape
    if X.shape[1] != dim:
        raise ValueError(
            f"Embedding dim {X.shape[1]} != classifier input dim {dim}. "
            "The JSON and the checkpoint come from different models."
        )
    if len(label2idx) != n_classes:
        raise ValueError(f"name2idx has {len(label2idx)} classes, head has {n_classes}.")

    y_pred = predict(X, W, b)
    accuracy = float((y_pred == y_true).mean())
    wrong = y_pred != y_true

    Z, reducer, method_desc = reduce_to_2d(X, method, seed)
    xx, yy, region, fidelity = compute_regions(
        Z, X, W, b, reducer, method, resolution
    )

    colors = make_colors(n_classes, seed)
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(12, 9))

    # Decision regions + boundaries.
    ax.pcolormesh(xx, yy, region, cmap=cmap, vmin=-0.5, vmax=n_classes - 0.5,
                  alpha=0.28, shading="auto", rasterized=True)
    ax.contour(xx, yy, region, levels=np.arange(-0.5, n_classes, 1.0),
               colors="k", linewidths=0.6, alpha=0.7)

    # Embeddings, coloured by TRUE class.
    ax.scatter(Z[:, 0], Z[:, 1], c=colors[y_true], s=26,
               edgecolors="white", linewidths=0.4, zorder=3)
    # Misclassified points get a black cross on top.
    ax.scatter(Z[wrong, 0], Z[wrong, 1], marker="x", c="k", s=34,
               linewidths=1.1, zorder=4)

    if annotate:
        for c in np.unique(y_true):
            cx, cy = np.median(Z[y_true == c], axis=0)
            ax.text(cx, cy, idx2name[c], fontsize=8, weight="bold", ha="center",
                    va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

    present = np.unique(y_true)
    if show_legend is None:
        show_legend = len(present) <= 20
    if show_legend:
        handles = [Line2D([], [], marker="o", ls="", color=colors[c], label=idx2name[c])
                   for c in present]
        handles.append(Line2D([], [], marker="x", ls="", color="k", label="misclassified"))
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  frameon=False)

    if method == "pca":
        region_note = "exact decision regions on the PC1/PC2 plane"
        fid_label = "slice fidelity"
    else:
        region_note = "SURROGATE regions: kNN fit on model predictions"
        fid_label = "kNN agreement"
    ax.set_title(
        f"{method_desc}\n{region_note}\n"
        f"accuracy {accuracy:.1%} | {int(wrong.sum())}/{len(y_true)} misclassified | "
        f"{fid_label} {fidelity:.1%}",
        fontsize=10,
    )
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Method: {method_desc}")
    print(f"Accuracy on plotted embeddings: {accuracy:.2%}")
    print(f"{fid_label}: {fidelity:.2%}")
    print(f"Saved figure to: {output_path}")

    return {
        "names": names, "coords_2d": Z, "y_true": y_true, "y_pred": y_pred,
        "accuracy": accuracy, "fidelity": fidelity,
    }


def main():
    p = argparse.ArgumentParser(
        description="Plot 2D embeddings with the classifier's decision regions."
    )
    p.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--labels", type=Path, default=DEFAULT_DATASET_DIR / "name2idx.pkl")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--method", choices=["pca", "umap", "tsne"], default="pca")
    p.add_argument("--head", default="image_head")
    p.add_argument("--resolution", type=int, default=300)
    p.add_argument("--annotate", action="store_true",
                   help="write class names at each class's median position")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    for path in (args.embeddings, args.checkpoint, args.labels):
        if not path.exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")

    output = args.output or args.embeddings.parent / f"decision_boundary_{args.method}.png"
    plot_embeddings_with_decision_boundary(
        embeddings_json=args.embeddings,
        checkpoint=args.checkpoint,
        labels_path=args.labels,
        output_path=output,
        method=args.method,
        head_name=args.head,
        resolution=args.resolution,
        annotate=args.annotate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
    """python plot_decision_boundary.py --method pca"""
