"""Class-centroid analysis of image/audio embeddings in a shared space.

Usage (from the repo root):
    python centroid_analysis.py --inspect                 # check what is read
    python centroid_analysis.py                           # analyse every model
    python centroid_analysis.py --pair "dog barking" "cat meowing"
    python centroid_analysis.py --split val               # another split
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 20_000


# ---------------------------------------------------------------- loading
# Expected: <split>_image_embeddings.json and <split>_audio_embeddings.json, each
# {"<id>_<class name>": [vector, extra], ...}
def load_json(path):
    with open(path) as f:
        d = json.load(f)
    vectors, labels, ids = [], [], []
    for key, value in d.items():
        # value is [vector, something else]; also accept a bare vector
        vector = value[0] if isinstance(value[0], list) else value
        vectors.append(np.asarray(vector, dtype=np.float32).ravel())
        labels.append(str(value[1]).strip())
        ids.append(key)
    return np.stack(vectors), np.array(labels), np.array(ids), next(iter(d.values()))


def get_data(folder, split):
    data = {}
    for mod in ("image", "audio"):
        path = folder / f"{split}_{mod}_embeddings.json"
        if not path.is_file():
            raise KeyError(f"missing {path.name}")
        data[mod] = load_json(path)
    di, da = data["image"][0].shape[1], data["audio"][0].shape[1]
    if di != da:
        raise ValueError(f"different dimensions: image {di}, audio {da}")
    return data


def inspect(data):
    for mod, (x, y, ids, first) in data.items():
        extra = first[1] if isinstance(first[0], list) and len(first) > 1 else None
        print(f"  {mod}: {len(x)} vectors of size {x.shape[1]}, {len(set(y))} classes")
        print(f"    example key: {str(ids[0])!r} -> class {str(y[0])!r}")
        print(f"    second item of the value: {str(extra)[:80]!r}")


# ---------------------------------------------------------------- maths
def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def chunks(x):
    for s in range(0, len(x), CHUNK):
        yield s, unit(x[s:s + CHUNK])


def centroids(x, y, classes):
    index = {c: i for i, c in enumerate(classes)}
    yi = np.array([index.get(c, -1) for c in y])
    sums = np.zeros((len(classes), x.shape[1]), dtype=np.float64)
    for s, b in chunks(x):
        t = yi[s:s + len(b)]
        np.add.at(sums, t[t >= 0], b[t >= 0])
    return unit(sums), yi


def sample_stats(x, yi, own, other):
    """Compactness and nearest-centroid accuracy (same and other modality)."""
    sim = acc = cross = n = 0
    for s, b in chunks(x):
        t = yi[s:s + len(b)]
        b, t = b[t >= 0], t[t >= 0]
        sims = b @ own.T
        sim += sims[np.arange(len(t)), t].sum()
        acc += (sims.argmax(1) == t).sum()
        cross += ((b @ other.T).argmax(1) == t).sum()
        n += len(t)
    return sim / n, acc / n, cross / n


def angles(a, b):
    return np.arccos(np.clip(a @ b.T, -1, 1))


def middle_classes(C, i, j, k):
    """Classes closest to the halfway point between classes i and j."""
    d = angles(unit(C[i] + C[j]), C)
    d[[i, j]] = np.inf
    return np.argsort(d)[:min(k, len(C) - 2)]


def detour(C, i, j, m):
    """1.0 means m lies exactly on the path i -> j; larger means further off it."""
    return (angles(C[i], C[m]) + angles(C[m], C[j])) / max(angles(C[i], C[j]), 1e-6)


def middle_samples(x, yi, ids, C, i, j, classes, k):
    mid = unit(C[i] + C[j])
    sims = np.concatenate([b @ mid for _, b in chunks(x)])
    sims[yi < 0] = -np.inf
    top = np.argsort(sims)[::-1][:k]
    return [{"row": int(r), "id": "" if ids is None else str(ids[r]),
             "class": classes[yi[r]], "cos_to_midpoint": float(sims[r])} for r in top]


def ranks(v):
    return pd.Series(v).rank().to_numpy()


# ---------------------------------------------------------------- plots
def plot(Ci, Ca, classes, out, method):
    import plotly.graph_objects as go
    X = np.vstack([Ci, Ca])
    n = len(classes)
    for dim in (2, 3):
        if method == "umap":
            import umap
            Z = umap.UMAP(n_components=dim, metric="cosine", random_state=0,
                          n_neighbors=min(15, len(X) - 1)).fit_transform(X)
        elif method == "tsne":
            from sklearn.manifold import TSNE
            Z = TSNE(n_components=dim, metric="cosine", init="random", random_state=0,
                     perplexity=min(30, (len(X) - 1) / 3)).fit_transform(X)
        else:                                   # PCA
            Xc = X - X.mean(0)
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            Z = Xc @ Vt[:dim].T
        Scatter = go.Scatter if dim == 2 else go.Scatter3d
        axes = "xyz"[:dim]
        fig = go.Figure()
        # grey line joining the image and audio centroid of each class
        pts = [np.concatenate([[Z[c, d], Z[n + c, d], np.nan] for c in range(n)])
               for d in range(dim)]
        fig.add_trace(Scatter(**dict(zip(axes, pts)), mode="lines", name="same class",
                              line=dict(color="lightgrey"), hoverinfo="skip"))
        for name, part, color in [("image", Z[:n], "#1f77b4"), ("audio", Z[n:], "#ff7f0e")]:
            fig.add_trace(Scatter(**{ax: part[:, d] for d, ax in enumerate(axes)},
                                  mode="markers+text" if n <= 40 else "markers",
                                  text=classes, textposition="top center", name=name,
                                  marker=dict(color=color, size=8 if dim == 2 else 5),
                                  hovertemplate="%{text}<extra>" + name + "</extra>"))
        fig.update_layout(title=f"Class centroids ({method}, {dim}D)")
        fig.write_html(out / f"centroids_{dim}d.html", include_plotlyjs="cdn")


def heatmaps(Di, Da, classes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # same class order for both, chosen from the image distances
    order = np.arange(len(classes))
    if len(classes) > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform
        D = (Di + Di.T) / 2
        np.fill_diagonal(D, 0)
        order = leaves_list(linkage(squareform(D, checks=False), "average"))
    fig, ax = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    vmax = max(Di.max(), Da.max())
    for a, D, name in zip(ax, (Di, Da), ("image", "audio")):
        im = a.imshow(D[np.ix_(order, order)], vmin=0, vmax=vmax)
        a.set_title(f"{name}: cosine distance between centroids")
        if len(classes) <= 60:
            a.set_xticks(range(len(order)), classes[order], rotation=90, fontsize=6)
            a.set_yticks(range(len(order)), classes[order], fontsize=6)
    fig.colorbar(im, ax=ax)
    fig.savefig(out / "distances.png", dpi=180)
    plt.close(fig)

def plot_between(x, yi, ids, C, i, j, classes, a, out):
    """One picture: the in-between images, plus their position on the line A -> B."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A, B = classes[i], classes[j]
    xu = unit(x)
    mid = unit(C[i] + C[j])
    sims = xu @ mid
    sims[(yi < 0) | (yi == i) | (yi == j)] = -np.inf       # only other classes
    top = np.argsort(sims)[::-1][:min(a.n_samples, int(np.isfinite(sims).sum()))]

    dist = 1 - xu[top] @ C[[i, j]].T                        # cosine distances
    ang = angles(xu[top], C[[i, j]])
    total = max(float(angles(C[i], C[j])), 1e-6)
    pos = ang[:, 0] / np.maximum(ang.sum(1), 1e-12)         # 0 = at A, 1 = at B
    off = ang.sum(1) / total - 1                            # 0 = right on the path

    files = {}
    if a.images_dir:
        for f in Path(a.images_dir).rglob("*"):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                files[f.stem] = f

    cols = 5
    rows = max(1, -(-len(top) // cols))
    fig = plt.figure(figsize=(4 * cols, 4 + 4 * rows), layout="constrained")
    grid = fig.add_gridspec(rows + 1, cols)

    line = fig.add_subplot(grid[0, :])
    line.plot([0, 1], [0, 0], color="grey")
    line.scatter([0, 1], [0, 0], s=200, marker="s", color=["#1f77b4", "#ff7f0e"])
    line.scatter(pos, off, color="black")
    for n, (px, py) in enumerate(zip(pos, off), 1):
        line.annotate(str(n), (px, py), fontsize=10, xytext=(3, 3), textcoords="offset points")
    line.set_xticks([0, 0.5, 1], [A, "middle", B])
    line.set_ylabel("extra detour (0 = on the line)")

    for n, r in enumerate(top):
        ax = fig.add_subplot(grid[1 + n // cols, n % cols])
        ax.axis("off")
        key = str(ids[r])
        names = (key, key.rsplit("_", 1)[0], key.rsplit("_", 2)[0])
        path = next((files[s] for s in names if s in files), None)
        if path:
            ax.imshow(plt.imread(path))
        else:
            ax.text(0.5, 0.5, key, ha="center", va="center", fontsize=7, wrap=True)
        ax.set_title(f"{n + 1}. {classes[yi[r]]}\nto {A}: {dist[n, 0]:.3f}\n"
                     f"to {B}: {dist[n, 1]:.3f}", fontsize=10)

    fig.savefig(out / f"between_{A}_{B}.png".replace(" ", "-"), dpi=120)
    plt.close(fig)

def plot_journey(C, i, j, classes, mod, out):
    """Classes found on the way from A to B, with their distance to both."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A, B = classes[i], classes[j]
    w = float(angles(C[i], C[j]))
    found = []
    for t in np.linspace(0.1, 0.9, 9):
        d = angles(unit(np.sin((1 - t) * w) * C[i] + np.sin(t * w) * C[j]), C)
        d[[i, j]] = np.inf
        m = int(d.argmin())
        if m not in found:                      # list each class once, in order
            found.append(m)

    ang = angles(C[found], C[[i, j]])
    pos = ang[:, 0] / np.maximum(ang.sum(1), 1e-12)
    off = ang.sum(1) / max(w, 1e-6) - 1
    dist = 1 - C[found] @ C[[i, j]].T           # cosine distances

    fig, (top, bot) = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    top.plot([0, 1], [0, 0], color="grey")
    top.scatter([0, 1], [0, 0], s=200, marker="s", color=["#1f77b4", "#ff7f0e"])
    top.scatter(pos, off, color="black")
    for n, (px, py) in enumerate(zip(pos, off), 1):
        top.annotate(str(n), (px, py), xytext=(4, 4), textcoords="offset points")
    top.set_xticks([0, 0.5, 1], [A, "middle", B])
    top.set_ylabel("extra detour (0 = on the line)")
    top.set_title(f"{mod}: classes between '{A}' and '{B}' "
                  f"(distance between them: {1 - float(C[i] @ C[j]):.3f})")

    x = np.arange(len(found))
    for col, (name, color) in enumerate([(A, "#1f77b4"), (B, "#ff7f0e")]):
        bars = bot.bar(x + (col - 0.5) * 0.4, dist[:, col], 0.4, color=color, label=f"to {name}")
        bot.bar_label(bars, fmt="%.3f", fontsize=7)
    bot.set_xticks(x, [f"{n}. {classes[m]}" for n, m in enumerate(found, 1)],
                   rotation=30, ha="right")
    bot.set_ylabel("cosine distance")
    bot.legend()

    fig.savefig(out / f"journey_{mod}.png", dpi=150)
    plt.close(fig)

def mfcc_to_wav(src, dst):
    """Rebuild approximate audio from a saved torchaudio MFCC."""
    import librosa
    import soundfile as sf
    import torch

    obj = torch.load(src, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        obj = next(v for v in obj.values() if hasattr(v, "shape"))
    m = np.squeeze(obj.float().numpy())
    if m.ndim == 3:                      # several channels: keep the first
        m = m[0]
    if m.shape[0] != 40:                 # make it (40, frames)
        m = m.T

    mel = librosa.feature.inverse.mfcc_to_mel(m, n_mels=128)
    y = librosa.feature.inverse.mel_to_audio(
        mel, sr=16000, n_fft=1024, hop_length=512, win_length=1024,
        htk=True, norm=None, n_iter=100)

    dst.parent.mkdir(exist_ok=True)
    sf.write(dst, 0.9 * y / (np.abs(y).max() + 1e-9), 16000)

def save_journey_samples(x, yi, ids, C, i, j, classes, mod, folder, out):
    """One example per class on the way A -> B: a picture grid or copied audio files."""
    import shutil
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = float(angles(C[i], C[j]))
    path_classes = [i]
    for t in np.linspace(0.1, 0.9, 9):
        d = angles(unit(np.sin((1 - t) * w) * C[i] + np.sin(t * w) * C[j]), C)
        d[[i, j]] = np.inf
        m = int(d.argmin())
        if m not in path_classes:
            path_classes.append(m)
    path_classes.append(j)

    exts = (".jpg", ".jpeg", ".png") if mod == "image" else (".wav", ".mp3", ".flac", ".ogg", ".m4a")
    if mod == "image":
        files = {f.stem: f for f in Path(folder).rglob("*") if f.suffix.lower() in exts}
    else:   # audio files may have no extension
        files = {f.name if not f.suffix else f.stem: f for f in Path(folder).rglob("*")
                 if f.is_file() and f.suffix.lower() in exts + ("",)}

    picks = []
    for c in path_classes:
        rows = np.where(yi == c)[0]
        rows = rows[np.argsort(unit(x[rows]) @ C[c])[::-1]]    # most typical first
        found = None
        for r in rows:
            key = str(ids[r])
            names = (key, key.rsplit("_", 1)[0], key.rsplit("_", 2)[0])
            found = next((files[s] for s in names if s in files), None)
            if found:
                break
        picks.append((classes[c], found))

    print(f"    {mod} journey: " + " -> ".join(str(n) for n, _ in picks))
    print(f"    {mod} files found: {sum(f is not None for _, f in picks)}/{len(picks)}")

    if mod == "image":
        fig, axes = plt.subplots(1, len(picks), figsize=(3 * len(picks), 3.5),
                                 layout="constrained", squeeze=False)
        for n, (ax, (name, f)) in enumerate(zip(axes[0], picks), 1):
            ax.axis("off")
            ax.set_title(f"{n}. {name}", fontsize=10)
            if f:
                ax.imshow(plt.imread(f))
        fig.savefig(out / "journey_images.png", dpi=150)
        plt.close(fig)
    else:
        dest = out / "journey_audio"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir()
        for n, (name, f) in enumerate(picks, 1):
            if f:
                head = f.read_bytes()[:12]
                ext = f.suffix or (".wav" if head[:4] == b"RIFF" else
                                   ".flac" if head[:4] == b"fLaC" else
                                   ".ogg" if head[:4] == b"OggS" else
                                   ".mp3" if head[:3] == b"ID3" else
                                   ".m4a" if head[4:8] == b"ftyp" else "")
                mfcc_to_wav(f, out / "journey_audio_wav" / f"{n:02d}_{name}.wav".replace(" ", "-"))

# ---------------------------------------------------------------- per model
def analyse(name, data, a):
    base = Path(a.out)
    if a.pair:
        base = base / "comparisons" / f"{a.pair[0]}_{a.pair[1]}".replace(" ", "-")
    out = base / name
    out.mkdir(parents=True, exist_ok=True)
    (xi, yi_raw, idi, _), (xa, ya_raw, ida, _) = data["image"], data["audio"]
    classes = np.array(sorted(set(yi_raw) & set(ya_raw)))
    n = len(classes)
    if n < 3:
        raise ValueError(f"only {n} classes shared by images and audios; check the label keys")

    Ci, yi = centroids(xi, yi_raw, classes)
    Ca, ya = centroids(xa, ya_raw, classes)
    Di, Da = 1 - Ci @ Ci.T, 1 - Ca @ Ca.T
    S = Ci @ Ca.T                               # image centroid vs audio centroid
    k = min(a.k, n - 2)

    si, acc_i, cross_i = sample_stats(xi, yi, Ci, Ca)
    sa, acc_a, cross_a = sample_stats(xa, ya, Ca, Ci)

    upper = np.triu_indices(n, 1)
    corr = np.corrcoef(ranks(Di[upper]), ranks(Da[upper]))[0, 1]

    # per class: neighbours and cross-modal match
    rows = []
    for c in range(n):
        ni = [m for m in np.argsort(Di[c]) if m != c][:k]
        na = [m for m in np.argsort(Da[c]) if m != c][:k]
        rows.append({
            "class": classes[c],
            "n_images": int((yi == c).sum()), "n_audios": int((ya == c).sum()),
            "image_audio_cos": float(S[c, c]),
            "audio_rank_for_image": int((S[c] > S[c, c]).sum()) + 1,
            "neighbour_overlap": len(set(ni) & set(na)) / k,
            "image_neighbours": " | ".join(classes[ni]),
            "audio_neighbours": " | ".join(classes[na]),
        })
    per_class = pd.DataFrame(rows)
    per_class.to_csv(out / "per_class.csv", index=False)

    # pairs: which classes sit in the middle, and do both modalities agree?
    pairs = list(itertools.combinations(range(n), 2))
    if len(pairs) > a.max_pairs:
        chosen = np.random.default_rng(0).choice(len(pairs), a.max_pairs, replace=False)
        pairs = [pairs[p] for p in chosen]
    rows = []
    for i, j in pairs:
        mi, ma = middle_classes(Ci, i, j, k), middle_classes(Ca, i, j, k)
        rows.append({
            "class_a": classes[i], "class_b": classes[j],
            "image_middle": " | ".join(classes[mi]),
            "audio_middle": " | ".join(classes[ma]),
            "overlap": len(set(mi) & set(ma)) / k,
            "image_detour_top1": float(detour(Ci, i, j, mi[0])),
            "audio_detour_top1": float(detour(Ca, i, j, ma[0])),
        })
    between = pd.DataFrame(rows)
    between.to_csv(out / "between_pairs.csv", index=False)

    if a.pair:
        missing = [p for p in a.pair if p not in classes]
        if missing:
            raise ValueError(f"unknown class {missing}. Available: {[str(c) for c in classes[:30]]}")
        i, j = (int(np.where(classes == p)[0][0]) for p in a.pair)
        print(f"  Between '{a.pair[0]}' and '{a.pair[1]}':")
        pair_dir = out
        plot_journey(Ci, i, j, classes, "image", pair_dir)
        plot_journey(Ca, i, j, classes, "audio", pair_dir)
        samples = []
        for mod, x, y, ids, C in [("image", xi, yi, idi, Ci), ("audio", xa, ya, ida, Ca)]:
            mids = middle_classes(C, i, j, k)
            print(f"    {mod} classes: " +
                  ", ".join(f"{classes[m]} (detour {detour(C, i, j, m):.2f})" for m in mids))
            found = middle_samples(x, y, ids, C, i, j, classes, a.n_samples)
            samples += [{"modality": mod, **s} for s in found]
        pd.DataFrame(samples).to_csv(out / f"middle_{a.pair[0]}_{a.pair[1]}.csv".replace(" ", "-"), index=False)
        save_journey_samples(xi, yi, idi, Ci, i, j, classes, "image", a.images_dir, pair_dir)
        save_journey_samples(xa, ya, ida, Ca, i, j, classes, "audio", a.audio_dir, pair_dir)

    heatmaps(Di, Da, classes, out)
    plot(Ci, Ca, classes, out, a.method)
    np.savez(out / "centroids.npz", classes=classes, image=Ci, audio=Ca)

    other = ~np.eye(n, dtype=bool)
    return {
        "model": name, "classes": n,
        "img_compactness": si, "aud_compactness": sa,
        "img_acc": acc_i, "aud_acc": acc_a,
        "img_to_audio_acc": cross_i, "audio_to_img_acc": cross_a,
        "same_class_cross_cos": float(S.diagonal().mean()),
        "diff_class_cross_cos": float(S[other].mean()),
        "distance_rank_corr": float(corr),
        "neighbour_overlap": float(per_class.neighbour_overlap.mean()),
        "middle_overlap": float(between.overlap.mean()),
        "middle_overlap_chance": k / (n - 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=str(Path(__file__).resolve().parent.parent / "runs"))
    p.add_argument("--images-dir",default=str(Path(__file__).resolve().parent.parent / "datasets" / "test"),help="folder with the image files")
    p.add_argument("--audio-dir",default=str(Path(__file__).resolve().parent.parent / "datasets" / "audio"),help="folder with the audio files")
    p.add_argument("--out", default="centroid_results")
    p.add_argument("--models", nargs="*", help="model folder names (default: all)")
    p.add_argument("--split", default="test")
    p.add_argument("--inspect", action="store_true", help="only show what is read")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"))
    p.add_argument("--k", type=int, default=5, help="neighbours / middle classes to compare")
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--max-pairs", type=int, default=5000)
    p.add_argument("--method", choices=["pca", "umap", "tsne"], default="pca")
    a = p.parse_args()

    runs = Path(a.runs)
    if not runs.is_dir():
        raise SystemExit(f"folder not found: {runs.resolve()}")
    summary = []
    for folder in sorted(d for d in runs.iterdir() if d.is_dir()):
        if a.models and folder.name not in a.models:
            continue
        print(f"\n=== {folder.name} ===")
        try:
            data = get_data(folder, a.split)
            if a.inspect:
                inspect(data)
            else:
                summary.append(analyse(folder.name, data, a))
        except (KeyError, ValueError) as e:
            print(f"  [skipped] {e}")

    if summary:
        table = pd.DataFrame(summary)
        base = Path(a.out)
        if a.pair:
            base = base / "comparisons" / f"{a.pair[0]}_{a.pair[1]}".replace(" ", "-")
        base.mkdir(parents=True, exist_ok=True)
        table.to_csv(base / "summary.csv", index=False)
        print("\n" + table.set_index("model").T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()