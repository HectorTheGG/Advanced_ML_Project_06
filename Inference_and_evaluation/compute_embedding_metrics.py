#!/usr/bin/env python3
"""
Embedding-quality metrics on the TEST split for one trained AudioImageModel.

Pipeline
--------
1. Load the image embeddings already saved by the embedding script
   (test_image_embeddings.json: {image_stem: [embedding, class_name]}).
2. For every image, find its audio file via (num_audio, label) parsed from the
   image name  <video_id>_<frame>_<num_audio>_<label>  and the audio file name
   <num_audio>_<label>_<padding_start>[.ext].
3. Embed those audios with the checkpoint's audio_encoder (only the audio
   encoder is rebuilt, so this works for any run whose audio encoder matches
   the AudioEncoder below, e.g. Base_Base and the LoRA-ResNet18 run).
4. Compute the metrics and write test_metrics.json, test_metrics_per_class.csv
   and test_audio_embeddings.json next to the run.

Metrics (all on L2-normalised embeddings, so distances lie in [0, 2])
---------------------------------------------------------------------
Modality gap          ||mean(image) - mean(audio)||  (Liang et al., 2022), plus
                      the same per class, the cosine between the two means, and
                      the gap relative to the mean inter-class distance.
Intra-class variance  per class and modality: mean ||x - class_centroid||^2.
Inter-class distance  Euclidean distance between class centroids (mean, min,
                      mean distance to the nearest other class, closest pairs),
                      plus a separation ratio = mean inter-class distance /
                      sqrt(mean intra-class variance).
Cross-modal cosine    image_i . audio_i for matched pairs, compared with other
                      same-class pairs and different-class pairs.
NN purity             for each embedding, the fraction of its k nearest
                      neighbours (cosine) with the same label. Reported within
                      image space, within audio space, image->audio,
                      audio->image, and in the pooled image+audio space (with
                      the fraction of neighbours from the other modality).

AUDIO FORMAT: the files in datasets/audio are extension-less torch.save'd
MFCC tensors of shape (1, 40, 313) (16 kHz, 10 s, n_fft 1024, hop 512, 40 MFCC),
named <num_audio>_<label>_<padding_start>. They are loaded as stored. If
training also normalised them, pass --audio-mean/--audio-std. The script prints
the image-head and audio-head accuracy as a check: if the audio accuracy is
near chance, the audio input does not match what the model saw in training.

Usage
-----
python compute_embedding_metrics.py
python compute_embedding_metrics.py --run-dir /home/ai_aml_06/runs/LoRA-ResNet18-10Frozen_Base_r8
python compute_embedding_metrics.py --k 1 5 20 --reuse-audio
"""

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


DEFAULT_DATASET_DIR = Path("/home/ai_aml_06/datasets")
DEFAULT_RUN_DIR = Path("/home/ai_aml_06/runs/Base_Base")

AUDIO_EXTS = (".npy", ".npz", ".pt", ".pth", ".png", ".jpg", ".jpeg",
              ".wav", ".mp3", ".flac", ".ogg", ".m4a")
WAVEFORM_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


# ---------------------------------------------------------------------------
# Names, files and pairing
# ---------------------------------------------------------------------------

def split_known_ext(name):
    """Strip a known audio/image extension. Not Path.suffix: labels such as
    'bee, wasp, etc. buzzing' contain dots, so an extension-less file would
    otherwise lose part of its label."""
    low = name.lower()
    for ext in AUDIO_EXTS:
        if low.endswith(ext):
            return name[: -len(ext)], ext
    return name, ""


def norm_id(text):
    text = text.strip()
    return (text.lstrip("0") or "0") if text.isdigit() else text


def parse_image_key(key):
    """<video_id>_<frame>_<num_audio>_<label> -> (num_audio, label).
    Parsed from the right because video ids may contain underscores."""
    parts = key.rsplit("_", 3)
    if len(parts) != 4:
        raise ValueError(
            f"Cannot parse image name '{key}' as "
            "<video_id>_<frame>_<num_audio>_<label>."
        )
    return norm_id(parts[2]), parts[3]


def index_audio_files(audio_dir):
    """{(num_audio, label): [paths]} from <num_audio>_<label>_<padding_start>."""
    index = defaultdict(list)
    for path in sorted(audio_dir.rglob("*")):
        if not path.is_file():
            continue
        stem, _ = split_known_ext(path.name)
        if "_" not in stem:
            continue
        num, rest = stem.split("_", 1)
        label = rest.rsplit("_", 1)[0] if "_" in rest else rest
        index[(norm_id(num), label)].append(path)
    return index


def match_audio(keys, class_names, audio_index):
    """Audio path per image (None where missing)."""
    paths, n_multi = [], 0
    for key, cls in zip(keys, class_names):
        num, label = parse_image_key(key)
        if label != cls:
            raise ValueError(
                f"Label in image name ('{label}') differs from the JSON class "
                f"('{cls}') for '{key}'."
            )
        candidates = audio_index.get((num, label), [])
        if len(candidates) > 1:
            n_multi += 1
        paths.append(candidates[0] if candidates else None)
    if n_multi:
        print(f"Note: {n_multi} images had several audio files for the same "
              "(num_audio, label); the first (sorted) was used.")
    return paths


# ---------------------------------------------------------------------------
# Loading embeddings / checkpoint
# ---------------------------------------------------------------------------

def load_label_mapping(path):
    with open(path, "rb") as f:
        label2idx = pickle.load(f)
    if not isinstance(label2idx, dict):
        raise TypeError(f"Expected {path} to contain a dict {{class_name: index}}.")
    return label2idx


def load_image_embeddings(json_path, label2idx):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    keys, vectors, class_names = [], [], []
    for key, (embedding, class_name) in data.items():
        keys.append(key)
        vectors.append(embedding)
        class_names.append(class_name)
    unknown = sorted(set(class_names) - set(label2idx))
    if unknown:
        raise ValueError(f"Classes in the JSON missing from name2idx.pkl: {unknown[:10]}")
    y = np.array([label2idx[c] for c in class_names], dtype=np.int64)
    return keys, np.asarray(vectors, dtype=np.float32), class_names, y


def build_audio_encoder(embedding_dim):
    """AudioEncoder copied from the training code (kept inside a function so
    the metric code above/below does not need torch)."""
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualBlock(nn.Module):
        def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                   stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                                   stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            self.dropout = nn.Dropout2d(dropout)
            if stride != 1 or in_channels != out_channels:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1,
                              stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x):
            identity = self.shortcut(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.dropout(out)
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    class AudioEncoder(nn.Module):
        def __init__(self, embedding_dim=1024, dropout=0.3, in_channels=1):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
            self.layer1 = nn.Sequential(
                ResidualBlock(64, 128, stride=2, dropout=dropout),
                ResidualBlock(128, 128, dropout=dropout),
            )
            self.layer2 = nn.Sequential(
                ResidualBlock(128, 256, stride=2, dropout=dropout),
                ResidualBlock(256, 256, dropout=dropout),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.projection = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(512, embedding_dim),
            )

        def forward(self, x):
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.pool(x)
            x = self.projection(x)
            return F.normalize(x, p=2, dim=-1)

    return AudioEncoder(embedding_dim)


def load_audio_model(checkpoint_path, device):
    """Rebuild ONLY the audio encoder from the checkpoint, and return the two
    classifier heads (numpy) for sanity checks."""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "config"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint lacks '{key}'. Keys: {list(checkpoint.keys())}")
    state = {k.replace("module.", "", 1): v
             for k, v in checkpoint["model_state_dict"].items()}
    config = checkpoint["config"]
    embedding_dim, n_classes = int(config["embedding_dim"]), int(config["n_classes"])

    prefix = "audio_encoder."
    enc_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not enc_state:
        raise KeyError("No 'audio_encoder.*' weights in the checkpoint.")

    model = build_audio_encoder(embedding_dim).to(device)
    try:
        model.load_state_dict(enc_state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            "The checkpoint's audio encoder does not match the AudioEncoder in "
            "this script (different architecture?). Update build_audio_encoder."
            f"\n{e}"
        ) from e
    model.eval()

    heads = {}
    for name in ("image_head", "audio_head"):
        w, b = f"{name}.mlp.0.weight", f"{name}.mlp.0.bias"
        heads[name] = ((state[w].float().cpu().numpy(), state[b].float().cpu().numpy())
                       if w in state and b in state else None)

    info = dict(embedding_dim=embedding_dim, n_classes=n_classes,
                epoch=checkpoint.get("epoch"), val_loss=checkpoint.get("val_loss"))
    print(f"Loaded audio encoder from {checkpoint_path} | epoch {info['epoch']} | "
          f"val loss {info['val_loss']} | dim {embedding_dim} | classes {n_classes}")
    return model, heads, info


# ---------------------------------------------------------------------------
# AUDIO PREPROCESSING  (must match the training Dataset; edit as needed)
# ---------------------------------------------------------------------------

def waveform_to_spectrogram(path):
    raise NotImplementedError(
        f"'{path.name}' is a waveform. Put the exact transform used in training "
        "(sample rate, mel/STFT settings, log scaling, padding/cropping) in "
        "waveform_to_spectrogram() and return a (H, W) or (1, H, W) array."
    )


def read_array_file(path):
    """Read a file written with torch.save (your extension-less MFCC files) and
    fall back to numpy for a raw .npy that has no extension. torch is tried
    first: a torch-saved file is a zip archive, which np.load would mistake for
    an .npz."""
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as torch_err:
        try:
            return np.load(path, allow_pickle=False)
        except Exception:
            raise ValueError(
                f"Could not read '{path.name}' with torch.load ({torch_err}) "
                "or np.load."
            ) from torch_err
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj)


def load_audio_array(path, mean=None, std=None):
    """Return a float32 array of shape (1, H, W). For your dataset this is the
    stored (1, 40, 313) MFCC tensor, loaded as-is (no waveform processing).
    Optional (x - mean) / std if --audio-mean/--audio-std are given."""
    _, ext = split_known_ext(path.name)
    if ext in WAVEFORM_EXTS:
        arr = waveform_to_spectrogram(path)
    elif ext in (".png", ".jpg", ".jpeg"):
        from torchvision.io import decode_image, ImageReadMode
        arr = decode_image(str(path), mode=ImageReadMode.GRAY).float().numpy() / 255.0
    elif ext == ".npz":
        with np.load(path) as z:
            arr = z[z.files[0]]
    elif ext == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:  # no extension (torch.save'd tensor, as in your dataset), .pt, .pth
        arr = read_array_file(path)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and arr.shape[-1] == 1 and arr.shape[0] != 1:
        arr = arr.transpose(2, 0, 1)
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"{path.name}: expected (H, W) or (1, H, W), got {arr.shape}")
    if mean is not None:
        arr = (arr - mean) / (std if std else 1.0)
    return arr


def embed_audios(model, paths, device, batch_size, workers, mean, std):
    import torch
    from torch.utils.data import Dataset, DataLoader

    class AudioDataset(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return torch.from_numpy(load_audio_array(paths[i], mean, std))

    loader = DataLoader(AudioDataset(), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=(device.type == "cuda"))
    out = []
    with torch.inference_mode():
        try:
            for i, batch in enumerate(loader):
                out.append(model(batch.to(device, non_blocking=True)).cpu().numpy())
                if (i + 1) % 20 == 0:
                    print(f"  embedded {min((i + 1) * batch_size, len(paths))}/{len(paths)} audios")
        except RuntimeError as e:
            if "equal size" in str(e) or "stack" in str(e):
                raise RuntimeError(
                    "Audio arrays have different shapes, so they cannot be batched. "
                    "Training probably padded/cropped them to a fixed size; do the "
                    f"same in load_audio_array().\n{e}"
                ) from e
            raise
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Metrics (numpy only)
# ---------------------------------------------------------------------------

def l2_normalize(x, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def head_accuracy(X, W, b, y):
    return float(((l2_normalize(X) @ W.T + b).argmax(1) == y).mean())


def class_stats(X, yc, n_cls):
    """Centroids [C,D], counts [C], intra-class variance [C] (float64)."""
    counts = np.bincount(yc, minlength=n_cls)
    order = np.argsort(yc, kind="stable")
    ends = np.cumsum(counts)
    cents = np.zeros((n_cls, X.shape[1]))
    intra = np.zeros(n_cls)
    start = 0
    for c in range(n_cls):
        Xc = X[order[start:ends[c]]].astype(np.float64)
        start = ends[c]
        cents[c] = Xc.mean(0)
        intra[c] = ((Xc - cents[c]) ** 2).sum(1).mean()
    return cents, counts, intra


def inter_class_stats(cents, names, top=10):
    n = len(cents)
    sq = (cents ** 2).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * cents @ cents.T, 0.0))
    iu = np.triu_indices(n, 1)
    pair = d[iu]
    nearest = (d + np.diag(np.full(n, np.inf))).min(1)
    order = np.argsort(pair)[:top]
    closest = [(names[iu[0][i]], names[iu[1][i]], float(pair[i])) for i in order]
    return {
        "mean": float(pair.mean()), "median": float(np.median(pair)),
        "min": float(pair.min()), "mean_nearest_class": float(nearest.mean()),
        "closest_pairs": closest,
    }, nearest


def cross_modal_cosine(XI, XA, yc, cents_i, cents_a, counts):
    """Matched / same-class / different-class cosine, without an N x N matrix."""
    n_cls, n = len(counts), len(yc)
    paired = (XI.astype(np.float64) * XA.astype(np.float64)).sum(1)
    paired_cls = np.bincount(yc, weights=paired, minlength=n_cls)
    sums_i, sums_a = cents_i * counts[:, None], cents_a * counts[:, None]
    dot_cls = (sums_i * sums_a).sum(1)  # sum over all (i, j) pairs inside a class

    same_pairs = float((counts ** 2 - counts).sum())
    diff_pairs = float(n ** 2 - (counts ** 2).sum())
    same_other = (dot_cls.sum() - paired_cls.sum()) / same_pairs if same_pairs else float("nan")
    diff = (sums_i.sum(0) @ sums_a.sum(0) - dot_cls.sum()) / diff_pairs
    matched = float(paired.mean())
    return {
        "matched_pairs_mean": matched,
        "matched_pairs_std": float(paired.std()),
        "same_class_other_pairs_mean": float(same_other),
        "different_class_pairs_mean": float(diff),
        "margin_matched_minus_different": float(matched - diff),
    }, paired_cls / counts


def knn_stats(Q, R, yq, yr, gq, gr, ks, same_space, exclude_same_source,
              mq=None, mr=None, chunk=1024):
    """Per-query fraction of the k nearest neighbours (cosine; inputs must be
    unit-norm) that share the query's label, for every k in ks. Optionally the
    fraction of neighbours that come from the other modality."""
    kmax = max(ks)
    nq = len(Q)
    Q = Q.astype(np.float32, copy=False)
    R = R.astype(np.float32, copy=False)
    purity = {k: np.full(nq, np.nan) for k in ks}
    mixing = {k: np.full(nq, np.nan) for k in ks} if mq is not None else None

    for s in range(0, nq, chunk):
        e = min(s + chunk, nq)
        sims = Q[s:e] @ R.T
        if same_space:
            rows = np.arange(e - s)
            sims[rows, np.arange(s, e)] = -np.inf
        if exclude_same_source:
            sims[gq[s:e, None] == gr[None, :]] = -np.inf
        k_eff = min(kmax, sims.shape[1])
        part = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
        part_sims = np.take_along_axis(sims, part, 1)
        order = np.argsort(-part_sims, axis=1)
        idx = np.take_along_axis(part, order, 1)
        valid = np.isfinite(np.take_along_axis(part_sims, order, 1))
        same = (yr[idx] == yq[s:e, None]) & valid
        other = ((mr[idx] != mq[s:e, None]) & valid) if mq is not None else None
        for k in ks:
            nv = valid[:, :k].sum(1)
            ok = nv > 0
            frac = np.where(ok, same[:, :k].sum(1) / np.maximum(nv, 1), np.nan)
            purity[k][s:e] = frac
            if other is not None:
                mixing[k][s:e] = np.where(ok, other[:, :k].sum(1) / np.maximum(nv, 1), np.nan)
    return purity, mixing


def per_class_mean(values, yc, n_cls):
    out = np.full(n_cls, np.nan)
    for c in range(n_cls):
        v = values[yc == c]
        v = v[np.isfinite(v)]
        if len(v):
            out[c] = v.mean()
    return out


def summarize(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {"mean": float(np.nanmean(arr)), "median": float(np.nanmedian(arr)),
            "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr))}


def compute_metrics(XI, XA, y, source_ids, idx2name, ks, exclude_same_source=True,
                    chunk=1024):
    """XI, XA: [N, D] image / audio embeddings (row i = same sample).
    y: global class index per sample. source_ids: id of the (num_audio, label)
    each sample came from. Returns (results dict, per-class rows)."""
    mean_norm = {"image": float(np.linalg.norm(XI, axis=1).mean()),
                 "audio": float(np.linalg.norm(XA, axis=1).mean())}
    XI, XA = l2_normalize(XI), l2_normalize(XA)

    classes, yc = np.unique(y, return_inverse=True)
    n_cls, n = len(classes), len(y)
    names = [idx2name[int(c)] for c in classes]

    cents_i, counts, intra_i = class_stats(XI, yc, n_cls)
    cents_a, _, intra_a = class_stats(XA, yc, n_cls)
    inter_i, nearest_i = inter_class_stats(cents_i, names)
    inter_a, nearest_a = inter_class_stats(cents_a, names)

    # ---- modality gap
    gap_vec = XI.astype(np.float64).mean(0) - XA.astype(np.float64).mean(0)
    gap = float(np.linalg.norm(gap_vec))
    mi, ma = XI.mean(0).astype(np.float64), XA.mean(0).astype(np.float64)
    gap_cls = np.linalg.norm(cents_i - cents_a, axis=1)
    modality_gap = {
        "centroid_l2": gap,
        "centroid_cosine": float(mi @ ma / max(np.linalg.norm(mi) * np.linalg.norm(ma), 1e-12)),
        "per_class_centroid_l2": summarize(gap_cls),
        "gap_over_mean_interclass_distance":
            float(gap / (0.5 * (inter_i["mean"] + inter_a["mean"]))),
        "mean_embedding_norm_before_normalisation": mean_norm,
    }

    # ---- cross-modal cosine
    cm, paired_cls = cross_modal_cosine(XI, XA, yc, cents_i, cents_a, counts)

    # ---- NN purity
    gids = np.unique(source_ids, return_inverse=True)[1]
    mod = np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)
    kw = dict(ks=ks, exclude_same_source=exclude_same_source, chunk=chunk)
    p_ii, _ = knn_stats(XI, XI, yc, yc, gids, gids, same_space=True, **kw)
    p_aa, _ = knn_stats(XA, XA, yc, yc, gids, gids, same_space=True, **kw)
    p_ia, _ = knn_stats(XI, XA, yc, yc, gids, gids, same_space=False, **kw)
    p_ai, _ = knn_stats(XA, XI, yc, yc, gids, gids, same_space=False, **kw)
    pool = np.concatenate([XI, XA])
    ypool, gpool = np.concatenate([yc, yc]), np.concatenate([gids, gids])
    mpool = np.concatenate(mod)
    p_pool, mix = knn_stats(pool, pool, ypool, ypool, gpool, gpool, same_space=True,
                            mq=mpool, mr=mpool, **kw)

    def agg(d):
        return {int(k): float(np.nanmean(v)) for k, v in d.items()}

    chance = float((counts * (counts - 1)).sum() / (n * (n - 1)))
    nn_purity = {
        "ks": [int(k) for k in ks],
        "image_to_image": agg(p_ii), "audio_to_audio": agg(p_aa),
        "image_to_audio": agg(p_ia), "audio_to_image": agg(p_ai),
        "pooled": agg(p_pool),
        "pooled_fraction_neighbours_from_other_modality": agg(mix),
        "chance_level_approx": chance,
        "excluded_same_source_neighbours": bool(exclude_same_source),
    }

    results = {
        "n_samples": int(n), "n_classes": int(n_cls),
        "samples_per_class": {"min": int(counts.min()), "max": int(counts.max())},
        "modality_gap": modality_gap,
        "intra_class_variance": {"image": summarize(intra_i), "audio": summarize(intra_a)},
        "inter_class_distance": {"image": inter_i, "audio": inter_a},
        "separation_ratio_inter_over_sqrt_intra": {
            "image": float(inter_i["mean"] / np.sqrt(intra_i.mean())),
            "audio": float(inter_a["mean"] / np.sqrt(intra_a.mean())),
        },
        "cross_modal_cosine": cm,
        "nn_purity": nn_purity,
    }

    kb = max(ks)
    pc = {
        "ii": per_class_mean(p_ii[kb], yc, n_cls), "aa": per_class_mean(p_aa[kb], yc, n_cls),
        "ia": per_class_mean(p_ia[kb], yc, n_cls), "ai": per_class_mean(p_ai[kb], yc, n_cls),
    }
    rows = []
    for c in range(n_cls):
        rows.append({
            "class": names[c], "n": int(counts[c]),
            "intra_var_image": intra_i[c], "intra_var_audio": intra_a[c],
            "modality_gap_l2": gap_cls[c], "paired_cosine": paired_cls[c],
            "nearest_class_dist_image": nearest_i[c], "nearest_class_dist_audio": nearest_a[c],
            f"purity_image_k{kb}": pc["ii"][c], f"purity_audio_k{kb}": pc["aa"][c],
            f"purity_img2aud_k{kb}": pc["ia"][c], f"purity_aud2img_k{kb}": pc["ai"][c],
        })
    return results, rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(r, sanity):
    g, cm, nn = r["modality_gap"], r["cross_modal_cosine"], r["nn_purity"]
    iv, ic, sr = r["intra_class_variance"], r["inter_class_distance"], r["separation_ratio_inter_over_sqrt_intra"]
    line = "-" * 72
    print(f"\n{line}\nTEST-SPLIT EMBEDDING METRICS  "
          f"({r['n_samples']} samples, {r['n_classes']} classes)\n{line}")
    print("Sanity (classifier heads on the embeddings):")
    for k, v in sanity.items():
        print(f"  {k}: {v:.2%}" if v is not None else f"  {k}: n/a")
    print(f"\nModality gap")
    print(f"  centroid L2 distance            {g['centroid_l2']:.4f}   (0 = modalities overlap)")
    print(f"  centroid cosine                 {g['centroid_cosine']:.4f}")
    print(f"  per-class gap (mean)            {g['per_class_centroid_l2']['mean']:.4f}")
    print(f"  gap / mean inter-class distance {g['gap_over_mean_interclass_distance']:.3f}"
          "   (>1: modality matters more than class)")
    print(f"\nIntra-class variance (lower = tighter)")
    print(f"  image {iv['image']['mean']:.4f}  (median {iv['image']['median']:.4f}, max {iv['image']['max']:.4f})")
    print(f"  audio {iv['audio']['mean']:.4f}  (median {iv['audio']['median']:.4f}, max {iv['audio']['max']:.4f})")
    print(f"\nInter-class centroid distance (higher = more separated)")
    for m in ("image", "audio"):
        d = ic[m]
        print(f"  {m}: mean {d['mean']:.4f} | nearest-class mean {d['mean_nearest_class']:.4f} | "
              f"min {d['min']:.4f} | separation ratio {sr[m]:.2f}")
        for a, b, dist in d["closest_pairs"][:3]:
            print(f"      closest: {a}  <->  {b}  ({dist:.4f})")
    print(f"\nCross-modal cosine similarity")
    print(f"  matched image-audio pairs       {cm['matched_pairs_mean']:.4f}  (std {cm['matched_pairs_std']:.4f})")
    print(f"  same class, other samples       {cm['same_class_other_pairs_mean']:.4f}")
    print(f"  different class                 {cm['different_class_pairs_mean']:.4f}")
    print(f"  margin (matched - different)    {cm['margin_matched_minus_different']:.4f}")
    print(f"\nNearest-neighbour purity (chance ~ {nn['chance_level_approx']:.4f}"
          f"; same-source neighbours {'excluded' if nn['excluded_same_source_neighbours'] else 'included'})")
    header = "  {:<18}".format("space \\ k") + "".join(f"{k:>9}" for k in nn["ks"])
    print(header)
    for label, key in [("image -> image", "image_to_image"), ("audio -> audio", "audio_to_audio"),
                       ("image -> audio", "image_to_audio"), ("audio -> image", "audio_to_image"),
                       ("pooled", "pooled"),
                       ("pooled: other-mod.", "pooled_fraction_neighbours_from_other_modality")]:
        print("  {:<18}".format(label) + "".join(f"{nn[key][k]:>9.3f}" for k in nn["ks"]))
    print("  (pooled: other-mod. ~0 = the two modalities form separate clouds, ~0.5 = well mixed)")
    print(line)


def save_outputs(output_dir, results, rows, prefix="test"):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}_metrics.json"
    csv_path = output_dir / f"{prefix}_metrics_per_class.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved metrics to:\n  {json_path}\n  {csv_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Modality gap, intra/inter-class, cross-modal cosine and "
                    "NN purity for a trained model on the test split.")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                   help="run folder; checkpoint, image embeddings and outputs default to it")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--image-embeddings", type=Path, default=None)
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--audio-mean", type=float, default=None,
                   help="audio normalisation mean used in training (default: none)")
    p.add_argument("--audio-std", type=float, default=None)
    p.add_argument("--reuse-audio", action="store_true",
                   help="reuse embeddings from test_audio_embeddings.json when present")
    p.add_argument("--allow-missing", action="store_true",
                   help="drop images without an audio file instead of failing")
    p.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--keep-same-source", action="store_true",
                   help="do NOT exclude neighbours that share the same (num_audio, label)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=1024, help="kNN query chunk size")
    args = p.parse_args()

    checkpoint = args.checkpoint or args.run_dir / "checkpoints" / "best_model.pt"
    image_json = args.image_embeddings or args.run_dir / "test_image_embeddings.json"
    audio_dir = args.audio_dir or args.dataset_dir / "audio"
    labels_path = args.labels or args.dataset_dir / "name2idx.pkl"
    output_dir = args.output_dir or args.run_dir
    audio_cache = output_dir / "test_audio_embeddings.json"
    for path in (checkpoint, image_json, audio_dir, labels_path):
        if not path.exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")
    ks = sorted(set(args.k))
    if args.audio_std is not None and args.audio_mean is None:
        p.error("--audio-std requires --audio-mean")

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    label2idx = load_label_mapping(labels_path)
    idx2name = {v: k for k, v in label2idx.items()}
    keys, XI, class_names, y = load_image_embeddings(image_json, label2idx)
    print(f"Image embeddings: {len(keys)} samples, dim {XI.shape[1]}")

    print(f"Indexing audio files in {audio_dir} ...")
    audio_index = index_audio_files(audio_dir)
    audio_paths = match_audio(keys, class_names, audio_index)
    missing = [i for i, ap in enumerate(audio_paths) if ap is None]
    if missing:
        msg = (f"{len(missing)}/{len(keys)} images have no matching audio file "
               f"(e.g. {keys[missing[0]]}).")
        if not args.allow_missing:
            raise FileNotFoundError(msg + " Use --allow-missing to drop them.")
        print("WARNING:", msg, "Dropping them.")
        keep = np.array([i for i in range(len(keys)) if i not in set(missing)])
        keys = [keys[i] for i in keep]
        class_names = [class_names[i] for i in keep]
        audio_paths = [audio_paths[i] for i in keep]
        XI, y = XI[keep], y[keep]
        if len(keys) == 0:
            raise RuntimeError("No image has a matching audio file.")

    unique_paths = sorted(set(audio_paths))
    print(f"{len(keys)} images -> {len(unique_paths)} unique audio files")

    model, heads, info = load_audio_model(checkpoint, device)
    if XI.shape[1] != info["embedding_dim"]:
        raise ValueError(f"Image embedding dim {XI.shape[1]} != model dim "
                         f"{info['embedding_dim']}: the JSON is from a different model.")
    if len(label2idx) != info["n_classes"]:
        raise ValueError(f"name2idx has {len(label2idx)} classes but the model was "
                         f"trained with {info['n_classes']}.")

    # ---- audio embeddings (with optional cache)
    def cache_key(path):
        return split_known_ext(path.name)[0]

    cache = {}
    if args.reuse_audio and audio_cache.exists():
        with audio_cache.open("r", encoding="utf-8") as f:
            cache = {k: np.asarray(v[0], dtype=np.float32) for k, v in json.load(f).items()}
        print(f"Loaded {len(cache)} cached audio embeddings from {audio_cache}")
    todo = [pth for pth in unique_paths if cache_key(pth) not in cache]
    if todo:
        print(f"Embedding {len(todo)} audio files ...")
        emb = embed_audios(model, todo, device, args.batch_size, args.workers,
                           args.audio_mean, args.audio_std)
        for pth, e in zip(todo, emb):
            cache[cache_key(pth)] = e
        label_of = {cache_key(pth): cls for pth, cls in zip(audio_paths, class_names)}
        needed = {cache_key(q) for q in unique_paths}
        output_dir.mkdir(parents=True, exist_ok=True)
        with audio_cache.open("w", encoding="utf-8") as f:
            json.dump({k: [v.tolist(), label_of.get(k, "")] for k, v in cache.items()
                       if k in needed}, f, ensure_ascii=False)
        print(f"Saved audio embeddings to {audio_cache}")
    XA = np.stack([cache[cache_key(pth)] for pth in audio_paths]).astype(np.float32)

    # ---- sanity checks
    sanity = {}
    for name, X in (("image_head accuracy (image embeddings)", XI),
                    ("audio_head accuracy (audio embeddings)", XA)):
        head = heads["image_head" if name.startswith("image") else "audio_head"]
        sanity[name] = head_accuracy(X, head[0], head[1], y) if head else None
    chance = 1.0 / info["n_classes"]
    aud_acc = sanity["audio_head accuracy (audio embeddings)"]
    if aud_acc is not None and aud_acc < 10 * chance:
        print(f"WARNING: audio-head accuracy is only {aud_acc:.2%} (chance {chance:.2%}). "
              "The audio preprocessing probably does not match training "
              "(was the MFCC normalised in training? see --audio-mean/--audio-std). "
              "The audio-related metrics below are not trustworthy.")

    # ---- metrics
    source_ids = np.array([f"{parse_image_key(k)[0]}|{c}" for k, c in zip(keys, class_names)])
    results, rows = compute_metrics(XI, XA, y, source_ids, idx2name, ks,
                                    exclude_same_source=not args.keep_same_source,
                                    chunk=args.chunk)
    results["model"] = {"checkpoint": str(checkpoint), **info}
    results["sanity_head_accuracy"] = sanity
    results["n_unique_audio_files"] = len(unique_paths)

    print_report(results, sanity)
    save_outputs(output_dir, results, rows)


if __name__ == "__main__":
    main()
    """
    python compute_embedding_metrics.py --run-dir /home/ai_aml_06/runs/Base_Base
    python compute_embedding_metrics.py --run-dir /home/ai_aml_06/runs/LoRA-ResNet18-10Frozen_Base_r8 --k 1 5 20

    python compute_embedding_metrics.py --run-dir /home/ai_aml_06/runs/LoRA-ResNet18-r8-10Frozen_Base_x2InfoNCE
    """
