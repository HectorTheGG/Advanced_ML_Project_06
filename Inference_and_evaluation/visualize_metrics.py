#!/usr/bin/env python3
"""
Interactive HTML dashboard for the files produced by compute_embedding_metrics.py.

Reads, for every run folder:
    test_metrics.json               (summary metrics)
    test_metrics_per_class.csv      (per-class metrics)
    test_image_embeddings.json      (optional: enables the embedding plots)
    test_audio_embeddings.json      (optional: enables the embedding plots)
and writes ONE self-contained HTML file (plotly.js embedded, works offline,
open it by double-clicking). Pass several run folders to compare models.

Sections
--------
Overview        key numbers; with several runs a side-by-side table that marks
                the best value per metric.
Modality gap    2D map of image vs audio embeddings, either along the gap
                direction (image mean - audio mean) + the largest remaining
                direction of variance, or plain PCA. Matched pairs can be
                drawn as lines, a class can be highlighted, and a histogram
                shows how the two modalities separate along the gap axis.
Alignment       distributions of cosine similarity for matched pairs, other
                same-class pairs and different-class pairs.
Compactness     intra-class variance, inter-class distance, separation ratio,
and separation  and the closest class pairs per modality.
NN purity       by space and by k, and the share of neighbours that come from
                the other modality in the pooled space.
Per class       scatter of any two per-class metrics (coloured by class group),
                group-level averages, and a sortable/filterable table.

Usage
-----
python visualize_metrics.py
python visualize_metrics.py --run-dirs /home/ai_aml_06/runs/Base_Base \
       /home/ai_aml_06/runs/LoRA-ResNet18-10Frozen_Base_r8
python visualize_metrics.py --no-embeddings        # smaller file, no embedding plots
Requires: numpy, plotly (only for its bundled plotly.js).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_RUN_DIR = Path("/home/ai_aml_06/runs/Base_Base")


# ---------------------------------------------------------------------------
# Small helpers (naming conventions shared with the other scripts)
# ---------------------------------------------------------------------------

def norm_id(text):
    text = text.strip()
    return (text.lstrip("0") or "0") if text.isdigit() else text


def parse_image_key(key):
    """<video_id>_<frame>_<num_audio>_<label> -> (num_audio, label)."""
    parts = key.rsplit("_", 3)
    if len(parts) != 4:
        raise ValueError(f"Cannot parse image name '{key}'.")
    return norm_id(parts[2]), parts[3]


def parse_audio_key(key):
    """<num_audio>_<label>_<padding_start> -> (num_audio, label)."""
    num, rest = key.split("_", 1)
    label = rest.rsplit("_", 1)[0] if "_" in rest else rest
    return norm_id(num), label


def l2_normalize(x, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def clean(obj):
    """Make an object strictly JSON-serialisable (NaN/inf -> null)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def load_groups(groups_path):
    """{class: group}. From --groups JSON, else the groups of the 3D plotting
    script if it sits next to this file, else None (group views are hidden)."""
    raw = None
    if groups_path is not None:
        with open(groups_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        try:
            from plot_decision_boundary_3d import DEFAULT_CLASS_GROUPS
            raw = DEFAULT_CLASS_GROUPS
        except Exception:
            return None
    mapping = {}
    for group, members in raw.items():
        for name in members:
            mapping.setdefault(name, group)
    print(f"Class groups: {len(raw)} groups, {len(mapping)} classes assigned")
    return mapping


# ---------------------------------------------------------------------------
# Loading one run
# ---------------------------------------------------------------------------

def read_rows(csv_path, class_group):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for key, value in r.items():
                if key == "class":
                    row[key] = value
                    continue
                try:
                    x = float(value)
                except (TypeError, ValueError):
                    x = None
                row[key] = None if (x is None or math.isnan(x)) else x
            if row.get("n") is not None:
                row["n"] = int(row["n"])
            if class_group is not None:
                row["group"] = class_group.get(row["class"], "Other")
            rows.append(row)
    return rows


def _hist(values, edges):
    dens, _ = np.histogram(values, bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return np.round(centers, 4).tolist(), np.round(dens, 4).tolist()


def build_embedding_payload(image_json, audio_json, max_points, n_pair_lines, rng):
    """2D coordinates + histograms for the embedding plots of one run."""
    with open(image_json, "r", encoding="utf-8") as f:
        img = json.load(f)
    with open(audio_json, "r", encoding="utf-8") as f:
        aud = json.load(f)

    audio_by_key = {}
    for key, (emb, _) in aud.items():
        try:
            audio_by_key.setdefault(parse_audio_key(key), emb)
        except ValueError:
            continue

    I, A, labels = [], [], []
    for key, (emb, cls) in img.items():
        a = audio_by_key.get(parse_image_key(key))
        if a is None:
            continue
        I.append(emb)
        A.append(a)
        labels.append(cls)
    if not I:
        print("  no image/audio pairs could be matched; skipping embedding plots")
        return None

    I = l2_normalize(np.asarray(I, dtype=np.float32)).astype(np.float64)
    A = l2_normalize(np.asarray(A, dtype=np.float32)).astype(np.float64)
    class_names = sorted(set(labels))
    cidx = {c: i for i, c in enumerate(class_names)}
    y = np.array([cidx[c] for c in labels])
    n = len(y)

    # --- projection 1: gap direction + largest remaining direction
    m_i, m_a = I.mean(0), A.mean(0)
    g = m_i - m_a
    g_norm = np.linalg.norm(g)
    if g_norm < 1e-12:
        g = np.zeros_like(g)
        g[0] = 1.0
    else:
        g = g / g_norm
    pooled = np.concatenate([I, A])
    mu = pooled.mean(0)
    xc = pooled - mu
    c1 = xc @ g
    resid = xc - np.outer(c1, g)
    _, evecs = np.linalg.eigh(resid.T @ resid / len(resid))
    v1 = evecs[:, -1]
    c2 = resid @ v1

    # --- projection 2: plain PCA
    evals, evecs_full = np.linalg.eigh(xc.T @ xc / len(xc))
    top = evecs_full[:, ::-1][:, :2]
    var = evals[::-1][:2] / evals.sum()
    p = xc @ top

    def cen(m, a, b):
        d = m - mu
        return [round(float(d @ a), 4), round(float(d @ b), 4)]

    def view(cx, cy, cI, cA, xlab, ylab):
        return {"Ix": np.round(cx[:n][sel], 4).tolist(), "Iy": np.round(cy[:n][sel], 4).tolist(),
                "Ax": np.round(cx[n:][sel], 4).tolist(), "Ay": np.round(cy[n:][sel], 4).tolist(),
                "cI": cI, "cA": cA, "xlab": xlab, "ylab": ylab}

    sel = np.arange(n) if (max_points <= 0 or max_points >= n) \
        else np.sort(rng.choice(n, max_points, replace=False))
    pair_idx = rng.choice(len(sel), min(n_pair_lines, len(sel)), replace=False).tolist()

    gap_view = view(c1, c2, cen(m_i, g, v1), cen(m_a, g, v1),
                    "position along the gap direction (image mean - audio mean)",
                    "largest remaining direction of variance")
    pca_view = view(p[:, 0], p[:, 1], cen(m_i, top[:, 0], top[:, 1]),
                    cen(m_a, top[:, 0], top[:, 1]),
                    f"PC1 ({var[0]:.1%})", f"PC2 ({var[1]:.1%})")

    # --- histogram along the gap direction (all points)
    lo, hi = float(c1.min()), float(c1.max())
    edges = np.linspace(lo, hi, 61)
    gx, g_i = _hist(c1[:n], edges)
    _, g_a = _hist(c1[n:], edges)

    # --- cosine distributions (image_i . audio_j)
    matched = (I * A).sum(1)
    pairs_i, pairs_j = [], []
    for c in range(len(class_names)):
        idx = np.nonzero(y == c)[0]
        if len(idx) < 2:
            continue
        m = min(2000, len(idx) * (len(idx) - 1))
        a, b = rng.choice(idx, m), rng.choice(idx, m)
        keep = a != b
        pairs_i.append(a[keep])
        pairs_j.append(b[keep])
    same = np.concatenate([(I[a] * A[b]).sum(1) for a, b in zip(pairs_i, pairs_j)]) \
        if pairs_i else np.array([])
    a, b = rng.integers(0, n, 80000), rng.integers(0, n, 80000)
    keep = y[a] != y[b]
    diff = (I[a[keep]] * A[b[keep]]).sum(1)
    allv = np.concatenate([matched, same, diff])
    cedges = np.linspace(float(allv.min()) - 0.01, float(allv.max()) + 0.01, 81)
    cx, c_m = _hist(matched, cedges)
    _, c_s = _hist(same, cedges) if len(same) else (cx, [0.0] * len(cx))
    _, c_d = _hist(diff, cedges)

    return {
        "classNames": class_names, "ci": y[sel].tolist(),
        "gap": gap_view, "pca": pca_view,
        "gapHist": {"x": gx, "I": g_i, "A": g_a},
        "cosHist": {"x": cx, "matched": c_m, "same": c_s, "diff": c_d},
        "pairs": pair_idx, "nTotal": int(n), "nShown": int(len(sel)),
    }


def load_run(run_dir, name, prefix, args, class_group, rng):
    metrics_path = run_dir / f"{prefix}_metrics.json"
    csv_path = run_dir / f"{prefix}_metrics_per_class.csv"
    for path in (metrics_path, csv_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run compute_embedding_metrics.py for this run first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    rows = read_rows(csv_path, class_group)

    emb = None
    img_path = run_dir / f"{prefix}_image_embeddings.json"
    aud_path = run_dir / f"{prefix}_audio_embeddings.json"
    if args.no_embeddings:
        print(f"  [{name}] embedding plots disabled (--no-embeddings)")
    elif img_path.exists() and aud_path.exists():
        print(f"  [{name}] building embedding plots ...")
        emb = build_embedding_payload(img_path, aud_path, args.max_points, args.pair_lines, rng)
    else:
        print(f"  [{name}] {img_path.name} / {aud_path.name} not both found; "
              "embedding plots skipped")
    return {"name": name, "metrics": metrics, "rows": rows, "emb": emb}


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Embedding metrics dashboard</title>
<style>
  :root { --fg:#1f2933; --muted:#667085; --line:#d9dee5; --bg:#f6f7f9; --card:#fff; --accent:#2b6cb0; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--fg); background:var(--bg); }
  header { background:var(--card); border-bottom:1px solid var(--line); padding:14px 24px; position:sticky; top:0; z-index:20; }
  header h1 { margin:0 0 2px; font-size:18px; }
  #meta { color:var(--muted); font-size:12px; }
  .bar { display:flex; gap:18px; align-items:center; flex-wrap:wrap; margin-top:8px; }
  nav a { color:var(--accent); text-decoration:none; margin-right:14px; font-size:13px; }
  nav a:hover { text-decoration:underline; }
  main { max-width:1280px; margin:0 auto; padding:8px 24px 60px; }
  section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px 20px; margin-top:20px; }
  section h2 { margin:0 0 4px; font-size:16px; }
  .note { color:var(--muted); font-size:12.5px; margin:2px 0 10px; max-width:900px; }
  .ctl { display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin:8px 0; font-size:13px; }
  .ctl label { display:inline-flex; align-items:center; gap:5px; }
  select, input[type=text] { font:inherit; padding:3px 6px; border:1px solid var(--line); border-radius:5px; background:#fff; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:10px 0 14px; }
  .card { border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
  .card .v { font-size:22px; font-weight:600; }
  .card .l { font-size:12px; color:var(--muted); }
  .card .h { font-size:11px; color:var(--muted); margin-top:2px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
  @media (max-width: 900px) { .grid2, .grid3 { grid-template-columns:1fr; } }
  .plot { width:100%; height:360px; }
  .plot.tall { height:520px; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th, td { padding:5px 8px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  td.txt, th.txt { text-align:left; }
  thead th { position:sticky; top:0; background:#f0f2f5; cursor:pointer; user-select:none; }
  .tblwrap { max-height:460px; overflow:auto; border:1px solid var(--line); border-radius:6px; }
  td.best { background:#e6f4ea; font-weight:600; }
  td.cat { color:var(--muted); font-size:11.5px; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:middle; }
  h3 { font-size:13px; margin:14px 0 4px; }
</style>
</head>
<body>
<header>
  <h1>Embedding metrics dashboard <span style="font-weight:400;color:var(--muted)">- test split</span></h1>
  <div id="meta"></div>
  <div class="bar">
    <label id="runCtl">Selected run: <select id="runSel"></select></label>
    <nav>
      <a href="#overview">Overview</a><a href="#gap">Modality gap</a><a href="#align">Alignment</a>
      <a href="#sep">Compactness &amp; separation</a><a href="#purity">NN purity</a><a href="#perclass">Per class</a>
    </nav>
  </div>
</header>
<main>

<section id="overview">
  <h2>Overview</h2>
  <p class="note">Numbers for the selected run. With several runs, the table compares all of them and marks the best value in each row (arrows show which direction is better).</p>
  <div class="ctl"><label>Neighbours (k) for NN purity: <select id="kSel"></select></label></div>
  <div class="cards" id="cards"></div>
  <div class="tblwrap"><table id="cmpTable"></table></div>
</section>

<section id="gap">
  <h2>Modality gap</h2>
  <p class="note">Image and audio embeddings of the same samples. If the two modalities form separate clouds, the encoders place them in different regions of the space even when the content matches: that is the modality gap. The arrow goes from the audio centroid to the image centroid.</p>
  <div class="ctl">
    <label><input type="radio" name="gv" value="gap" checked> gap direction + residual PC1</label>
    <label><input type="radio" name="gv" value="pca"> PCA (PC1, PC2)</label>
    <label><input type="checkbox" id="showPairs"> matched pairs</label>
    <label>Highlight class: <input type="text" id="hlClass" list="classList" placeholder="type a class name" size="26"></label>
    <datalist id="classList"></datalist>
    <span id="gapCount" class="note"></span>
  </div>
  <div class="grid2" style="grid-template-columns:1.5fr 1fr">
    <div id="gapScatter" class="plot tall"></div>
    <div id="gapHist" class="plot tall"></div>
  </div>
</section>

<section id="align">
  <h2>Cross-modal alignment</h2>
  <p class="note">Cosine similarity between an image embedding and an audio embedding. Good alignment: matched pairs (and other same-class pairs) clearly to the right of different-class pairs.</p>
  <div class="grid2">
    <div id="cosHist" class="plot"></div>
    <div id="cosBars" class="plot"></div>
  </div>
</section>

<section id="sep">
  <h2>Compactness and separation</h2>
  <p class="note">Intra-class variance: how spread out one class is (lower = tighter). Inter-class distance: distance between class centroids (higher = more separated). Separation ratio = mean inter-class distance / sqrt(mean intra-class variance).</p>
  <div class="grid3">
    <div id="intraBars" class="plot"></div>
    <div id="interBars" class="plot"></div>
    <div id="sepBars" class="plot"></div>
  </div>
  <div class="grid2">
    <div><h3>Closest class pairs - image space (selected run)</h3><div class="tblwrap"><table id="pairsImg"></table></div></div>
    <div><h3>Closest class pairs - audio space (selected run)</h3><div class="tblwrap"><table id="pairsAud"></table></div></div>
  </div>
</section>

<section id="purity">
  <h2>Nearest-neighbour purity</h2>
  <p class="note">For each embedding, the share of its k nearest neighbours (cosine) that have the same label. "Cross" spaces look for neighbours in the other modality. In the pooled space the dotted line shows how many neighbours come from the other modality (about 0 = separate clouds, about 0.5 = well mixed). The dashed grey line is chance level.</p>
  <div class="grid2">
    <div id="purityBars" class="plot"></div>
    <div id="purityK" class="plot"></div>
  </div>
</section>

<section id="perclass">
  <h2>Per class</h2>
  <p class="note">Each dot is a class. Pick any two per-class metrics; colours are class groups when available. The table below is sortable (click a header) and filterable.</p>
  <div class="ctl">
    <label>x: <select id="xSel"></select></label>
    <label>y: <select id="ySel"></select></label>
  </div>
  <div id="classScatter" class="plot tall"></div>
  <div id="groupBlock">
    <h3>Average by class group</h3>
    <div class="ctl"><label>Metric: <select id="gMetric"></select></label></div>
    <div id="groupBars" class="plot"></div>
  </div>
  <h3>All classes</h3>
  <div class="ctl"><label>Filter: <input type="text" id="tblFilter" placeholder="class or group" size="30"></label><span id="tblCount" class="note"></span></div>
  <div class="tblwrap"><table id="classTable"></table></div>
</section>

</main>
__PLOTLY_TAG__
<script>
(function () {
  "use strict";
  const D = __DATA_JSON__;
  const runs = D.runs;
  let cur = 0;
  let K = null;
  const sortState = { col: "class", dir: 1 };
  const IMG_C = "#2b6cb0", AUD_C = "#dd6b20";
  const PAL = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#c53030", "#718096"];
  const SPACES = [["image_to_image", "image \u2192 image"], ["audio_to_audio", "audio \u2192 audio"],
                  ["image_to_audio", "image \u2192 audio"], ["audio_to_image", "audio \u2192 image"],
                  ["pooled", "pooled"]];

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isNum = (v) => typeof v === "number" && !Number.isNaN(v);
  const fmt = (v, d) => (isNum(v) ? v.toFixed(d === undefined ? 4 : d) : "\u2013");
  const pct = (v) => (isNum(v) ? (100 * v).toFixed(1) + "%" : "\u2013");
  const get = (o, path) => path.split(".").reduce((a, k) => (a === null || a === undefined ? undefined : a[k]), o);
  const pretty = (k) => k.replace(/_/g, " ");

  function msg(id, text) {
    const el = $(id);
    try { Plotly.purge(el); } catch (e) { /* nothing plotted yet */ }
    el.innerHTML = '<p class="note">' + esc(text) + "</p>";
    el._isMsg = true;
  }
  function draw(id, traces, layout) {
    const el = $(id);
    if (el._isMsg) { el.innerHTML = ""; el._isMsg = false; }
    const base = { margin: { t: 40, l: 58, r: 16, b: 56 }, font: { size: 12 }, paper_bgcolor: "rgba(0,0,0,0)",
                   plot_bgcolor: "#ffffff", legend: { orientation: "h", y: -0.2 } };
    Plotly.react(el, traces, Object.assign(base, layout || {}), { responsive: true, displaylogo: false });
  }
  function groupedBars(id, cats, getter, yTitle, extra) {
    const traces = runs.map((r, i) => ({ type: "bar", name: r.name, x: cats, y: getter(r),
                                         marker: { color: PAL[i % PAL.length] } }));
    draw(id, traces, Object.assign({ barmode: "group", yaxis: { title: yTitle } }, extra || {}));
  }
  function purity(run, space) {
    const p = get(run.metrics, "nn_purity." + space);
    return p ? p[String(K)] : undefined;
  }

  // ------------------------------------------------------------ overview
  function specRows() {
    const m = (path) => (r) => get(r.metrics, path);
    const rows = [
      ["Modality gap", "centroid L2 distance", m("modality_gap.centroid_l2"), "low", 4],
      ["Modality gap", "gap / mean inter-class distance", m("modality_gap.gap_over_mean_interclass_distance"), "low", 3],
      ["Modality gap", "per-class gap (mean)", m("modality_gap.per_class_centroid_l2.mean"), "low", 4],
      ["Intra-class variance", "image", m("intra_class_variance.image.mean"), "low", 4],
      ["Intra-class variance", "audio", m("intra_class_variance.audio.mean"), "low", 4],
      ["Inter-class distance", "image (mean)", m("inter_class_distance.image.mean"), "high", 4],
      ["Inter-class distance", "audio (mean)", m("inter_class_distance.audio.mean"), "high", 4],
      ["Separation ratio", "image", m("separation_ratio_inter_over_sqrt_intra.image"), "high", 3],
      ["Separation ratio", "audio", m("separation_ratio_inter_over_sqrt_intra.audio"), "high", 3],
      ["Cross-modal cosine", "matched pairs", m("cross_modal_cosine.matched_pairs_mean"), "high", 4],
      ["Cross-modal cosine", "different class", m("cross_modal_cosine.different_class_pairs_mean"), "low", 4],
      ["Cross-modal cosine", "margin (matched - different)", m("cross_modal_cosine.margin_matched_minus_different"), "high", 4],
    ];
    SPACES.forEach((s) => rows.push(["NN purity @k=" + K, s[1], (r) => purity(r, s[0]), "high", 3]));
    rows.push(["Classifier heads", "image head accuracy", (r) => get(r.metrics, "sanity_head_accuracy")
      && r.metrics.sanity_head_accuracy["image_head accuracy (image embeddings)"], "high", 4]);
    rows.push(["Classifier heads", "audio head accuracy", (r) => get(r.metrics, "sanity_head_accuracy")
      && r.metrics.sanity_head_accuracy["audio_head accuracy (audio embeddings)"], "high", 4]);
    return rows;
  }

  function renderOverview() {
    const run = runs[cur], m = run.metrics;
    const mod = m.model || {};
    $("meta").textContent = run.name + " \u2022 " + m.n_samples + " samples, " + m.n_classes + " classes ("
      + get(m, "samples_per_class.min") + "\u2013" + get(m, "samples_per_class.max") + " per class)"
      + (mod.epoch !== undefined && mod.epoch !== null ? " \u2022 epoch " + mod.epoch : "")
      + (mod.embedding_dim ? " \u2022 dim " + mod.embedding_dim : "");
    const sanity = m.sanity_head_accuracy || {};
    const cards = [
      ["Modality gap", fmt(get(m, "modality_gap.centroid_l2")), "centroid L2 (lower = closer)"],
      ["Matched-pair cosine", fmt(get(m, "cross_modal_cosine.matched_pairs_mean")), "image vs its own audio"],
      ["Alignment margin", fmt(get(m, "cross_modal_cosine.margin_matched_minus_different")), "matched minus different-class"],
      ["Image \u2192 audio purity", fmt(purity(run, "image_to_audio"), 3), "k = " + K],
      ["Image head accuracy", pct(sanity["image_head accuracy (image embeddings)"]), "sanity check"],
      ["Audio head accuracy", pct(sanity["audio_head accuracy (audio embeddings)"]), "sanity check"],
    ];
    $("cards").innerHTML = cards.map((c) => '<div class="card"><div class="l">' + esc(c[0]) + '</div><div class="v">'
      + esc(c[1]) + '</div><div class="h">' + esc(c[2]) + "</div></div>").join("");

    const spec = specRows();
    let html = "<thead><tr><th>Metric</th><th class='txt'></th><th class='txt'>better</th>"
      + runs.map((r, i) => '<th><span class="sw" style="background:' + PAL[i % PAL.length] + '"></span>' + esc(r.name) + "</th>").join("")
      + "</tr></thead><tbody>";
    spec.forEach((s) => {
      const vals = runs.map((r) => { const v = s[2](r); return isNum(v) ? v : null; });
      let best = null;
      if (runs.length > 1) {
        const ok = vals.filter((v) => v !== null);
        if (ok.length > 1) best = s[3] === "low" ? Math.min.apply(null, ok) : Math.max.apply(null, ok);
      }
      html += "<tr><td class='cat txt'>" + esc(s[0]) + "</td><td class='txt'>" + esc(s[1]) + "</td><td class='txt'>"
        + (s[3] === "low" ? "\u2193 lower" : "\u2191 higher") + "</td>"
        + vals.map((v) => "<td" + (best !== null && v === best ? " class='best'" : "") + ">" + fmt(v, s[4]) + "</td>").join("") + "</tr>";
    });
    $("cmpTable").innerHTML = html + "</tbody>";
  }

  // ------------------------------------------------------------ modality gap
  function renderGap() {
    const run = runs[cur], e = run.emb;
    if (!e) {
      const t = "No embedding files for this run (need test_image_embeddings.json and test_audio_embeddings.json).";
      msg("gapScatter", t); msg("gapHist", t); $("gapCount").textContent = "";
      $("classList").innerHTML = "";
      return;
    }
    const checked = document.querySelector('input[name="gv"]:checked');
    const V = e[checked ? checked.value : "gap"];
    if (!e._text) e._text = e.ci.map((i) => e.classNames[i]);
    if (!$("classList").childNodes.length || $("classList")._run !== cur) {
      $("classList").innerHTML = e.classNames.map((c) => '<option value="' + esc(c) + '">').join("");
      $("classList")._run = cur;
    }
    $("gapCount").textContent = e.nShown + " of " + e.nTotal + " pairs shown";

    const traces = [
      { type: "scattergl", mode: "markers", name: "image", x: V.Ix, y: V.Iy, text: e._text,
        hovertemplate: "%{text}<extra>image</extra>", marker: { size: 4, color: IMG_C, opacity: 0.45 } },
      { type: "scattergl", mode: "markers", name: "audio", x: V.Ax, y: V.Ay, text: e._text,
        hovertemplate: "%{text}<extra>audio</extra>", marker: { size: 4, color: AUD_C, opacity: 0.45 } },
    ];
    if ($("showPairs").checked && e.pairs.length) {
      const x = [], y = [];
      e.pairs.forEach((i) => { x.push(V.Ix[i], V.Ax[i], null); y.push(V.Iy[i], V.Ay[i], null); });
      traces.push({ type: "scattergl", mode: "lines", name: "matched pairs", x: x, y: y,
                    line: { color: "rgba(70,70,70,0.35)", width: 1 }, hoverinfo: "skip" });
    }
    const ci = e.classNames.indexOf($("hlClass").value.trim());
    if (ci >= 0) {
      const idx = [];
      e.ci.forEach((c, i) => { if (c === ci) idx.push(i); });
      [["image", "Ix", "Iy", IMG_C], ["audio", "Ax", "Ay", AUD_C]].forEach((s) => {
        traces.push({ type: "scatter", mode: "markers", name: e.classNames[ci] + " (" + s[0] + ")",
                      x: idx.map((i) => V[s[1]][i]), y: idx.map((i) => V[s[2]][i]),
                      marker: { size: 10, color: s[3], line: { color: "#000", width: 1.5 } },
                      hovertemplate: e.classNames[ci] + "<extra>" + s[0] + "</extra>" });
      });
    }
    traces.push({ type: "scatter", mode: "markers+text", name: "modality centroids",
                  x: [V.cI[0], V.cA[0]], y: [V.cI[1], V.cA[1]], text: ["image centroid", "audio centroid"],
                  textposition: "top center", hoverinfo: "text",
                  marker: { symbol: "star", size: 16, color: [IMG_C, AUD_C], line: { color: "#000", width: 1.5 } } });
    draw("gapScatter", traces, {
      xaxis: { title: V.xlab, zeroline: false }, yaxis: { title: V.ylab, zeroline: false },
      annotations: [{ x: V.cI[0], y: V.cI[1], ax: V.cA[0], ay: V.cA[1], xref: "x", yref: "y", axref: "x", ayref: "y",
                      showarrow: true, arrowhead: 3, arrowwidth: 2, arrowcolor: "#222", text: "" }],
    });

    const h = e.gapHist;
    draw("gapHist", [
      { type: "scatter", mode: "lines", name: "image", x: h.x, y: h.I, fill: "tozeroy", opacity: 0.6, line: { color: IMG_C } },
      { type: "scatter", mode: "lines", name: "audio", x: h.x, y: h.A, fill: "tozeroy", opacity: 0.6, line: { color: AUD_C } },
    ], { title: { text: "Position along the gap direction", font: { size: 13 } },
         xaxis: { title: "position along the gap direction" }, yaxis: { title: "density" } });
  }

  // ------------------------------------------------------------ alignment
  function renderAlign() {
    const run = runs[cur], e = run.emb;
    if (!e) {
      msg("cosHist", "No embedding files for this run.");
    } else {
      const h = e.cosHist;
      draw("cosHist", [
        { type: "scatter", mode: "lines", name: "matched pairs", x: h.x, y: h.matched, fill: "tozeroy", opacity: 0.55, line: { color: "#2f855a" } },
        { type: "scatter", mode: "lines", name: "same class, other samples", x: h.x, y: h.same, fill: "tozeroy", opacity: 0.55, line: { color: "#805ad5" } },
        { type: "scatter", mode: "lines", name: "different class", x: h.x, y: h.diff, fill: "tozeroy", opacity: 0.55, line: { color: "#c53030" } },
      ], { title: { text: "Cosine similarity distributions (selected run)", font: { size: 13 } },
           xaxis: { title: "cosine similarity (image, audio)" }, yaxis: { title: "density" } });
    }
    groupedBars("cosBars", ["matched pairs", "same class (other)", "different class"],
      (r) => ["matched_pairs_mean", "same_class_other_pairs_mean", "different_class_pairs_mean"]
        .map((k) => get(r.metrics, "cross_modal_cosine." + k)), "mean cosine",
      { title: { text: "Mean cosine similarity (all runs)", font: { size: 13 } } });
  }

  // ------------------------------------------------------------ separation
  function pairsTable(id, rows) {
    $(id).innerHTML = "<thead><tr><th>class A</th><th class='txt'>class B</th><th>distance</th></tr></thead><tbody>"
      + (rows || []).map((p) => "<tr><td>" + esc(p[0]) + "</td><td class='txt'>" + esc(p[1]) + "</td><td>" + fmt(p[2], 4) + "</td></tr>").join("")
      + "</tbody>";
  }
  function renderSep() {
    const t = (s) => ({ title: { text: s, font: { size: 13 } } });
    groupedBars("intraBars", ["image", "audio"],
      (r) => [get(r.metrics, "intra_class_variance.image.mean"), get(r.metrics, "intra_class_variance.audio.mean")],
      "mean intra-class variance", t("Intra-class variance (lower = tighter)"));
    groupedBars("interBars", ["image: mean", "image: nearest class", "audio: mean", "audio: nearest class"],
      (r) => [get(r.metrics, "inter_class_distance.image.mean"), get(r.metrics, "inter_class_distance.image.mean_nearest_class"),
              get(r.metrics, "inter_class_distance.audio.mean"), get(r.metrics, "inter_class_distance.audio.mean_nearest_class")],
      "centroid distance", t("Inter-class centroid distance (higher = better)"));
    groupedBars("sepBars", ["image", "audio"],
      (r) => [get(r.metrics, "separation_ratio_inter_over_sqrt_intra.image"), get(r.metrics, "separation_ratio_inter_over_sqrt_intra.audio")],
      "separation ratio", t("Separation ratio (higher = better)"));
    pairsTable("pairsImg", get(runs[cur].metrics, "inter_class_distance.image.closest_pairs"));
    pairsTable("pairsAud", get(runs[cur].metrics, "inter_class_distance.audio.closest_pairs"));
  }

  // ------------------------------------------------------------ purity
  function renderPurity() {
    const chance = get(runs[cur].metrics, "nn_purity.chance_level_approx");
    groupedBars("purityBars", SPACES.map((s) => s[1]), (r) => SPACES.map((s) => purity(r, s[0])),
      "label agreement of k nearest neighbours",
      { title: { text: "NN purity at k = " + K + " (all runs)", font: { size: 13 } },
        shapes: isNum(chance) ? [{ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: chance, y1: chance,
                                   line: { color: "#999", dash: "dash", width: 1 } }] : [] });
    const m = runs[cur].metrics, ks = get(m, "nn_purity.ks") || [];
    const traces = SPACES.map((s) => ({
      type: "scatter", mode: "lines+markers", name: s[1], x: ks,
      y: ks.map((k) => get(m, "nn_purity." + s[0] + "." + k)) }));
    traces.push({ type: "scatter", mode: "lines+markers", name: "pooled: share of other-modality neighbours", x: ks,
                  y: ks.map((k) => get(m, "nn_purity.pooled_fraction_neighbours_from_other_modality." + k)),
                  line: { dash: "dot", color: "#333" }, marker: { color: "#333" } });
    draw("purityK", traces, { title: { text: "NN purity vs k (selected run)", font: { size: 13 } },
      xaxis: { title: "k", type: "category" }, yaxis: { title: "fraction", range: [0, 1.02] } });
  }

  // ------------------------------------------------------------ per class
  function numCols(rows) {
    if (!rows.length) return [];
    return Object.keys(rows[0]).filter((k) => k !== "class" && k !== "group" && k !== "n"
      && rows.some((r) => isNum(r[k])));
  }
  function fillSelect(sel, cols, keep, fallbackIdx) {
    const old = sel.value;
    sel.innerHTML = cols.map((c) => '<option value="' + esc(c) + '">' + esc(pretty(c)) + "</option>").join("");
    sel.value = cols.indexOf(old) >= 0 ? old : (cols.indexOf(keep) >= 0 ? keep : cols[Math.min(fallbackIdx, cols.length - 1)]);
  }
  function renderClassScatter() {
    const rows = runs[cur].rows, x = $("xSel").value, y = $("ySel").value;
    if (!rows.length || !x || !y) { msg("classScatter", "No per-class data."); return; }
    const byGroup = {};
    rows.forEach((r) => { const g = r.group || "classes"; (byGroup[g] = byGroup[g] || []).push(r); });
    const traces = Object.keys(byGroup).sort().map((g) => ({
      type: "scatter", mode: "markers", name: g,
      x: byGroup[g].map((r) => r[x]), y: byGroup[g].map((r) => r[y]), text: byGroup[g].map((r) => r["class"]),
      hovertemplate: "%{text}<br>" + esc(pretty(x)) + ": %{x:.4f}<br>" + esc(pretty(y)) + ": %{y:.4f}<extra>" + esc(g) + "</extra>",
      marker: { size: 8, opacity: 0.8, line: { color: "#fff", width: 0.5 } } }));
    draw("classScatter", traces, { xaxis: { title: pretty(x) }, yaxis: { title: pretty(y) },
      legend: { orientation: "v", x: 1.02, y: 1 }, margin: { t: 30, l: 60, r: 10, b: 55 } });
  }
  function renderGroupBars() {
    const rows = runs[cur].rows, metric = $("gMetric").value;
    const hasGroups = rows.length && rows[0].group !== undefined;
    $("groupBlock").style.display = hasGroups ? "" : "none";
    if (!hasGroups || !metric) return;
    const acc = {};
    rows.forEach((r) => { if (isNum(r[metric])) { const a = acc[r.group] = acc[r.group] || { s: 0, n: 0 }; a.s += r[metric]; a.n += 1; } });
    const items = Object.keys(acc).map((g) => [g, acc[g].s / acc[g].n, acc[g].n]).sort((a, b) => a[1] - b[1]);
    $("groupBars").style.height = Math.max(320, items.length * 26 + 90) + "px";
    draw("groupBars", [{ type: "bar", orientation: "h", x: items.map((i) => i[1]), y: items.map((i) => i[0]),
                         text: items.map((i) => i[2] + " classes"), hovertemplate: "%{y}: %{x:.4f} (%{text})<extra></extra>",
                         marker: { color: "#2b6cb0" } }],
      { xaxis: { title: "mean " + pretty(metric) }, margin: { t: 20, l: 190, r: 16, b: 50 }, showlegend: false });
  }
  function renderTable() {
    const rows = runs[cur].rows, cols = ["class"];
    if (rows.length && rows[0].group !== undefined) cols.push("group");
    cols.push("n"); numCols(rows).forEach((c) => cols.push(c));
    const q = $("tblFilter").value.trim().toLowerCase();
    let view = rows.filter((r) => !q || String(r["class"]).toLowerCase().indexOf(q) >= 0
      || String(r.group || "").toLowerCase().indexOf(q) >= 0);
    const c = sortState.col, d = sortState.dir;
    view = view.slice().sort((a, b) => {
      const va = a[c], vb = b[c];
      if (isNum(va) && isNum(vb)) return d * (va - vb);
      if (isNum(va)) return -1;
      if (isNum(vb)) return 1;
      return d * String(va === undefined ? "" : va).localeCompare(String(vb === undefined ? "" : vb));
    });
    $("tblCount").textContent = view.length + " of " + rows.length + " classes";
    let html = "<thead><tr>" + cols.map((k) => "<th data-col='" + esc(k) + "' class='" + (k === "class" || k === "group" ? "txt" : "")
      + "'>" + esc(pretty(k)) + (k === c ? (d > 0 ? " \u25B2" : " \u25BC") : "") + "</th>").join("") + "</tr></thead><tbody>";
    view.forEach((r) => {
      html += "<tr>" + cols.map((k) => {
        if (k === "class" || k === "group") return "<td class='txt'>" + esc(r[k] === undefined ? "" : r[k]) + "</td>";
        return "<td>" + (k === "n" ? esc(r[k]) : fmt(r[k], 4)) + "</td>";
      }).join("") + "</tr>";
    });
    $("classTable").innerHTML = html + "</tbody>";
  }
  function renderPerClass() {
    const rows = runs[cur].rows, cols = numCols(rows);
    fillSelect($("xSel"), cols, "intra_var_image", 0);
    fillSelect($("ySel"), cols, "paired_cosine", 1);
    fillSelect($("gMetric"), cols, "paired_cosine", 0);
    renderClassScatter(); renderGroupBars(); renderTable();
  }

  // ------------------------------------------------------------ wiring
  function renderAll() {
    renderOverview(); renderGap(); renderAlign(); renderSep(); renderPurity(); renderPerClass();
  }
  function init() {
    $("runSel").innerHTML = runs.map((r, i) => '<option value="' + i + '">' + esc(r.name) + "</option>").join("");
    if (runs.length < 2) $("runCtl").style.display = "none";
    const ks = new Set();
    runs.forEach((r) => (get(r.metrics, "nn_purity.ks") || []).forEach((k) => ks.add(k)));
    const kl = Array.from(ks).sort((a, b) => a - b);
    $("kSel").innerHTML = kl.map((k) => '<option value="' + k + '">' + k + "</option>").join("");
    K = kl.length ? kl[kl.length - 1] : 1;
    $("kSel").value = String(K);

    $("runSel").addEventListener("change", () => { cur = parseInt($("runSel").value, 10); renderAll(); });
    $("kSel").addEventListener("change", () => { K = parseInt($("kSel").value, 10); renderOverview(); renderPurity(); });
    document.querySelectorAll('input[name="gv"]').forEach((el) => el.addEventListener("change", renderGap));
    $("showPairs").addEventListener("change", renderGap);
    $("hlClass").addEventListener("input", renderGap);
    $("xSel").addEventListener("change", renderClassScatter);
    $("ySel").addEventListener("change", renderClassScatter);
    $("gMetric").addEventListener("change", renderGroupBars);
    $("tblFilter").addEventListener("input", renderTable);
    $("classTable").addEventListener("click", (ev) => {
      const th = ev.target.closest ? ev.target.closest("th") : null;
      if (!th || !th.getAttribute("data-col")) return;
      const col = th.getAttribute("data-col");
      if (sortState.col === col) sortState.dir = -sortState.dir; else { sortState.col = col; sortState.dir = 1; }
      renderTable();
    });
    renderAll();
  }
  init();
})();
</script>
</body>
</html>
"""


def build_html(payload, use_cdn):
    try:
        import plotly
        from plotly.offline import get_plotlyjs
    except ImportError as e:
        raise ImportError("visualize_metrics.py needs plotly (pip install plotly) "
                          "for its bundled plotly.js.") from e
    if use_cdn:
        tag = f'<script src="https://cdn.plot.ly/plotly-{plotly.__version__}.min.js"></script>'
    else:
        tag = "<script>" + get_plotlyjs() + "</script>"
    data = json.dumps(clean(payload), allow_nan=False, ensure_ascii=False)
    data = data.replace("</", "<\\/")  # keep the JSON from closing the script tag
    return HTML_TEMPLATE.replace("__PLOTLY_TAG__", tag).replace("__DATA_JSON__", data)


def main():
    p = argparse.ArgumentParser(description="HTML dashboard for the embedding metrics.")
    p.add_argument("--run-dirs", type=Path, nargs="+", default=[DEFAULT_RUN_DIR],
                   help="one or more run folders (several = comparison)")
    p.add_argument("--names", nargs="+", default=None,
                   help="labels for the runs (default: folder names)")
    p.add_argument("--output", type=Path, default=None,
                   help="default: <first run dir>/metrics_dashboard.html")
    p.add_argument("--prefix", default="test", help="file prefix (default: test)")
    p.add_argument("--groups", type=Path, default=None,
                   help='JSON {"group": ["class", ...]}; default: groups of plot_decision_boundary_3d.py if present')
    p.add_argument("--no-embeddings", action="store_true",
                   help="skip the embedding plots (smaller, faster file)")
    p.add_argument("--max-points", type=int, default=20000,
                   help="max samples drawn per modality in the scatter (0 = all)")
    p.add_argument("--pair-lines", type=int, default=150,
                   help="number of matched image-audio pairs drawn as lines")
    p.add_argument("--cdn", action="store_true",
                   help="load plotly.js from a CDN (small file, needs internet)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.names is not None and len(args.names) != len(args.run_dirs):
        p.error("--names needs one label per run dir")
    names = args.names or [d.name for d in args.run_dirs]
    if len(set(names)) != len(names):
        p.error("run names must be unique (use --names)")

    rng = np.random.default_rng(args.seed)
    class_group = load_groups(args.groups)
    print("Loading runs ...")
    runs = [load_run(d, n, args.prefix, args, class_group, rng)
            for d, n in zip(args.run_dirs, names)]

    output = args.output or args.run_dirs[0] / "metrics_dashboard.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    html = build_html({"runs": runs}, args.cdn)
    output.write_text(html, encoding="utf-8")
    print(f"Saved dashboard ({len(html) / 1e6:.1f} MB) to: {output}")


if __name__ == "__main__":
    main()
    """
    python visualize_metrics.py                                   # Base_Base by default
python visualize_metrics.py --run-dirs /home/ai_aml_06/runs/Base_Base /home/ai_aml_06/runs/LoRA-ResNet18-10Frozen_Base_r8   # compare models
    """
