#!/usr/bin/env python3
"""
Interactive 3D plot of image embeddings together with the decision regions of
the model's image classifier head, saved as a single self-contained HTML file
(open it by double-clicking; no server needed, works offline).

Architecture-independent: only the linear classifier head
(`image_head.mlp.0.{weight,bias}`) is read from the checkpoint, so it works
with the Base_Base model, the LoRA-ResNet18 model, or any model whose head is
one Linear layer on top of L2-normalised embeddings.

Methods
-------
pca  : EXACT slice. Every point of a 3D grid is mapped back to the original
       embedding space (mean + a*PC1 + b*PC2 + c*PC3), re-normalised onto the
       unit sphere (the head only ever sees unit vectors) and classified by the
       real head. The regions are the model's true decision regions restricted
       to the 3D subspace spanned by the top 3 principal components.
umap / tsne : NOT invertible. Regions are a SURROGATE: a kNN fit on the 3D
       coordinates using the model's *predictions* (not ground truth).

A control panel (top-left) switches between all points, per-class centroids
or both, has one-click Hide all / Show all, and an expandable "Class groups"
section with a toggle per group of similar classes (birds, vehicles, ...). Centroids are the mean of each class's reduced 3D coordinates.

Decision regions are drawn as one translucent surface per class
(marching cubes, needs scikit-image). Without scikit-image it falls back to a
cloud of boundary voxels. Click a class in the legend to hide/show its points, centroid,
misclassified crosses AND region; double-click to isolate it.

Usage
-----
python plot_decision_boundary_3d.py
python plot_decision_boundary_3d.py --method umap --resolution 70
python plot_decision_boundary_3d.py --regions none        # points only
pip install plotly scikit-image                            # (umap: umap-learn)
"""

import argparse
import colorsys
import json
import pickle
from pathlib import Path

import numpy as np
import torch


DEFAULT_DATASET_DIR = Path("/home/ai_aml_06/datasets")
DEFAULT_RUN_DIR = Path("/home/ai_aml_06/runs/Base_Base")
DEFAULT_CHECKPOINT = DEFAULT_RUN_DIR / "checkpoints" / "best_model.pt"
DEFAULT_EMBEDDINGS = DEFAULT_RUN_DIR / "test_image_embeddings.json"



# ---------------------------------------------------------------------------
# Class groups (hand-assigned from the 309 names in name2idx.pkl). Used by the
# "Class groups" panel in the HTML. Override with --groups my_groups.json, a
# JSON object {"group name": ["class name", ...]}. Classes that are in no
# group are collected into "Other" automatically.
# ---------------------------------------------------------------------------

DEFAULT_CLASS_GROUPS = {
    "Human - speech & singing": [
        "female speech, woman speaking", "male speech, man speaking",
        "child speech, kid speaking", "female singing", "male singing",
        "child singing", "singing choir", "rapping", "yodelling", "beat boxing",
        "people whispering", "people babbling", "baby babbling", "people humming",
        "people whistling", "police radio chatter",
    ],
    "Human - crowds & emotion": [
        "people crowd", "people cheering", "people booing", "people battle cry",
        "children shouting", "people screaming", "people clapping",
        "people belly laughing", "baby laughter", "people giggling",
        "people sniggering", "baby crying", "people sobbing",
    ],
    "Human - body, eating & movement": [
        "people coughing", "people sneezing", "people nose blowing",
        "people burping", "people farting", "people hiccup", "people gargling",
        "lip smacking", "people slurping", "people eating",
        "people eating noodle", "people eating crisps", "people eating apple",
        "heart sounds, heartbeat", "people finger snapping", "people slapping",
        "people marching", "people running", "people shuffling",
        "footsteps on snow",
    ],
    "Birds": [
        "pheasant crowing", "bird wings flapping", "pigeon, dove cooing",
        "crow cawing", "chicken crowing", "chicken clucking", "owl hooting",
        "turkey gobbling", "parrot talking", "canary calling",
        "penguins braying", "wood thrush calling", "duck quacking",
        "goose honking", "baltimore oriole calling", "cuckoo bird calling",
        "mynah bird singing", "bird chirping, tweeting", "magpie calling",
        "francolin calling", "bird squawking", "barn swallow calling",
        "black capped chickadee calling", "eagle screaming", "warbler chirping",
        "woodpecker pecking tree",
    ],
    "Pets & farm animals": [
        "dog growling", "dog whimpering", "dog bow-wow", "dog barking",
        "dog howling", "dog baying", "cat growling", "cat meowing",
        "cat purring", "cat caterwauling", "cat hissing", "horse neighing",
        "horse clip-clop", "sheep bleating", "cow lowing", "cattle mooing",
        "cattle, bovinae cowbell", "pig oinking", "donkey, ass braying",
        "goat bleating", "bull bellowing",
    ],
    "Wild animals": [
        "coyote howling", "chimpanzee pant-hooting", "gibbon howling",
        "lions growling", "lions roaring", "fox barking", "elephant trumpeting",
        "cheetah chirrup", "zebra braying", "sea lion barking", "elk bugling",
        "otter growling", "whale calling", "dinosaurs bellowing",
        "alligators, crocodiles hissing", "snake rattling", "snake hissing",
        "frog croaking",
    ],
    "Small mammals": [
        "mouse pattering", "mouse squeaking", "chinchilla barking",
        "ferret dooking", "chipmunk chirping",
    ],
    "Insects": [
        "cricket chirping", "bee, wasp, etc. buzzing", "mosquito buzzing",
        "fly, housefly buzzing",
    ],
    "Road & ground vehicles": [
        "car engine starting", "race car, auto racing", "car passing by",
        "car engine knocking", "car engine idling",
        "engine accelerating, revving, vroom", "vehicle horn, car horn, honking",
        "driving buses", "driving motorcycle", "driving snowmobile",
        "reversing beeps", "ice cream truck, ice cream van",
        "opening or closing car doors", "opening or closing car electric windows",
        "skidding", "tractor digging",
    ],
    "Trains, aircraft & boats": [
        "airplane", "airplane flyby", "helicopter", "subway, metro, underground",
        "railroad car, train wagon", "train whistling", "train horning",
        "train wheels squealing", "motorboat, speedboat acceleration",
        "rowboat, canoe, kayak rowing", "sailing", "roller coaster running",
    ],
    "Sirens, alarms & signals": [
        "ambulance siren", "police car (siren)", "fire truck siren",
        "civil defense siren", "alarm clock ringing", "smoke detector beeping",
        "air horn", "foghorn", "telephone bell ringing", "cell phone buzzing",
        "church bell ringing",
    ],
    "Strings": [
        "playing bass guitar", "playing acoustic guitar",
        "playing steel guitar, slide guitar", "playing electric guitar",
        "tapping guitar", "playing violin, fiddle", "playing double bass",
        "playing cello", "playing harp", "playing banjo", "playing ukulele",
        "playing mandolin", "playing sitar", "playing erhu", "playing zither",
    ],
    "Keyboards & electronic": [
        "playing piano", "playing harpsichord", "playing electronic organ",
        "playing hammond organ", "playing synthesizer", "playing theremin",
    ],
    "Winds & brass": [
        "playing bassoon", "playing cornet", "playing harmonica", "playing oboe",
        "playing trombone", "playing trumpet", "playing flute",
        "playing bagpipes", "playing french horn", "playing clarinet",
        "playing saxophone", "playing didgeridoo", "playing bugle",
        "playing shofar", "playing accordion",
    ],
    "Percussion & bells": [
        "playing bongo", "playing congas", "playing bass drum", "playing tabla",
        "playing washboard", "playing drum kit", "playing snare drum",
        "playing timpani", "playing tympani", "playing castanets",
        "playing cymbal", "playing steelpan", "playing tambourine",
        "playing djembe", "playing timbales", "playing guiro", "playing gong",
        "playing glockenspiel", "playing marimba, xylophone",
        "playing vibraphone", "playing tuning fork", "singing bowl",
        "wind chime",
    ],
    "Music - ensemble & production": [
        "orchestra", "metronome", "disc scratching",
    ],
    "Weather & nature": [
        "wind noise", "raining", "thunder", "hail", "ice cracking",
        "wind rustling leaves", "tornado roaring", "volcano explosion",
        "fire crackling",
    ],
    "Water": [
        "waterfall burbling", "stream burbling", "ocean burbling", "sea waves",
        "underwater bubbling", "splashing water", "sloshing water",
        "squishing water", "spraying water", "pumping water",
    ],
    "Sports & games": [
        "playing tennis", "playing volleyball", "playing table tennis",
        "playing squash", "playing lacrosse", "playing hockey",
        "playing badminton", "golf driving", "playing darts", "skateboarding",
        "skiing", "basketball bounce", "bowling impact", "striking bowling",
        "striking pool", "shot football", "rope skipping",
        "bouncing on trampoline", "swimming", "scuba diving", "tap dancing",
    ],
    "Weapons, explosions & fire": [
        "cap gun shooting", "lighting firecrackers", "machine gun shooting",
        "fireworks banging", "firing cannon", "firing muskets", "missile launch",
        "strike lighter", "blowtorch igniting",
    ],
    "Tools & machinery": [
        "hammering nails", "arc welding", "planing timber", "chainsawing trees",
        "lawn mowing", "lathe spinning", "sharpen knife",
        "electric grinder grinding", "hedge trimmer running", "forging swords",
        "chopping wood", "using sewing machines",
    ],
    "Household & office": [
        "toilet flushing", "cupboard opening or closing",
        "opening or closing drawers", "sliding door", "door slamming",
        "vacuum cleaner cleaning floors", "eletric blender running",
        "electric shaver, electric razor shaving", "hair dryer drying",
        "cutting hair with electric trimmers", "printer printing",
        "typing on computer keyboard", "typing on typewriter", "mouse clicking",
        "running electric fan", "air conditioning noise",
        "bathroom ventilation fan running", "plastic bottle crushing",
        "ripping paper", "writing on blackboard with chalk", "chopping food",
        "eating with cutlery", "popping popcorn", "slot machine",
    ],
}


def resolve_groups(present_names, groups_path=None):
    """Return [(group_name, [class names present in the plot]), ...].
    Validates against the real class names, warns about typos/duplicates and
    puts any unassigned class into "Other"."""
    if groups_path is not None:
        with open(groups_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = DEFAULT_CLASS_GROUPS

    present = set(present_names)
    assigned, result, unknown = set(), [], []
    for group, members in raw.items():
        kept = []
        for name in members:
            if name in assigned:
                print(f"[groups] '{name}' appears in more than one group; "
                      f"keeping the first ('{group}' ignored for it).")
                continue
            if name not in present:
                unknown.append(name)
                continue
            assigned.add(name)
            kept.append(name)
        if kept:
            result.append((group, kept))

    leftovers = [n for n in present_names if n not in assigned]
    if leftovers:
        result.append(("Other", leftovers))
    if unknown and groups_path is not None:
        print(f"[groups] {len(unknown)} names in the groups file are not in the "
              f"plotted classes (ignored): {unknown[:5]}{' ...' if len(unknown) > 5 else ''}")

    print(f"Class groups: {len(result)} groups covering {len(present)} classes "
          f"({len(leftovers)} unassigned -> 'Other')")
    for g, members in result:
        print(f"  {g}: {len(members)}")
    return result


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
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    w_key, b_key = f"{head_name}.mlp.0.weight", f"{head_name}.mlp.0.bias"
    if w_key not in state or b_key not in state:
        head_keys = [k for k in state if "head" in k]
        raise KeyError(f"Could not find {w_key}/{b_key}. Head-like keys: {head_keys}")
    return state[w_key].float().numpy(), state[b_key].float().numpy()


# ---------------------------------------------------------------------------
# Classifier + projection
# ---------------------------------------------------------------------------

def l2_normalize(x, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def predict(embeddings, W, b):
    """Class indices the head outputs (embeddings re-normalised to unit length)."""
    return (l2_normalize(embeddings) @ W.T + b).argmax(axis=1)


def reduce_to_3d(X, method, seed):
    """Returns (Z [N,3], reducer-or-None, description)."""
    if method == "pca":
        from sklearn.decomposition import PCA

        reducer = PCA(n_components=3, random_state=seed)
        Z = reducer.fit_transform(X)
        v = reducer.explained_variance_ratio_
        return Z, reducer, (
            f"PCA 3D (PC1 {v[0]:.1%}, PC2 {v[1]:.1%}, PC3 {v[2]:.1%}; "
            f"total {v.sum():.1%} of variance)"
        )

    if method == "umap":
        try:
            import umap
        except ImportError as e:
            raise ImportError("method 'umap' requires: pip install umap-learn") from e
        reducer = umap.UMAP(n_components=3, metric="cosine", random_state=seed)
        return reducer.fit_transform(X), None, "UMAP 3D (cosine)"

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = float(min(30, max(5, (len(X) - 1) / 3)))
        Z = TSNE(
            n_components=3, init="pca", metric="cosine",
            perplexity=perplexity, random_state=seed,
        ).fit_transform(X)
        return Z, None, f"t-SNE 3D (perplexity {perplexity:.0f})"

    raise ValueError(f"Unknown method: {method}")


def compute_volume(Z, X, W, b, reducer, method, resolution, margin=0.08,
                   chunk=20000, knn_k=15):
    """Classify every point of a 3D grid.
    Returns (axes (xs, ys, zs), label_volume [R,R,R] indexed [x,y,z], fidelity)."""
    span = Z.max(axis=0) - Z.min(axis=0)
    lo, hi = Z.min(axis=0) - margin * span, Z.max(axis=0) + margin * span
    axes = tuple(np.linspace(lo[i], hi[i], resolution) for i in range(3))
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]

    model_pred = predict(X, W, b)

    if method == "pca":
        labels = np.empty(len(grid), dtype=np.int64)
        for i in range(0, len(grid), chunk):
            labels[i:i + chunk] = predict(reducer.inverse_transform(grid[i:i + chunk]), W, b)
        # Fidelity: classify each point as seen in the 3D subspace (off-subspace
        # residual discarded) and compare with the head's real prediction.
        fidelity = float((predict(reducer.inverse_transform(Z), W, b) == model_pred).mean())
    else:
        from sklearn.neighbors import KNeighborsClassifier

        knn = KNeighborsClassifier(n_neighbors=knn_k).fit(Z, model_pred)
        labels = knn.predict(grid)
        fidelity = float(knn.score(Z, model_pred))  # optimistic (training agreement)

    return axes, labels.reshape(gx.shape), fidelity


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
         "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def make_colors(n):
    if n <= 10:
        return TAB10[:n]
    colors = []
    for i in range(n):  # golden-ratio hue spacing keeps neighbours distinct
        h = (i * 0.61803398875) % 1.0
        s, v = (0.75, 0.95) if i % 2 == 0 else (0.55, 0.80)
        r, g, bl = colorsys.hsv_to_rgb(h, s, v)
        colors.append(f"rgb({int(r*255)},{int(g*255)},{int(bl*255)})")
    return colors


def region_traces(go, axes, volume, present_classes, colors, idx2name,
                  mode, opacity, smooth):
    """Plotly traces drawing the decision regions, grouped by class."""
    xs, ys, zs = axes
    spacing = np.array([a[1] - a[0] for a in axes])
    origin = np.array([a[0] for a in axes])
    traces = []

    if mode == "surfaces":
        try:
            from scipy.ndimage import gaussian_filter
            from skimage.measure import marching_cubes
        except ImportError:
            print("scikit-image not found (pip install scikit-image); "
                  "falling back to boundary voxels.")
            mode = "voxels"

    if mode == "surfaces":
        for c in present_classes:
            ind = (volume == c).astype(np.float32)
            if ind.max() == 0:
                continue
            # Pad with zeros so each region is a closed shape bounded by the box.
            ind = np.pad(ind, 1)
            if smooth > 0:
                ind = gaussian_filter(ind, sigma=smooth)
            try:
                verts, faces, _, _ = marching_cubes(ind, level=0.5, spacing=tuple(spacing))
            except (ValueError, RuntimeError):
                continue
            verts = verts + origin - spacing  # undo padding offset
            traces.append(go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=colors[c], opacity=opacity, flatshading=True,
                name=f"{idx2name[c]} region", meta=dict(role="region", cls=idx2name[c]),
                showlegend=False, hoverinfo="skip",
            ))
        return traces

    if mode == "voxels":
        boundary = np.zeros(volume.shape, dtype=bool)
        for axis in range(3):
            diff = np.diff(volume, axis=axis) != 0
            lo_sl = [slice(None)] * 3
            hi_sl = [slice(None)] * 3
            lo_sl[axis], hi_sl[axis] = slice(0, -1), slice(1, None)
            boundary[tuple(lo_sl)] |= diff
            boundary[tuple(hi_sl)] |= diff
        ix, iy, iz = np.nonzero(boundary)
        lab = volume[ix, iy, iz]
        for c in present_classes:
            m = lab == c
            if not m.any():
                continue
            traces.append(go.Scatter3d(
                x=xs[ix[m]], y=ys[iy[m]], z=zs[iz[m]], mode="markers",
                marker=dict(size=2.5, color=colors[c], opacity=0.25),
                name=f"{idx2name[c]} region", meta=dict(role="region", cls=idx2name[c]),
                showlegend=False, hoverinfo="skip",
            ))
    return traces


INTERACTION_JS = """
(function () {
  var gd = document.getElementById('{plot_id}');
  var GROUPS = __GROUPS__;
  var state = { view: '__START_VIEW__', hidden: {} };
  var classes = [];
  gd.data.forEach(function (t) {
    var m = t.meta || {};
    if (m.role === 'legend') classes.push(m.cls);
  });
  var ui = { viewBtns: {}, groups: [] };

  function apply() {
    var vis = gd.data.map(function (t) {
      var m = t.meta || {};
      var hid = !!state.hidden[m.cls];
      if (m.role === 'legend') return hid ? 'legendonly' : true;
      if (hid) return false;
      if (m.role === 'region') return true;
      if (m.role === 'points' || m.role === 'miss') return state.view !== 'centroids';
      if (m.role === 'centroid') return state.view !== 'all';
      return true;
    });
    Plotly.restyle(gd, { visible: vis });
    syncUI();
  }

  function setHidden(names, hide) {
    names.forEach(function (n) {
      if (hide) state.hidden[n] = true; else delete state.hidden[n];
    });
    apply();
  }

  function only(names) {
    var keep = {};
    names.forEach(function (n) { keep[n] = true; });
    state.hidden = {};
    classes.forEach(function (n) { if (!keep[n]) state.hidden[n] = true; });
    apply();
  }

  function visibleCount(names) {
    return names.filter(function (n) { return !state.hidden[n]; }).length;
  }

  function syncUI() {
    Object.keys(ui.viewBtns).forEach(function (k) {
      ui.viewBtns[k].className = 'dbp-btn' + (state.view === k ? ' active' : '');
    });
    ui.groups.forEach(function (g) {
      var v = visibleCount(g.names);
      g.box.checked = (v === g.names.length);
      g.box.indeterminate = (v > 0 && v < g.names.length);
      g.count.textContent = v + '/' + g.names.length;
    });
  }

  // Legend: single click toggles a class, double click isolates it.
  gd.on('plotly_legendclick', function (ev) {
    var m = ev.data[ev.curveNumber].meta || {};
    if (m.role === 'legend') setHidden([m.cls], !state.hidden[m.cls]);
    return false;
  });
  gd.on('plotly_legenddoubleclick', function (ev) {
    var m = ev.data[ev.curveNumber].meta || {};
    if (m.role !== 'legend') return false;
    var isolated = !state.hidden[m.cls] && classes.every(function (n) {
      return n === m.cls || state.hidden[n];
    });
    if (isolated) { state.hidden = {}; apply(); } else { only([m.cls]); }
    return false;
  });

  // ---- control panel (plain DOM, no external files) ----
  var css = document.createElement('style');
  css.textContent =
    '.dbp-panel{position:fixed;top:96px;left:12px;z-index:1000;width:280px;' +
    'max-height:calc(100vh - 110px);overflow-y:auto;background:rgba(255,255,255,.93);' +
    'border:1px solid #ccc;border-radius:8px;padding:8px 10px;' +
    'font:12px/1.35 system-ui,sans-serif;color:#222;box-shadow:0 1px 6px rgba(0,0,0,.15)}' +
    '.dbp-row{display:flex;align-items:center;gap:6px;margin:4px 0;flex-wrap:wrap}' +
    '.dbp-lab{width:54px;font-weight:600}' +
    '.dbp-btn{border:1px solid #bbb;background:#f5f5f5;border-radius:5px;' +
    'padding:3px 8px;cursor:pointer;font:inherit;color:inherit}' +
    '.dbp-btn:hover{background:#e6e6e6}' +
    '.dbp-btn.active{background:#2b6cb0;color:#fff;border-color:#2b6cb0}' +
    '.dbp-sum{cursor:pointer;font-weight:600;margin-top:6px}' +
    '.dbp-grp{display:flex;align-items:center;gap:6px;padding:2px 0}' +
    '.dbp-grp label{flex:1;cursor:pointer}' +
    '.dbp-cnt{color:#777;font-variant-numeric:tabular-nums}' +
    '.dbp-only{border:none;background:none;color:#2b6cb0;cursor:pointer;font:inherit;padding:0 2px}' +
    '.dbp-only:hover{text-decoration:underline}';
  document.head.appendChild(css);

  function mk(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function button(label, handler) {
    var b = mk('button', 'dbp-btn', label);
    b.addEventListener('click', handler);
    return b;
  }

  var panel = mk('div', 'dbp-panel');

  var rowView = mk('div', 'dbp-row');
  rowView.appendChild(mk('span', 'dbp-lab', 'View'));
  [['all', 'All points'], ['centroids', 'Centroids'], ['both', 'Both']].forEach(function (v) {
    var b = button(v[1], function () { state.view = v[0]; apply(); });
    ui.viewBtns[v[0]] = b;
    rowView.appendChild(b);
  });
  panel.appendChild(rowView);

  var rowAll = mk('div', 'dbp-row');
  rowAll.appendChild(mk('span', 'dbp-lab', 'Classes'));
  rowAll.appendChild(button('Hide all', function () { setHidden(classes, true); }));
  rowAll.appendChild(button('Show all', function () { setHidden(classes, false); }));
  panel.appendChild(rowAll);

  if (GROUPS.length) {
    var det = mk('details', '');
    det.appendChild(mk('summary', 'dbp-sum', 'Class groups (' + GROUPS.length + ')'));
    GROUPS.forEach(function (g) {
      var names = g[1];
      var row = mk('div', 'dbp-grp');
      var box = mk('input', '');
      box.setAttribute('type', 'checkbox');
      box.addEventListener('change', function () { setHidden(names, !box.checked); });
      var lab = mk('label', '', g[0]);
      lab.addEventListener('click', function () { box.click(); });
      var cnt = mk('span', 'dbp-cnt', '');
      var onlyBtn = mk('button', 'dbp-only', 'only');
      onlyBtn.addEventListener('click', function () { only(names); });
      row.appendChild(box); row.appendChild(lab); row.appendChild(cnt); row.appendChild(onlyBtn);
      det.appendChild(row);
      ui.groups.push({ names: names, box: box, count: cnt });
    });
    panel.appendChild(det);
  }

  document.body.appendChild(panel);
  syncUI();
})();
"""


def plot_embeddings_3d(
    embeddings_json,
    checkpoint,
    labels_path,
    output_path,
    method="pca",
    head_name="image_head",
    resolution=60,
    regions="surfaces",
    region_opacity=0.12,
    smooth=1.0,
    point_size=3.5,
    use_cdn=False,
    seed=42,
    start_view="all",
    centroid_labels=True,
    groups_path=None,
    use_groups=True,
):
    """Reduce embeddings to 3D, draw the classifier's decision regions and
    save an interactive HTML file. Returns a dict with the results.

    start_view: "all", "centroids" or "both" (buttons in the plot switch it)."""
    if start_view not in ("all", "centroids", "both"):
        raise ValueError("start_view must be 'all', 'centroids' or 'both'")
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError("This script requires: pip install plotly") from e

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

    Z, reducer, method_desc = reduce_to_3d(X, method, seed)
    colors = make_colors(n_classes)
    present = np.unique(y_true)

    fig = go.Figure()

    fidelity = None
    if regions != "none":
        axes, volume, fidelity = compute_volume(Z, X, W, b, reducer, method, resolution)
        for tr in region_traces(go, axes, volume, present, colors, idx2name,
                                regions, region_opacity, smooth):
            fig.add_trace(tr)
    else:
        pass  # points only; no volume is computed, so no fidelity is reported
    regions_end = len(fig.data)

    def visible_for(role, view):
        """Initial visibility; the embedded JS applies the same rules live."""
        if role in ("legend", "region"):
            return True
        if role in ("points", "miss"):
            return view != "centroids"
        return view != "all"  # centroid

    # Legend entries come from dedicated empty "proxy" traces, one per class.
    # Real traces never show in the legend; the embedded JS maps a click on a
    # class to ALL of its traces (points, misclassified crosses, centroid,
    # region) for whichever view is active.
    for c in present:
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode="markers",
            marker=dict(size=8, color=colors[c]),
            name=idx2name[c], showlegend=True, hoverinfo="skip",
            meta=dict(role="legend", cls=idx2name[c]),
        ))

    # One points trace per class.
    for c in present:
        m = y_true == c
        hover = [
            f"{names[i]}<br>true: {idx2name[y_true[i]]}<br>pred: {idx2name[y_pred[i]]}"
            for i in np.nonzero(m)[0]
        ]
        fig.add_trace(go.Scatter3d(
            x=Z[m, 0], y=Z[m, 1], z=Z[m, 2], mode="markers",
            marker=dict(size=point_size, color=colors[c],
                        line=dict(color="white", width=0.5)),
            name=idx2name[c], showlegend=False,
            text=hover, hoverinfo="text",
            meta=dict(role="points", cls=idx2name[c]),
        ))

    # Misclassified crosses, one trace per class so the legend can hide them.
    for c in present:
        mw = (y_true == c) & wrong
        if not mw.any():
            continue
        fig.add_trace(go.Scatter3d(
            x=Z[mw, 0], y=Z[mw, 1], z=Z[mw, 2], mode="markers",
            marker=dict(size=point_size + 2, color="black", symbol="x"),
            name=f"{idx2name[c]} misclassified", showlegend=False,
            hoverinfo="skip", meta=dict(role="miss", cls=idx2name[c]),
        ))

    # Per-class centroids (mean of the reduced 3D coordinates of each class).
    for c in present:
        m = y_true == c
        centroid = Z[m].mean(axis=0)
        hover = f"{idx2name[c]} centroid<br>{int(m.sum())} points"
        if method == "pca":  # exact: the head can classify the centroid itself
            cp = int(predict(reducer.inverse_transform(centroid[None]), W, b)[0])
            hover += f"<br>head predicts: {idx2name[cp]}"
        fig.add_trace(go.Scatter3d(
            x=[centroid[0]], y=[centroid[1]], z=[centroid[2]],
            mode="markers+text" if centroid_labels else "markers",
            marker=dict(size=9, color=colors[c], symbol="diamond",
                        line=dict(color="black", width=2)),
            text=[idx2name[c]] if centroid_labels else None,
            textposition="top center",
            name=f"{idx2name[c]} centroid", showlegend=False,
            hovertext=[hover], hoverinfo="text",
            meta=dict(role="centroid", cls=idx2name[c]),
        ))

    for trace in fig.data:
        role = (trace.meta or {}).get("role", "region")
        trace.visible = visible_for(role, start_view)

    if method == "pca":
        note, fid_label = "exact decision regions in the top-3-PC subspace", "subspace fidelity"
    else:
        note, fid_label = "SURROGATE regions: kNN fit on model predictions", "kNN agreement"
    subtitle = (f"accuracy {accuracy:.1%} | {int(wrong.sum())}/{len(y_true)} "
                f"misclassified (black \u00d7)")
    if fidelity is not None:
        subtitle += f" | {fid_label} {fidelity:.1%}"

    fig.update_layout(
        title=dict(text=f"{method_desc}<br><sup>{note}<br>{subtitle}</sup>"),
        scene=dict(xaxis_title="dim 1", yaxis_title="dim 2", zaxis_title="dim 3",
                   aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=90, b=0),
        height=850,
    )

    groups = (resolve_groups([idx2name[c] for c in present], groups_path)
              if use_groups else [])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn" if use_cdn else True,  # True = fully offline
        full_html=True,
        post_script=(INTERACTION_JS
                     .replace("__START_VIEW__", start_view)
                     .replace("__GROUPS__", json.dumps(groups))),
    )

    print(f"Method: {method_desc}")
    print(f"Accuracy on plotted embeddings: {accuracy:.2%}")
    if fidelity is not None:
        print(f"{fid_label}: {fidelity:.2%}")
    print(f"Saved interactive plot to: {output_path}")

    return {"names": names, "coords_3d": Z, "y_true": y_true, "y_pred": y_pred,
            "accuracy": accuracy, "fidelity": fidelity}


def main():
    p = argparse.ArgumentParser(
        description="Interactive 3D embeddings + classifier decision regions (HTML)."
    )
    p.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--labels", type=Path, default=DEFAULT_DATASET_DIR / "name2idx.pkl")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--method", choices=["pca", "umap", "tsne"], default="pca")
    p.add_argument("--head", default="image_head")
    p.add_argument("--resolution", type=int, default=60,
                   help="grid points per axis (cost grows with the cube)")
    p.add_argument("--regions", choices=["surfaces", "voxels", "none"], default="surfaces")
    p.add_argument("--region-opacity", type=float, default=0.12)
    p.add_argument("--smooth", type=float, default=1.0,
                   help="gaussian smoothing of region surfaces (0 = blocky)")
    p.add_argument("--point-size", type=float, default=3.5)
    p.add_argument("--cdn", action="store_true",
                   help="load plotly.js from a CDN (smaller file, needs internet)")
    p.add_argument("--start-view", choices=["all", "centroids", "both"], default="all",
                   help="which view the HTML opens in (buttons switch it)")
    p.add_argument("--no-centroid-labels", action="store_true",
                   help="hide class names printed next to centroids")
    p.add_argument("--groups", type=Path, default=None,
                   help='JSON file {"group": ["class", ...]} replacing the built-in groups')
    p.add_argument("--no-groups", action="store_true",
                   help="omit the class-groups panel")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    for path in (args.embeddings, args.checkpoint, args.labels):
        if not path.exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")

    output = args.output or args.embeddings.parent / f"decision_boundary_3d_{args.method}.html"
    plot_embeddings_3d(
        embeddings_json=args.embeddings,
        checkpoint=args.checkpoint,
        labels_path=args.labels,
        output_path=output,
        method=args.method,
        head_name=args.head,
        resolution=args.resolution,
        regions=args.regions,
        region_opacity=args.region_opacity,
        smooth=args.smooth,
        point_size=args.point_size,
        use_cdn=args.cdn,
        seed=args.seed,
        start_view=args.start_view,
        centroid_labels=not args.no_centroid_labels,
        groups_path=args.groups,
        use_groups=not args.no_groups,
    )


if __name__ == "__main__":
    main()
    """python plot_decision_boundary_3d.py --start-view centroids"""
