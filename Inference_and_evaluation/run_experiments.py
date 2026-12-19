"""Run all journeys and analogies for every model. Put next to centroid_analysis.py."""
import argparse
import base64
import difflib
import html
from pathlib import Path

import numpy as np
import pandas as pd

import centroid_analysis as ca

JOURNEYS = {
    "same_animal": [("dog barking", "dog howling"), ("cat purring", "cat growling")],
    "related": [("dog howling", "cat meowing"), ("cat purring", "lion roaring"),
                ("male speech, man speaking", "male singing"),
                ("playing violin, fiddle", "playing double bass"),
                ("raining", "waterfall burbling"), ("thunder", "fireworks banging")],
    "sound_alike": [("baby crying", "cat caterwauling"), ("raining", "fire crackling"),
                    ("typing on computer keyboard", "tap dancing")],
    "unrelated_control": [("dog barking", "playing piano"), ("train horning", "frog croaking")],
}
# a is to b as c is to d
ANALOGIES = [
    ("male speech, man speaking", "female speech, woman speaking", "male singing", "female singing"),
    ("male speech, man speaking", "child speech, kid speaking", "male singing", "child singing"),
    ("baby laughter", "baby crying", "people giggling", "people sobbing"),
    ("dog barking", "dog growling", "lion roaring", "lion growling"),
    ("dog barking", "dog howling", "fox barking", "coyote howling"),
    ("playing acoustic guitar", "playing electric guitar", "playing double bass", "playing bass guitar"),
]
STEPS = np.linspace(0.1, 0.9, 9)


def path(C, i, j):
    """Nearest class at each step from i to j."""
    w = float(ca.angles(C[i], C[j]))
    found = []
    for t in STEPS:
        d = ca.angles(ca.unit(np.sin((1 - t) * w) * C[i] + np.sin(t * w) * C[j]), C)
        d[[i, j]] = np.inf
        found.append(int(d.argmin()))
    return found


def overlap(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def rank(C, query, target, exclude):
    """Position of the target class among the neighbours of query (1 = nearest)."""
    s = C @ query
    s[exclude] = -np.inf
    return int((s > s[target]).sum()) + 1


def example(data, classes, C, c, files):
    """The most typical sample of class c that has a file."""
    x, y, ids, _ = data
    rows = np.where(y == classes[c])[0]
    for r in rows[np.argsort(ca.unit(x[rows]) @ C[c])[::-1]]:
        key = str(ids[r])
        for name in (key, key.rsplit("_", 1)[0], key.rsplit("_", 2)[0]):
            if name in files:
                return key, files[name]
    return None, None


def embed(path, mime):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def row(mod, data, classes, C, i, j, files, wav_dir):
    """One journey as a row of cards: A, the classes in between, B."""
    steps = [i] + [m for m in dict.fromkeys(path(C, i, j)) if m not in (i, j)] + [j]
    cards = []
    for n, c in enumerate(steps, 1):
        key, f = example(data, classes, C, c, files)
        media = "<p>file not found</p>"
        if f and mod == "image":
            mime = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
            media = f'<img src="{embed(f, mime)}">'
        elif f:
            wav = wav_dir / f"{n:02d}_{key}.wav".replace(" ", "-")
            try:
                if not wav.exists():                 # convert each file only once
                    wav_dir.mkdir(parents=True, exist_ok=True)
                    ca.mfcc_to_wav(f, wav)
                media = f'<audio controls src="{embed(wav, "audio/wav")}"></audio>'
            except Exception as e:
                media = f"<p>no audio: {html.escape(str(e))}</p>"
        cards.append(f"<figure>{media}<figcaption><b>{html.escape(str(classes[c]))}</b><br>"
                     f"to start {1 - float(C[c] @ C[i]):.3f}<br>"
                     f"to end {1 - float(C[c] @ C[j]):.3f}</figcaption></figure>")
    return f'<h3>{mod}</h3><div class="row">' + "<span>&rarr;</span>".join(cards) + "</div>"


def plots(mod, classes, C, i, j):
    """2D and 3D view of the centroids, with the journey joined by a line."""
    import plotly.graph_objects as go
    steps = [i] + [m for m in dict.fromkeys(path(C, i, j)) if m not in (i, j)] + [j]
    mean = C[steps].mean(0)
    Vt = np.linalg.svd(C[steps] - mean, full_matrices=False)[2]   # PCA of the journey
    parts = []
    for dim in (2, 3):
        if len(Vt) < dim:
            continue
        Z = (C - mean) @ Vt[:dim].T
        Scatter = go.Scatter if dim == 2 else go.Scatter3d
        xyz = lambda idx: {ax: Z[idx, d] for d, ax in enumerate("xyz"[:dim])}
        fig = go.Figure()
        fig.add_trace(Scatter(**xyz(slice(None)), mode="markers", name="other classes",
                              text=classes, hoverinfo="text",
                              marker=dict(color="lightgrey", size=4)))
        fig.add_trace(Scatter(**xyz(steps), mode="lines+markers+text", name="journey",
                              text=[f"{n}. {classes[c]}" for n, c in enumerate(steps, 1)],
                              textposition="top center", hoverinfo="text",
                              marker=dict(size=9 if dim == 2 else 6,
                                          color=list(range(len(steps))), colorscale="Bluered")))
        fig.update_layout(title=f"{mod} centroids, {dim}D", height=550)
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn"))
    return "\n".join(parts)


def distance_plot(mod, classes, C, i, j, out):
    """Picture: classes on the way from A to B and their distance to both."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, B = classes[i], classes[j]
    found = [m for m in dict.fromkeys(path(C, i, j)) if m not in (i, j)]
    ang = ca.angles(C[found], C[[i, j]])
    pos = ang[:, 0] / np.maximum(ang.sum(1), 1e-12)
    off = ang.sum(1) / max(float(ca.angles(C[i], C[j])), 1e-6) - 1
    dist = 1 - C[found] @ C[[i, j]].T

    fig, (top, bot) = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    top.plot([0, 1], [0, 0], color="grey")
    top.scatter([0, 1], [0, 0], s=200, marker="s", color=["#1f77b4", "#ff7f0e"])
    top.scatter(pos, off, color="black")
    for n, (px, py) in enumerate(zip(pos, off), 1):
        top.annotate(str(n), (px, py), xytext=(4, 4), textcoords="offset points")
    top.set_xticks([0, 0.5, 1], [A, "middle", B])
    top.set_ylabel("extra detour (0 = on the line)")
    top.set_title(f"{mod}: distance between '{A}' and '{B}' = {1 - float(C[i] @ C[j]):.3f}")

    x = np.arange(len(found))
    for col, (name, color) in enumerate([(A, "#1f77b4"), (B, "#ff7f0e")]):
        bars = bot.bar(x + (col - 0.5) * 0.4, dist[:, col], 0.4, color=color, label=f"to {name}")
        bot.bar_label(bars, fmt="%.3f", fontsize=7)
    bot.set_xticks(x, [f"{n}. {classes[m]}" for n, m in enumerate(found, 1)],
                   rotation=30, ha="right")
    bot.set_ylabel("cosine distance")
    bot.legend()
    file = out / f"journey_{mod}.png"
    fig.savefig(file, dpi=110)
    plt.close(fig)
    return f'<img class="wide" src="{embed(file, "image/png")}">'


STYLE = """<meta charset="utf-8"><style>
body{font-family:sans-serif;margin:20px}
.row{display:flex;align-items:center;gap:8px;overflow-x:auto;padding-bottom:8px}
figure{margin:0;width:200px;flex:none;text-align:center;font-size:13px}
img,audio{width:200px}
img.wide{width:100%;max-width:1200px;display:block;margin:12px 0}
</style>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*")
    p.add_argument("--runs", default=str(Path(__file__).resolve().parent.parent / "runs"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="centroid_results/comparisons")
    root = Path(__file__).resolve().parent.parent
    p.add_argument("--images-dir", default=str(root / "datasets" / "test"))
    p.add_argument("--audio-dir", default=str(root / "datasets" / "audio"))
    p.add_argument("--pair", nargs=2, help="only this journey instead of the whole list")
    a = p.parse_args()
    journey_list = {"chosen": [tuple(a.pair)]} if a.pair else JOURNEYS
    images = {f.stem: f for f in Path(a.images_dir).rglob("*")
              if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
    audios = {f.name: f for f in Path(a.audio_dir).rglob("*") if f.is_file()}
    print(f"{len(images)} image files, {len(audios)} audio files")
    if not hasattr(ca, "mfcc_to_wav"):
        print("mfcc_to_wav not found in centroid_analysis.py: the HTML will have no sound")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    try:  # optional independent judge of the class names
        from sentence_transformers import SentenceTransformer
        text = SentenceTransformer("all-MiniLM-L6-v2")
    except ImportError:
        text = None
        print("sentence-transformers not installed: no relatedness scores")

    journeys, analogies, summary = [], [], []
    for folder in sorted(d for d in Path(a.runs).iterdir() if d.is_dir()):
        if a.models and folder.name not in a.models:
            continue
        try:
            data = ca.get_data(folder, a.split)
        except (KeyError, ValueError) as e:
            print(f"[skipped] {folder.name}: {e}")
            continue
        print(folder.name)
        (xi, yi, *_), (xa, ya, *_) = data["image"], data["audio"]
        classes = np.array(sorted(set(yi) & set(ya)))
        index = {str(c): n for n, c in enumerate(classes)}
        Ci, _ = ca.centroids(xi, yi, classes)
        Ca, _ = ca.centroids(xa, ya, classes)
        T = None if text is None else text.encode([str(c) for c in classes], normalize_embeddings=True)

        def known(names):
            missing = [n for n in names if n not in index]
            for n in missing:
                print(f"  unknown class '{n}', similar: {difflib.get_close_matches(n, index)}")
            return not missing

        # chance level for image/audio agreement: random pairs
        rng = np.random.default_rng(0)
        chance = np.mean([overlap(path(Ci, i, j), path(Ca, i, j)) for i, j in
                          (rng.choice(len(classes), 2, replace=False) for _ in range(300))])

        for group, pairs in journey_list.items():
            for A, B in pairs:
                if not known((A, B)):
                    continue
                i, j = index[A], index[B]
                paths = {"image": path(Ci, i, j), "audio": path(Ca, i, j)}
                for mod, ids in paths.items():
                    score = np.nan
                    if T is not None:
                        rel = (T @ T[i] + T @ T[j]) / 2
                        others = np.delete(rel, [i, j])
                        score = 100 * np.mean([(others < rel[m]).mean() for m in ids])
                    journeys.append({
                        "model": folder.name, "group": group, "A": A, "B": B, "modality": mod,
                        "classes": " > ".join(dict.fromkeys(str(classes[m]) for m in ids)),
                        "relatedness": score,
                        "image_audio_overlap": overlap(paths["image"], paths["audio"]),
                        "chance_overlap": chance})
                d = out / f"{A}_{B}".replace(" ", "-") / folder.name     # experiment, then model
                d.mkdir(parents=True, exist_ok=True)
                page = [STYLE, f"<h1>{html.escape(folder.name)}</h1>"]
                page.append(f"<h2>{html.escape(A)} &rarr; {html.escape(B)} ({group})</h2>")
                page.append(row("image", data["image"], classes, Ci, i, j, images, d / "audio"))
                page.append(row("audio", data["audio"], classes, Ca, i, j, audios, d / "audio"))
                page.append(plots("image", classes, Ci, i, j))
                page.append(plots("audio", classes, Ca, i, j))
                page.append(distance_plot("image", classes, Ci, i, j, d))
                page.append(distance_plot("audio", classes, Ca, i, j, d))
                page_file = d / f"{d.parent.name}.html"           # named after the experiment
                page_file.write_text("\n".join(page), encoding="utf-8")
                print(f"  saved {page_file}")

        for names in ([] if a.pair else ANALOGIES):
            if not known(names):
                continue
            i, j, k, m = (index[n] for n in names)
            # image_from_audio: the audio direction a->b applied to images
            for mod, C, D in (("image", Ci, Ci), ("audio", Ca, Ca), ("image_from_audio", Ci, Ca), ("audio_from_image", Ca, Ci)):
                query = ca.unit(D[j] - D[i] + C[k])
                s = C @ query
                s[[i, j, k]] = -np.inf
                u, v = ca.unit(D[j] - D[i]), ca.unit(C[m] - C[k])
                analogies.append({
                    "model": folder.name, "modality": mod,
                    "analogy": f"{names[0]} : {names[1]} :: {names[2]} : {names[3]}",
                    "predicted": str(classes[s.argmax()]),
                    "rank": rank(C, query, m, [i, j, k]),
                    "rank_without_offset": rank(C, C[k], m, [i, j, k]),
                    "direction_cos": float(u @ v)})

    J, A_ = pd.DataFrame(journeys), pd.DataFrame(analogies)
    if a.pair:      # keep the results of the full run
        return
    J.to_csv(out / "journeys.csv", index=False)
    A_.to_csv(out / "analogies.csv", index=False)
    if len(J):
        t = J.groupby(["model", "group"])[["relatedness", "image_audio_overlap", "chance_overlap"]].mean()
        t.to_csv(out / "journeys_summary.csv")
        print("\n", t.round(2).to_string())
    if len(A_):
        t = A_.groupby(["model", "modality"])[["rank", "rank_without_offset", "direction_cos"]].median()
        t.to_csv(out / "analogies_summary.csv")
        print("\n", t.round(2).to_string())


if __name__ == "__main__":
    main()