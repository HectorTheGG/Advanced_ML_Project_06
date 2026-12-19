#!/usr/bin/env python3
"""
Embed N test images per class (default 50 x 309 classes = 15,450 images) with
the image encoder of one OR SEVERAL trained models, and build, for every model,
the class-embedding / class-correlation matrix.

For every model NAME it writes (by default into that model's run folder,
see models.default_run_dir):

  test_image_embeddings.json       {"<image_stem>": [[embedding...], "<class>"]}
  class_prototypes.csv             one row per class: L2-normalised mean of that
                                   class's image embeddings (same recipe as the
                                   CLIP class-relationship notebook)
  class_correlation_matrix.csv     cosine similarity between class prototypes
                                   (309 x 309, rows/cols = class names)
  class_correlation_matrix_01.csv  same matrix min-max scaled to [0, 1]

The selected images are identical for every model (same seed), so the models are
compared on exactly the same pictures.

Examples
--------
  # the two LoRA runs with their default checkpoint locations
  python Embed_15k_final.py --models lora_r8 lora_r16

  # a model whose checkpoint is somewhere else
  python Embed_15k_final.py --models lora_r16 \
      --checkpoint lora_r16=/path/to/best_model.pt

Adding a model = adding one entry to models.MODEL_SPECS; then pass its name here.

Backwards compatible: `from Embed_15k_final import load_model, TestImageDataset`
still works (load_model(checkpoint_path, device) loads the 10Frozen model).
"""

import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.io import decode_image, ImageReadMode

import models as M
from models import (  # noqa: F401  (re-exported for the old notebooks)
    DATASET_MEAN,
    DATASET_STD,
    AudioImageModel,
    available_models,
)


DEFAULT_DATASET_DIR = Path("/home/ai_aml_06/datasets")
DEFAULT_MODELS = [
    "lora_r8",
    "lora_r16",
    "lora_10frozen_r8",
    "lora_10frozen_r8_x2infonce",
    "lora_r4",
    "lora_r4_512dim",
    "lora_r8_512dim",
    "lora_r16_512dim",
    "lora_r8_1xinfonce",
    "lora_10frozen_r8_x2infonce_512dim",
    "freeze_resnet18",
    "lora_resnet50_r8",
    "lora_resnet50_r8_x2infonce",
    "base_base",
    "base_base_x2infonce_512dim",
]


# ---------------------------------------------------------------------------
# Dataset and image selection
# ---------------------------------------------------------------------------

class TestImageDataset(Dataset):
    """Yields (preprocessed image, filename stem, class name).

    model_name selects the preprocessing used in that model's training; with
    None the default mean/std normalisation is applied.
    """

    def __init__(self, samples, model_name=None):
        self.samples = samples
        self.model_name = model_name

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, class_name = self.samples[index]
        image = decode_image(str(image_path), mode=ImageReadMode.RGB)
        if self.model_name is None:
            image = (image.float() / 255.0 - torch.tensor(DATASET_MEAN)[:, None, None]) \
                / torch.tensor(DATASET_STD)[:, None, None]
        else:
            image = M.preprocess_image(image, self.model_name)
        return image, image_path.stem, class_name


def load_label_mapping(path):
    with open(path, "rb") as f:
        label2idx = pickle.load(f)

    if not isinstance(label2idx, dict):
        raise TypeError(
            f"Expected {path} to contain a dict {{class_name: class_index}}."
        )
    return label2idx


def select_test_images(test_dir, label2idx, per_class, seed):
    """
    The class label is the final underscore-separated component of the
    filename stem. Only classes present in name2idx.pkl are considered.
    """
    by_class = defaultdict(list)

    image_paths = sorted(
        p for p in test_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".jpeg"
    )

    for image_path in image_paths:
        class_name = image_path.stem.split("_")[-1]
        if class_name in label2idx:
            by_class[class_name].append(image_path)

    missing = [
        class_name
        for class_name in label2idx
        if len(by_class[class_name]) < per_class
    ]
    if missing:
        details = {name: len(by_class[name]) for name in missing}
        raise ValueError(
            f"Cannot select {per_class} images for every mapped class. "
            f"Insufficient test images for {len(missing)} class(es): {details}"
        )

    rng = random.Random(seed)
    selected = []
    for class_name in sorted(label2idx):
        selected_paths = rng.sample(by_class[class_name], per_class)
        selected.extend((path, class_name) for path in selected_paths)

    print(f"Found {len(image_paths)} JPEG files in {test_dir}.")
    print(
        f"Selected {len(selected)} images: "
        f"{per_class} images x {len(label2idx)} classes."
    )
    return selected


# ---------------------------------------------------------------------------
# Model loading (kept for old notebooks)
# ---------------------------------------------------------------------------

def load_model(checkpoint_path, device, model_name="lora_10frozen_r8"):
    """Backwards-compatible wrapper around models.load_model."""
    return M.load_model(model_name, checkpoint_path, device)


# ---------------------------------------------------------------------------
# Embedding + class matrix
# ---------------------------------------------------------------------------

@torch.inference_mode()
def embed_images(model, model_name, samples, device, batch_size, workers):
    """Returns {image_stem: [embedding_list, class_name]} (insertion = sample order)."""
    loader = DataLoader(
        TestImageDataset(samples, model_name),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    embeddings_by_image = {}
    for images, image_names, class_names in loader:
        embeddings = model.image_encoder(
            images.to(device, non_blocking=True)
        ).cpu().tolist()

        for image_name, class_name, embedding in zip(
            image_names, class_names, embeddings
        ):
            if image_name in embeddings_by_image:
                raise ValueError(
                    f"Duplicate image identifier (filename stem): {image_name}"
                )
            embeddings_by_image[image_name] = [embedding, class_name]

    return embeddings_by_image


def build_class_matrix(embeddings_by_image, label2idx):
    """Class prototypes (normalised mean of image embeddings) and their cosine matrix.

    Same recipe as CLIP_Class_Relationship_Matrix: mean of the normalised image
    embeddings of a class -> L2-normalise -> prototype; matrix = P @ P.T.
    Rows/columns are ordered by class index.
    """
    import pandas as pd

    class_names = sorted(label2idx, key=label2idx.get)
    dim = len(next(iter(embeddings_by_image.values()))[0])

    sums = {c: torch.zeros(dim) for c in class_names}
    counts = {c: 0 for c in class_names}
    for embedding, class_name in embeddings_by_image.values():
        sums[class_name] += torch.tensor(embedding)
        counts[class_name] += 1

    empty = [c for c in class_names if counts[c] == 0]
    if empty:
        raise ValueError(f"No embeddings for classes: {empty[:5]} ...")

    prototypes = torch.stack([
        F.normalize(sums[c] / counts[c], p=2, dim=0) for c in class_names
    ])
    matrix = (prototypes @ prototypes.T).numpy()

    prototypes_df = pd.DataFrame(
        prototypes.numpy(),
        index=class_names,
        columns=[f"dim_{i}" for i in range(dim)],
    )
    matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    lo, hi = matrix.min(), matrix.max()
    matrix01_df = (matrix_df - lo) / (hi - lo)
    return prototypes_df, matrix_df, matrix01_df


def save_outputs(name, embeddings_by_image, label2idx, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "test_image_embeddings.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(embeddings_by_image, f, ensure_ascii=False)

    prototypes_df, matrix_df, matrix01_df = build_class_matrix(
        embeddings_by_image, label2idx
    )
    prototypes_df.to_csv(output_dir / "class_prototypes.csv", index_label="class_name")
    matrix_df.to_csv(output_dir / "class_correlation_matrix.csv")
    matrix01_df.to_csv(output_dir / "class_correlation_matrix_01.csv")

    print(f"[{name}] saved {len(embeddings_by_image)} image embeddings, "
          f"{len(prototypes_df)} class prototypes and the class correlation "
          f"matrix to:\n        {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_name_path(items, flag, parser):
    out = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep or not path:
            parser.error(f"{flag} expects NAME=PATH, got {item!r}")
        out[name] = Path(path)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Embed test images with one or several trained models and "
                    "build their class correlation matrices."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help=f"Model names. Available: {available_models()}")
    parser.add_argument("--checkpoint", action="append", metavar="NAME=PATH",
                        help="Override a model's checkpoint (repeatable).")
    parser.add_argument("--output-dir", action="append", metavar="NAME=DIR",
                        help="Override a model's output folder (repeatable).")
    parser.add_argument("--runs-dir", type=Path, default=None,
                        help="Override models.RUNS_DIR (default checkpoint/output location).")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--test-dir", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.per_class <= 0:
        parser.error("--per-class must be greater than zero")
    for name in args.models:
        if name not in M.MODEL_SPECS:
            parser.error(f"Unknown model {name!r}. Available: {available_models()}")
    if args.runs_dir is not None:
        M.RUNS_DIR = args.runs_dir

    ckpt_overrides = _parse_name_path(args.checkpoint, "--checkpoint", parser)
    out_overrides = _parse_name_path(args.output_dir, "--output-dir", parser)

    test_dir = args.test_dir or args.dataset_dir / "test"
    labels_path = args.labels or args.dataset_dir / "name2idx.pkl"
    for required_path in (test_dir, labels_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required path does not exist: {required_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Test image directory:", test_dir)

    label2idx = load_label_mapping(labels_path)
    print("Number of classes in name2idx.pkl:", len(label2idx))

    # Selected once -> every model sees exactly the same images.
    samples = select_test_images(test_dir, label2idx, args.per_class, args.seed)

    for name in args.models:
        print(f"\n=== {name}: {M.get_spec(name).description} ===")
        model = M.load_model(name, ckpt_overrides.get(name), device)

        n_classes = model.image_head.mlp[0].out_features
        if len(label2idx) != n_classes:
            raise ValueError(
                f"[{name}] class-count mismatch: name2idx.pkl has {len(label2idx)} "
                f"classes but the checkpoint classifier was trained with {n_classes}."
            )

        embeddings = embed_images(
            model, name, samples, device, args.batch_size, args.workers
        )
        save_outputs(
            name, embeddings, label2idx,
            out_overrides.get(name, M.default_run_dir(name)),
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
