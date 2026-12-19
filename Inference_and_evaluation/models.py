#!/usr/bin/env python3
"""
models.py - architectures and checkpoint loaders for every AudioImageModel
variant we train.

Usage
-----
    from models import load_model_lora_r16, load_model   # one loader per model
    model = load_model_lora_r16("/path/to/best_model.pt", device)

    # or, selecting by name (this is what the evaluation notebook does):
    model = load_model("lora_r16", device=device)         # uses the default path

Every loader
  * builds the exact architecture the checkpoint was trained with
    (ImageNet weights are NOT downloaded: the checkpoint holds all weights),
  * reads n_classes / embedding_dim from the weight shapes (no config needed),
  * loads the weights with strict=True, switches to eval() and returns the model.

Adding a new model later
------------------------
  1. write (or reuse) an image-encoder class below,
  2. add one ModelSpec to MODEL_SPECS,
  3. (optional) add a one-line `load_model_<name>` wrapper.
Nothing else in the embedding script / evaluation notebook needs to change.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet50
from torchvision.transforms import Normalize


# ---------------------------------------------------------------------------
# Paths / constants (edit here, or override at runtime: `models.RUNS_DIR = ...`)
# ---------------------------------------------------------------------------

RUNS_DIR = Path("/home/ai_aml_06/runs")

# Image statistics copied from the training notebooks.
DATASET_MEAN = (66.7304 / 255.0, 62.6220 / 255.0, 58.6990 / 255.0)
DATASET_STD = (78.1509 / 255.0, 75.0897 / 255.0, 73.6151 / 255.0)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class LoraLayer(nn.Module):
    """Conv2d wrapper with a low-rank update: W + alpha * (B @ A).view(W.shape)."""

    def __init__(self, original_layer, r, alpha=0.3):
        super().__init__()

        self.original_layer = original_layer
        self.k = original_layer.kernel_size[0]
        self.r = r * self.k
        self.alpha = alpha

        self.in_channels = original_layer.in_channels
        self.out_channels = original_layer.out_channels
        self.kernel_size = original_layer.kernel_size

        self.W = self.original_layer.weight
        self.W.requires_grad = False
        if self.original_layer.bias is not None:
            self.original_layer.bias.requires_grad = False

        in_features = self.in_channels * self.k * self.k
        self.A = nn.Parameter(torch.randn(self.r, in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.out_channels, self.r))

    def forward(self, x):
        delta_w = (self.B @ self.A).view(
            self.out_channels, self.in_channels, self.k, self.k
        )
        w_combined = self.W + self.alpha * delta_w
        return F.conv2d(
            x,
            w_combined,
            bias=self.original_layer.bias,
            stride=self.original_layer.stride,
            padding=self.original_layer.padding,
            dilation=self.original_layer.dilation,
            groups=self.original_layer.groups,
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False
                ),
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
    """Small residual CNN. in_channels=1 for MFCC audio, 3 when used for images."""

    def __init__(self, embedding_dim=1024, dropout=0.3, in_channels=1):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, 64, kernel_size=7,
                stride=2, padding=3, bias=False
            ),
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


class ClassifierHead(nn.Module):
    def __init__(self, n_classes, embedding_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(embedding_dim, n_classes))

    def forward(self, x):
        return self.mlp(x)


class ImageDecoder(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.fc = nn.Linear(embedding_dim, 512 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.fc(x).view(-1, 512, 4, 4)
        return self.decoder(x)


# ---------------------------------------------------------------------------
# Image encoders (one class per architecture family)
# ---------------------------------------------------------------------------

_BACKBONES = {"resnet18": resnet18, "resnet50": resnet50}


class ImageEncoderLoRAFull(nn.Module):
    """ResNet with a LoRA adapter on EVERY conv (stem conv1, every conv of every
    residual/bottleneck block and every downsample conv); fc -> embedding_dim.

    * backbone="resnet18": 20 convs. Used by all `LoRA-ResNet18-r{4,8,16}` runs.
    * backbone="resnet50": 53 convs (conv1/2/3 of each bottleneck + the
      layer1..4 downsample convs). Used by the `LoRA-ResNet50` runs.
    This is exactly the set of convs the training notebooks wrap by hand.
    """

    def __init__(self, embedding_dim=1024, r=8, backbone="resnet18"):
        super().__init__()

        net = _BACKBONES[backbone](weights=None)  # the checkpoint supplies every weight

        conv_names = [n for n, m in net.named_modules() if isinstance(m, nn.Conv2d)]
        for name in conv_names:
            parent_name, _, attr = name.rpartition(".")
            parent = net.get_submodule(parent_name) if parent_name else net
            setattr(parent, attr, LoraLayer(getattr(parent, attr), r))

        net.fc = nn.Linear(net.fc.in_features, embedding_dim)
        self.backbone = net

    def forward(self, x):
        return F.normalize(self.backbone(x), p=2, dim=-1)


class ImageEncoderFrozenStem(nn.Module):
    """Plain ResNet18 (no LoRA): conv1/bn1/layer1 frozen, layer2/3/4 + fc fully
    fine-tuned. Used by `Freeze-r8-ResNet18_Base` (the "r8" in that name is
    meaningless: the run has no LoRA adapters)."""

    def __init__(self, embedding_dim=1024):
        super().__init__()

        net = resnet18(weights=None)
        for module in (net.conv1, net.bn1, net.layer1):
            for p in module.parameters():
                p.requires_grad = False

        net.fc = nn.Linear(net.fc.in_features, embedding_dim)
        self.backbone = net

    def forward(self, x):
        return F.normalize(self.backbone(x), p=2, dim=-1)


class ImageEncoderLoRAFrozen(nn.Module):
    """ResNet18 where conv1/bn1/layer1 are frozen, layer2 gets LoRA adapters
    and layer3/layer4/fc are fully trained. Used by `LoRA-ResNet18-10Frozen_Base_r8`."""

    def __init__(self, embedding_dim=1024, r=8):
        super().__init__()

        net = resnet18(weights=None)

        for p in net.conv1.parameters():
            p.requires_grad = False
        for p in net.bn1.parameters():
            p.requires_grad = False
        for p in net.layer1.parameters():
            p.requires_grad = False
        for p in net.layer2.parameters():
            p.requires_grad = False

        net.layer2[0].conv1 = LoraLayer(net.layer2[0].conv1, r)
        net.layer2[0].conv2 = LoraLayer(net.layer2[0].conv2, r)
        net.layer2[0].downsample[0] = LoraLayer(net.layer2[0].downsample[0], r)
        net.layer2[1].conv1 = LoraLayer(net.layer2[1].conv1, r)
        net.layer2[1].conv2 = LoraLayer(net.layer2[1].conv2, r)

        net.fc = nn.Linear(net.fc.in_features, embedding_dim)

        for p in net.layer3.parameters():
            p.requires_grad = True
        for p in net.layer4.parameters():
            p.requires_grad = True
        for p in net.fc.parameters():
            p.requires_grad = True

        self.backbone = net

    def forward(self, x):
        return F.normalize(self.backbone(x), p=2, dim=-1)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class AudioImageModel(nn.Module):
    """image_encoder_fn(embedding_dim) -> nn.Module builds the image branch."""

    def __init__(self, n_classes, embedding_dim, image_encoder_fn):
        super().__init__()

        self.image_encoder = image_encoder_fn(embedding_dim)
        self.audio_encoder = AudioEncoder(embedding_dim, in_channels=1)

        self.image_head = ClassifierHead(n_classes, embedding_dim)
        self.audio_head = ClassifierHead(n_classes, embedding_dim)

        self.image_decoder = ImageDecoder(embedding_dim)

    def forward(self, image, audio):
        image_embedding = self.image_encoder(image)
        audio_embedding = self.audio_encoder(audio)
        class_image = self.image_head(image_embedding)
        class_audio = self.audio_head(audio_embedding)
        return image_embedding, audio_embedding, class_image, class_audio


# ---------------------------------------------------------------------------
# Registry: one ModelSpec per trained model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    run_dir_name: str                      # folder under RUNS_DIR
    image_encoder_fn: Callable             # embedding_dim -> nn.Module
    normalize_images: bool = True          # mean/std normalisation used in training


MODEL_SPECS = {
    "lora_r8": ModelSpec(
        name="lora_r8",
        description="ResNet18, LoRA (r=8) on all convs, InfoNCE x2",
        run_dir_name="LoRA-ResNet18-r8_Base_x2InfoNCE",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=8),
    ),
    "lora_r16": ModelSpec(
        name="lora_r16",
        description="ResNet18, LoRA (r=16) on all convs, InfoNCE x2",
        run_dir_name="LoRA-ResNet18-r16_Base_x2InfoNCE",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=16),
    ),
    "lora_10frozen_r8": ModelSpec(
        name="lora_10frozen_r8",
        description="ResNet18, conv1/layer1 frozen, LoRA r=8 in layer2, layer3/4 trained",
        run_dir_name="LoRA-ResNet18-10Frozen_Base_r8",
        image_encoder_fn=lambda d: ImageEncoderLoRAFrozen(d, r=8),
    ),
    "lora_10frozen_r8_x2infonce": ModelSpec(
        name="lora_10frozen_r8_x2infonce",
        description="ResNet18, conv1/layer1 frozen, LoRA r=8 in layer2, layer3/4 trained, InfoNCE x2",
        run_dir_name="LoRA-ResNet18-r8-10Frozen_Base_x2InfoNCE",
        image_encoder_fn=lambda d: ImageEncoderLoRAFrozen(d, r=8),
    ),
    "same_encoders": ModelSpec(
        name="same_encoders",
        description="Image branch uses the same small residual CNN as the audio branch",
        run_dir_name="SameEncoders",
        image_encoder_fn=lambda d: AudioEncoder(d, in_channels=3),
        # retrieve_images_from_audio.py says this run used /255 only (no mean/std).
        # Set to True if that turns out to be wrong for your checkpoint.
        normalize_images=False,
    ),

    # -- ResNet18 + LoRA on all convs, InfoNCE x2 --------------------------
    # (embedding_dim is read from the checkpoint: 258 for the plain runs,
    #  512 for the *_512dim ones.)
    "lora_r4": ModelSpec(
        name="lora_r4",
        description="ResNet18, LoRA (r=4) on all convs, InfoNCE x2",
        run_dir_name="LoRA-ResNet18-r4_Base_x2InfoNCE",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=4),
    ),
    "lora_r4_512dim": ModelSpec(
        name="lora_r4_512dim",
        description="ResNet18, LoRA (r=4) on all convs, InfoNCE x2, 512-d embeddings",
        run_dir_name="LoRA-ResNet18-r4_Base_x2InfoNCE_512dim",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=4),
    ),
    "lora_r8_512dim": ModelSpec(
        name="lora_r8_512dim",
        description="ResNet18, LoRA (r=8) on all convs, InfoNCE x2, 512-d embeddings",
        run_dir_name="LoRA-ResNet18-r8_Base_x2InfoNCE_512dim",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=8),
    ),
    "lora_r16_512dim": ModelSpec(
        name="lora_r16_512dim",
        description="ResNet18, LoRA (r=16) on all convs, InfoNCE x2, 512-d embeddings",
        run_dir_name="LoRA-ResNet18-r16_Base_x2InfoNCE_512dim",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=16),
    ),

    # -- ResNet18 + LoRA on all convs, plain InfoNCE (x1) --------------------
    # wandb name: LoRA-r8-ResNet18_Base
    "lora_r8_1xinfonce": ModelSpec(
        name="lora_r8_1xinfonce",
        description="ResNet18, LoRA (r=8) on all convs, InfoNCE x1",
        run_dir_name="LoRA-ResNet18_Base_r8",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=8),
    ),

    # -- ResNet18, conv1/layer1 frozen + LoRA in layer2 -------------------------
    "lora_10frozen_r8_x2infonce_512dim": ModelSpec(
        name="lora_10frozen_r8_x2infonce_512dim",
        description="ResNet18, conv1/layer1 frozen, LoRA r=8 in layer2, layer3/4 trained, "
                    "InfoNCE x2, 512-d embeddings",
        run_dir_name="LoRA-ResNet18-r8-10Frozen_Base_x2InfoNCE_512dim",
        image_encoder_fn=lambda d: ImageEncoderLoRAFrozen(d, r=8),
    ),

    # -- ResNet18, conv1/layer1 frozen, no LoRA ---------------------------------
    # wandb name: Freeze-r8-ResNet18_Base
    "freeze_resnet18": ModelSpec(
        name="freeze_resnet18",
        description="ResNet18 (no LoRA), conv1/layer1 frozen, layer2/3/4 trained, InfoNCE x1",
        run_dir_name="Freeze-ResNet18_Base_r8",
        image_encoder_fn=lambda d: ImageEncoderFrozenStem(d),
    ),

    # -- ResNet50 + LoRA on all convs -------------------------------------------
    # wandb name: LoRA-r8-ResNet50_Base
    "lora_resnet50_r8": ModelSpec(
        name="lora_resnet50_r8",
        description="ResNet50, LoRA (r=8) on all convs, InfoNCE x1",
        run_dir_name="LoRA-ResNet50_Base_r8",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=8, backbone="resnet50"),
    ),
    "lora_resnet50_r8_x2infonce": ModelSpec(
        name="lora_resnet50_r8_x2infonce",
        description="ResNet50, LoRA (r=8) on all convs, InfoNCE x2",
        run_dir_name="LoRA-ResNet50-r8_Base_x2InfoNCE",
        image_encoder_fn=lambda d: ImageEncoderLoRAFull(d, r=8, backbone="resnet50"),
    ),

    # -- Base image encoder (same small CNN as the audio branch) ----------------
    # Unlike `same_encoders` above, these notebooks DO apply mean/std normalisation.
    "base_base": ModelSpec(
        name="base_base",
        description="Image branch = same small residual CNN as the audio branch, InfoNCE x1",
        run_dir_name="Base_Base",
        image_encoder_fn=lambda d: AudioEncoder(d, in_channels=3),
    ),
    "base_base_x2infonce_512dim": ModelSpec(
        name="base_base_x2infonce_512dim",
        description="Image branch = same small residual CNN as the audio branch, "
                    "InfoNCE x2, 512-d embeddings",
        run_dir_name="Base_Base_x2InfoNCE_512dim",
        image_encoder_fn=lambda d: AudioEncoder(d, in_channels=3),
    ),
}


def available_models():
    return sorted(MODEL_SPECS)


def get_spec(name):
    if name not in MODEL_SPECS:
        raise KeyError(f"Unknown model {name!r}. Available: {available_models()}")
    return MODEL_SPECS[name]


def default_run_dir(name):
    return Path(RUNS_DIR) / get_spec(name).run_dir_name


def default_checkpoint_path(name):
    return default_run_dir(name) / "checkpoints" / "best_model.pt"


def default_embeddings_path(name):
    """Where Embed_15k_final.py writes the image embeddings of this model."""
    return default_run_dir(name) / "test_image_embeddings.json"


def preprocess_image(image_uint8, name):
    """uint8 (3,H,W) tensor -> float tensor, preprocessed as in this model's training."""
    x = image_uint8.float() / 255.0
    if get_spec(name).normalize_images:
        x = Normalize(DATASET_MEAN, DATASET_STD)(x)
    return x


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and any(
        k.startswith("image_encoder.") for k in checkpoint
    ):
        return checkpoint  # a bare state_dict (e.g. torch.save(model.state_dict()))
    keys = list(checkpoint.keys()) if isinstance(checkpoint, dict) else type(checkpoint)
    raise KeyError(
        "Could not find the model weights. Expected a checkpoint with "
        f"'model_state_dict' or a bare state_dict. Found: {keys}"
    )


def _load(name, checkpoint_path, device):
    spec = get_spec(name)
    checkpoint_path = Path(checkpoint_path or default_checkpoint_path(name))
    device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)

    # The classifier head weight is (n_classes, embedding_dim).
    n_classes, embedding_dim = state_dict["image_head.mlp.0.weight"].shape

    model = AudioImageModel(
        n_classes=int(n_classes),
        embedding_dim=int(embedding_dim),
        image_encoder_fn=spec.image_encoder_fn,
    ).to(device)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as err:
        raise RuntimeError(
            f"The checkpoint {checkpoint_path} does not match the architecture "
            f"of model {name!r} ({spec.description}). Did you select the wrong "
            f"model name?\n\n{err}"
        ) from None
    model.eval()

    info = checkpoint if isinstance(checkpoint, dict) else {}
    print(
        f"[{name}] loaded {checkpoint_path}\n"
        f"        epoch={info.get('epoch')} | val_loss={info.get('val_loss')} | "
        f"embedding_dim={embedding_dim} | n_classes={n_classes}"
    )
    return model


def load_model_lora_r8(checkpoint_path=None, device=None):
    return _load("lora_r8", checkpoint_path, device)


def load_model_lora_r16(checkpoint_path=None, device=None):
    return _load("lora_r16", checkpoint_path, device)


def load_model_lora_10frozen_r8(checkpoint_path=None, device=None):
    return _load("lora_10frozen_r8", checkpoint_path, device)


def load_model_lora_10frozen_r8_x2infonce(checkpoint_path=None, device=None):
    return _load("lora_10frozen_r8_x2infonce", checkpoint_path, device)


def load_model_same_encoders(checkpoint_path=None, device=None):
    return _load("same_encoders", checkpoint_path, device)


def load_model_lora_r4(checkpoint_path=None, device=None):
    return _load("lora_r4", checkpoint_path, device)


def load_model_lora_r4_512dim(checkpoint_path=None, device=None):
    return _load("lora_r4_512dim", checkpoint_path, device)


def load_model_lora_r8_512dim(checkpoint_path=None, device=None):
    return _load("lora_r8_512dim", checkpoint_path, device)


def load_model_lora_r16_512dim(checkpoint_path=None, device=None):
    return _load("lora_r16_512dim", checkpoint_path, device)


def load_model_lora_r8_1xinfonce(checkpoint_path=None, device=None):
    return _load("lora_r8_1xinfonce", checkpoint_path, device)


def load_model_lora_10frozen_r8_x2infonce_512dim(checkpoint_path=None, device=None):
    return _load("lora_10frozen_r8_x2infonce_512dim", checkpoint_path, device)


def load_model_freeze_resnet18(checkpoint_path=None, device=None):
    return _load("freeze_resnet18", checkpoint_path, device)


def load_model_lora_resnet50_r8(checkpoint_path=None, device=None):
    return _load("lora_resnet50_r8", checkpoint_path, device)


def load_model_lora_resnet50_r8_x2infonce(checkpoint_path=None, device=None):
    return _load("lora_resnet50_r8_x2infonce", checkpoint_path, device)


def load_model_base_base(checkpoint_path=None, device=None):
    return _load("base_base", checkpoint_path, device)


def load_model_base_base_x2infonce_512dim(checkpoint_path=None, device=None):
    return _load("base_base_x2infonce_512dim", checkpoint_path, device)


def load_model(name, checkpoint_path=None, device=None):
    """Load any registered model by name (see available_models())."""
    return _load(name, checkpoint_path, device)
