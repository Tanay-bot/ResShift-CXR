"""
ResShift-CXR: shared utilities.

Everything the three entry-point scripts (train.py, evaluate.py, gradcam.py)
have in common lives here: reproducible seeding, the resolution-degradation
transform that is the heart of the experiment, the PneumoniaMNIST dataset
wrappers, the ResNet-18 builder, and small metric/plot helpers.

The experiment:
    * A pneumonia classifier is trained on 128x128 chest X-rays.
    * It is then tested on the same images degraded to lower resolutions
      (64, 32, 28 px) and scaled back to 128 -- a stand-in for phone photos,
      compressed uploads, and older equipment.
    * A second model trained with *resolution augmentation* (each training
      image randomly degraded) is compared against it.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SEED = 42

# Native resolution the model is trained at and always sees as input.
IMG_SIZE = 128

# Test-time resolutions the classifier is evaluated at. Each image is
# downsampled to r x r and then scaled back up to IMG_SIZE before the model
# sees it, so the input tensor shape never changes -- only the information
# content does.
RESOLUTIONS = [128, 64, 32, 28]

# Resolutions randomly drawn during resolution-augmented training.
AUG_RESOLUTIONS = [128, 96, 64, 48, 32, 28]

# ImageNet statistics -- the backbone is pretrained on ImageNet, so inputs are
# normalized with the same mean/std it expects.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Paths (all relative to the repo root, resolved from this file's location).
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
WEIGHTS_DIR = os.path.join(ROOT_DIR, "weights")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

BASELINE_WEIGHTS = os.path.join(WEIGHTS_DIR, "baseline.pt")
AUGMENTED_WEIGHTS = os.path.join(WEIGHTS_DIR, "augmented.pt")

MODEL_NAMES = {
    "baseline": "Baseline",
    "augmented": "Resolution-augmented",
}


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    """Fix every RNG we touch so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)  # keep cudnn autotune off below
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    for d in (DATA_DIR, WEIGHTS_DIR, RESULTS_DIR):
        os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------- #
# The resolution-degradation transform
# --------------------------------------------------------------------------- #
def degrade_resolution(img: Image.Image, resolution: int, size: int = IMG_SIZE) -> Image.Image:
    """Downsample a PIL image to ``resolution`` px then scale it back to ``size``.

    This throws away high-frequency detail the way a low-resolution capture
    would, while keeping the pixel grid the model expects. ``resolution == size``
    is a no-op (full quality).
    """
    if resolution >= size:
        if img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        return img
    small = img.resize((resolution, resolution), Image.BILINEAR)
    return small.resize((size, size), Image.BILINEAR)


class ResolutionDegrade:
    """Transform wrapper: fixed resolution, or a random one per call.

    * ``resolution=int``  -> always degrade to that resolution (used at test time
      and for the baseline train pipeline when resolution == IMG_SIZE).
    * ``random_from=list`` -> pick a resolution uniformly at random each call
      (resolution augmentation during training).
    """

    def __init__(self, resolution: int | None = None, random_from: list[int] | None = None):
        assert (resolution is None) != (random_from is None), (
            "Specify exactly one of resolution / random_from"
        )
        self.resolution = resolution
        self.random_from = random_from

    def __call__(self, img: Image.Image) -> Image.Image:
        r = self.resolution if self.resolution is not None else random.choice(self.random_from)
        return degrade_resolution(img, r)

    def __repr__(self) -> str:
        if self.resolution is not None:
            return f"ResolutionDegrade(resolution={self.resolution})"
        return f"ResolutionDegrade(random_from={self.random_from})"


def to_tensor_normalize(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> normalized float tensor (3, H, W)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0  # H,W,3
    if arr.ndim == 2:  # safety: grayscale
        arr = np.stack([arr] * 3, axis=-1)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class SplitStats:
    n: int
    n_normal: int
    n_pneumonia: int

    @property
    def pos_fraction(self) -> float:
        return self.n_pneumonia / self.n


class PneumoniaDataset(Dataset):
    """Wraps PneumoniaMNIST (size 128) with a configurable resolution pipeline.

    Images are stored as uint8 grayscale (N, 128, 128). Each item is converted
    to 3-channel RGB (gray replicated), optionally resolution-degraded, then
    optionally horizontally flipped (train-time augmentation, identical for both
    models), and finally normalized to an ImageNet-statistics tensor.

    Labels: 0 = normal, 1 = pneumonia.
    """

    def __init__(
        self,
        split: str,
        resolution: int | None = None,
        random_resolution: list[int] | None = None,
        train_augment: bool = False,
        data_dir: str = DATA_DIR,
    ):
        from medmnist import PneumoniaMNIST  # imported lazily so -h works offline

        os.makedirs(data_dir, exist_ok=True)
        self._ds = PneumoniaMNIST(split=split, download=True, size=IMG_SIZE, root=data_dir)
        self.images = self._ds.imgs  # (N, 128, 128) uint8
        self.labels = self._ds.labels.astype(np.float32).reshape(-1)  # (N,)
        self.degrade = ResolutionDegrade(resolution=resolution, random_from=random_resolution)
        self.train_augment = train_augment

    def __len__(self) -> int:
        return len(self.labels)

    def raw_pil(self, idx: int) -> Image.Image:
        """The undegraded 128x128 RGB image (used by Grad-CAM for display)."""
        return Image.fromarray(self.images[idx]).convert("RGB")

    def __getitem__(self, idx: int):
        img = self.raw_pil(idx)
        img = self.degrade(img)
        if self.train_augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        x = to_tensor_normalize(img)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y

    def stats(self) -> SplitStats:
        n_pneumonia = int(self.labels.sum())
        return SplitStats(n=len(self.labels), n_normal=len(self.labels) - n_pneumonia,
                          n_pneumonia=n_pneumonia)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet-18 (ImageNet-pretrained) with a single-logit binary head."""
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)  # one logit -> sigmoid = P(pneumonia)
    return model


def load_model(weights_path: str, device: torch.device) -> nn.Module:
    model = build_model(pretrained=False)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_scores(model: nn.Module, loader, device: torch.device):
    """Return (probabilities, labels) over a data loader."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device)
        logit = model(x).squeeze(1)
        probs.append(torch.sigmoid(logit).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    """AUC (main metric) plus accuracy and balanced accuracy."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        roc_auc_score,
    )

    preds = (probs >= threshold).astype(int)
    labels_int = labels.astype(int)
    return {
        "auc": float(roc_auc_score(labels_int, probs)),
        "accuracy": float(accuracy_score(labels_int, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_int, preds)),
    }
