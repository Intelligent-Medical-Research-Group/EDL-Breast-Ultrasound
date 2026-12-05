"""Dataset loading, preprocessing, and ultrasound-specific augmentations."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch.utils.data import Dataset

LABEL_TO_ID: dict[Any, int] = {
    "Benign": 0,
    "benign": 0,
    "Malignant": 1,
    "malignant": 1,
    "0": 0,
    "1": 1,
    0: 0,
    1: 1,
}
ID_TO_LABEL: dict[int, str] = {0: "Benign", 1: "Malignant"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizeWithBlackPad:
    """Resize image preserving aspect ratio (long edge <= size) and center on black canvas."""

    def __init__(self, size: int = 224) -> None:
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        scale = min(self.size / max(width, height), 1.0)
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        if (new_w, new_h) != (width, height):
            image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        left = (self.size - new_w) // 2
        top = (self.size - new_h) // 2
        canvas.paste(image, (left, top))
        return canvas


class RandomScaleTranslate:
    """Random scaling and small translation with black-border padding."""

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.92, 1.06),
        translate_frac: float = 0.04,
        p: float = 0.7,
    ) -> None:
        self.scale_range = scale_range
        self.translate_frac = translate_frac
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return image
        width, height = image.size
        scale = random.uniform(*self.scale_range)
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        scaled = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        if new_w >= width and new_h >= height:
            max_left = new_w - width
            max_top = new_h - height
            dx_lim = min(max_left // 2, int(width * self.translate_frac))
            dy_lim = min(max_top // 2, int(height * self.translate_frac))
            left = min(max(max_left // 2 + random.randint(-dx_lim, dx_lim), 0), max_left)
            top = min(max(max_top // 2 + random.randint(-dy_lim, dy_lim), 0), max_top)
            return scaled.crop((left, top, left + width, top + height))

        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        base_left = (width - new_w) // 2
        base_top = (height - new_h) // 2
        max_dx = int(width * self.translate_frac)
        max_dy = int(height * self.translate_frac)
        left = min(max(base_left + random.randint(-max_dx, max_dx), 0), width - new_w)
        top = min(max(base_top + random.randint(-max_dy, max_dy), 0), height - new_h)
        canvas.paste(scaled, (left, top))
        return canvas


def build_transform(image_size: int = 224, train: bool = False) -> T.Compose:
    """Build standard ultrasound transform pipeline (no vertical flips or large rotations)."""
    ops: list[Any] = [ResizeWithBlackPad(image_size)]
    if train:
        ops.extend(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=8),
                RandomScaleTranslate(scale_range=(0.92, 1.06), translate_frac=0.04, p=0.7),
                T.ColorJitter(brightness=0.10, contrast=0.10),
            ]
        )
    ops.extend([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return T.Compose(ops)


def load_split_table(table_path: Path, sheet: str | None = None) -> pd.DataFrame:
    """Load split annotations from an Excel sheet (.xlsx) or CSV file."""
    suffix = table_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        if sheet is None:
            raise ValueError("Excel input requires a sheet name (e.g., 'train', 'valid', 'test', or 'total').")
        return pd.read_excel(table_path, sheet_name=sheet)
    if suffix == ".csv":
        return pd.read_csv(table_path)
    raise ValueError(f"Unsupported table format: {table_path}")


class BreastUSDataset(Dataset):
    """Breast ultrasound binary classification dataset (0 = Benign, 1 = Malignant)."""

    def __init__(
        self,
        table_path: Path,
        sheet: str | None = None,
        image_size: int = 224,
        train: bool = False,
        image_root: Path | None = None,
    ) -> None:
        df = load_split_table(table_path, sheet=sheet)
        path_col = "image_path" if "image_path" in df.columns else "path"
        label_col = "pathology" if "pathology" in df.columns else "label"
        if path_col not in df.columns or label_col not in df.columns:
            raise ValueError(
                f"Table {table_path} must include 'image_path' (or 'path') and 'pathology' (or 'label') columns."
            )

        raw_paths = df[path_col].astype(str).tolist()
        if image_root is not None:
            self.paths = [
                str(Path(p) if Path(p).is_absolute() else (image_root / p)) for p in raw_paths
            ]
        else:
            self.paths = raw_paths

        self.labels = [self._parse_label(v) for v in df[label_col].tolist()]
        self.transform = build_transform(image_size=image_size, train=train)

    @staticmethod
    def _parse_label(value: Any) -> int:
        if value in LABEL_TO_ID:
            return LABEL_TO_ID[value]
        text = str(value).strip()
        if text in LABEL_TO_ID:
            return LABEL_TO_ID[text]
        raise ValueError(f"Unsupported label value: {value!r}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            tensor = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label, img_path


def compute_class_weights(labels: list[int], num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency class weights: N / (K * N_c)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Each training split must contain all classes. Found counts: {counts.tolist()}")
    weights = counts.sum() / (float(num_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)
