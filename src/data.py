"""
Dataset, augmentations and metrics, shared by Kaggle and local code.

Uses torchvision transforms only (no albumentations): fewer version problems.
Images are expected to be ALREADY preprocessed by preprocess.py (512 px PNG).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

GRADE_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}


def train_transforms(size: int):
    # Retinas have no "up" direction -> full rotation + both flips are safe.
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(180),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transforms(size: int):
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class RetinaDataset(Dataset):
    """Rows of labels.csv -> (tensor, label). `root` is the processed/ folder."""

    def __init__(self, df: pd.DataFrame, root, transform):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.root / r["image"]).convert("RGB")
        return self.transform(img), int(r["label"])


# metrics live in metrics.py (no torch needed, so they also run on the laptop)
from metrics import qwk, summary_metrics  # noqa: E402,F401
