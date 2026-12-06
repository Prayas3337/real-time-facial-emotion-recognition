"""FER-2013 CSV loading, validation, splitting, and PyTorch datasets."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from config import CLASS_NAMES, IMAGE_SIZE, SEED

LABEL_COLUMN = "emotion"
PIXELS_COLUMN = "pixels"

def load_fer_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a FER CSV with emotion and space-delimited pixels."""
    frame = pd.read_csv(path)
    missing = {LABEL_COLUMN, PIXELS_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(f"FER CSV is missing required columns: {sorted(missing)}")
    # Keep the official FER partition column when present. Splitting the entire
    # competition CSV at random could otherwise leak its held-out test rows.
    columns = [LABEL_COLUMN, PIXELS_COLUMN] + (["Usage"] if "Usage" in frame.columns else [])
    frame = frame[columns].copy()
    frame[LABEL_COLUMN] = pd.to_numeric(frame[LABEL_COLUMN], errors="raise").astype(int)
    if frame.empty or not frame[LABEL_COLUMN].between(0, len(CLASS_NAMES)-1).all():
        raise ValueError("FER CSV must contain labels 0 through 6 and at least one row")
    for row_num, pixels in enumerate(frame[PIXELS_COLUMN], start=2):
        values = np.fromstring(str(pixels), sep=" ", dtype=np.float32)
        if values.size != IMAGE_SIZE * IMAGE_SIZE or not np.isfinite(values).all():
            raise ValueError(f"Invalid pixel vector at CSV row {row_num}; expected 2304 finite values")
        if values.min() < 0 or values.max() > 255:
            raise ValueError(f"Pixel values at CSV row {row_num} must be in [0, 255]")
    return frame

def dataset_splits(frame: pd.DataFrame, val_fraction: float = .15,
                   test_fraction: float = .15, seed: int = SEED):
    """Use official FER Usage partitions when present; otherwise stratify locally.

    PublicTest is used only for validation and PrivateTest only for final testing.
    If a CSV has only Training and no separate official validation set, validation
    is sampled from Training while PrivateTest remains untouched.
    """
    if "Usage" not in frame.columns:
        return split_indices(frame[LABEL_COLUMN].to_numpy(), val_fraction, test_fraction, seed)
    usage = frame["Usage"].astype(str).str.strip().str.lower()
    train = np.flatnonzero(usage.eq("training"))
    public = np.flatnonzero(usage.eq("publictest"))
    private = np.flatnonzero(usage.eq("privatetest"))
    if len(train) == 0:
        raise ValueError("FER Usage column has no Training rows")
    if len(private) == 0:
        raise ValueError("FER Usage column has no PrivateTest rows; refuse to invent a test split")
    if len(public):
        return train, public, private
    train_part, val_part = train_test_split(train, test_size=val_fraction, random_state=seed,
                                             stratify=frame.iloc[train][LABEL_COLUMN])
    return train_part, val_part, private

def split_indices(labels: Sequence[int], val_fraction: float = .15,
                  test_fraction: float = .15, seed: int = SEED):
    """Return stratified disjoint train/validation/test indices."""
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    indices = np.arange(len(labels))
    train_val, test = train_test_split(indices, test_size=test_fraction, random_state=seed,
                                      stratify=np.asarray(labels))
    relative_val = val_fraction / (1 - test_fraction)
    train, val = train_test_split(train_val, test_size=relative_val, random_state=seed,
                                 stratify=np.asarray(labels)[train_val])
    return train, val, test

def class_weights(labels: Sequence[int], train_indices: Sequence[int]) -> torch.Tensor:
    """Inverse-frequency weights computed only from training labels."""
    y = np.asarray(labels)[np.asarray(train_indices)]
    counts = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("Every class must be represented in the training split")
    weights = len(y) / (len(CLASS_NAMES) * counts)
    return torch.tensor(weights, dtype=torch.float32)

def write_distribution(frame: pd.DataFrame, indices: Sequence[int], path: str | Path) -> pd.DataFrame:
    counts = frame.iloc[list(indices)][LABEL_COLUMN].value_counts().reindex(range(7), fill_value=0)
    result = pd.DataFrame({"class_id": range(7), "class_name": CLASS_NAMES, "count": counts.values})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result

class FERDataset(Dataset):
    """On-demand pixel decode and optional torchvision augmentation."""
    def __init__(self, frame: pd.DataFrame, indices: Sequence[int], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.indices = np.asarray(indices, dtype=int)
        self.training = training

    def __len__(self): return len(self.indices)

    def __getitem__(self, item):
        from PIL import Image
        from torchvision import transforms
        row = self.frame.iloc[int(self.indices[item])]
        pixels = np.fromstring(row[PIXELS_COLUMN], sep=" ", dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE)
        image = Image.fromarray(pixels, mode="L")
        ops = []
        if self.training:
            ops += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
        ops += [transforms.ToTensor(), transforms.Normalize((.5,), (.5,))]
        return transforms.Compose(ops)(image), int(row[LABEL_COLUMN])

