"""representation/dataset.py - D-Fire Dataset built on split_v1.csv (M3)."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from utils.io import load_split


def _filter_labels(df, keep_labels):
    """Keep only the given labels and remap them to 0..k-1 (sorted order)."""
    if keep_labels is None:
        return df
    keep = sorted(keep_labels)
    df = df[df["label"].isin(keep)].copy().reset_index(drop=True)
    df["label"] = df["label"].map({old: new for new, old in enumerate(keep)})
    return df


class DFireDataset(Dataset):
    """part: 'train' | 'val' | 'test'. Split comes ONLY from split_v1.csv.
    keep_labels: e.g. [1, 2] (smoke, fire) -> remapped to smoke=0, fire=1."""

    def __init__(self, part, size=128, transform=None, leak_free_only=False,
                 keep_labels=None):
        df = load_split(part)
        if leak_free_only:
            df = df[df["leak_free"]].reset_index(drop=True)
        self.df = _filter_labels(df, keep_labels)
        self.transform = transform or transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), int(row["label"])


def make_loader(part, batch_size=64, shuffle=None, size=128,
                transform=None, leak_free_only=False, num_workers=0,
                augment=False, balanced=False, keep_labels=None):
    """augment / balanced only ever apply to the TRAIN part."""
    if augment and part == "train" and transform is None:
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
        ])
    ds = DFireDataset(part, size, transform, leak_free_only, keep_labels)
    sampler = None
    if balanced and part == "train":
        labels = ds.df["label"].values.astype(int)
        w = 1.0 / np.bincount(labels)[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        len(w), replacement=True)
        shuffle = False
    else:
        shuffle = (part == "train") if shuffle is None else shuffle
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=num_workers)


def class_weights(keep_labels=None):
    """Inverse-frequency weights computed on TRAIN only."""
    df = _filter_labels(load_split("train"), keep_labels)
    counts = df["label"].value_counts().sort_index()
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w.values, dtype=torch.float32)