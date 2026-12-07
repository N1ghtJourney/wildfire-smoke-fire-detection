"""representation/dataset.py - D-Fire Dataset built on split_v1.csv (M3)."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from utils.io import load_split


class DFireDataset(Dataset):
    """Image-level dataset. part: 'train' | 'val' | 'test'.
    The split comes ONLY from the 'split' column of split_v1.csv."""

    def __init__(self, part, size=128, transform=None, leak_free_only=False):
        df = load_split(part)
        if leak_free_only:
            df = df[df["leak_free"]].reset_index(drop=True)
        self.df = df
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
                augment=False, balanced=False):
    """augment / balanced only ever apply to the TRAIN part (val/test untouched)."""
    if augment and part == "train" and transform is None:
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
        ])
    ds = DFireDataset(part, size, transform, leak_free_only)
    sampler = None
    if balanced and part == "train":
        labels = ds.df["label"].values.astype(int)
        w = 1.0 / np.bincount(labels)[labels]          # inverse class frequency
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        len(w), replacement=True)
        shuffle = False                                  # exclusive with sampler
    else:
        shuffle = (part == "train") if shuffle is None else shuffle
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=num_workers)


def class_weights():
    """Inverse-frequency weights computed on TRAIN only (imbalance ~8:1)."""
    counts = load_split("train")["label"].value_counts().sort_index()
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w.values, dtype=torch.float32)