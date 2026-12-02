"""representation/dataset.py - D-Fire Dataset built on split_v1.csv (M3)."""
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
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
                transform=None, leak_free_only=False, num_workers=0):
    ds = DFireDataset(part, size, transform, leak_free_only)
    shuffle = (part == "train") if shuffle is None else shuffle
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers)


def class_weights():
    """Inverse-frequency weights computed on TRAIN only (imbalance ~8:1)."""
    counts = load_split("train")["label"].value_counts().sort_index()
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w.values, dtype=torch.float32)