"""data/preprocess.py - same pipeline as TP2/TP3/Lab4.

Usage:  python data/preprocess.py
Output: data/processed/{train,val,test}_X128.npy (N,128,128,3 uint8)
        data/processed/{train,val,test}_y.npy
Nothing here is fitted on val/test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

IMG_SIZE = (128, 128)                 # classical descriptors, autoencoder
EMBED_SIZE = (224, 224)               # ResNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_image(path, size=IMG_SIZE):
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize(size)
        return np.array(img)


def load_split(cfg_path="configs/config.yaml"):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    df = pd.read_csv(cfg.get("split_file", "data/split/split_v1.csv"))
    return cfg, {s: df[df.split == s].reset_index(drop=True)
                 for s in ["train", "val", "test"]}


def load_images(df, size=IMG_SIZE):
    X = np.array([load_image(p, size) for p in tqdm(df["filepath"])])
    return X, df["label"].to_numpy()


def images_to_tensor(X):
    """(N,H,W,3) uint8 -> (N,3,H,W) float32 in [0,1]  (as in Lab4 / VAE)."""
    import torch
    t = torch.from_numpy(X).float() / 255.0
    return t.permute(0, 3, 1, 2).contiguous()


def resnet_transform():
    """PIL image -> normalized 224x224 tensor (ResNet), applied on the fly."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(EMBED_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)])


def fit_scaler(X_train_feat):
    """Scaler fitted on TRAIN only; use .transform on val/test (TP3, Partie 6)."""
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(X_train_feat)


def main():
    cfg, splits = load_split()
    out = Path(cfg["paths"]["processed"])
    out.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        X, y = load_images(df)
        np.save(out / f"{name}_X128.npy", X)
        np.save(out / f"{name}_y.npy", y)
        print(name, X.shape, X.dtype, "labels:", np.bincount(y, minlength=4))


if __name__ == "__main__":
    main()