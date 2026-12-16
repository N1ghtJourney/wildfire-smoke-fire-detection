"""tools/make_small_dfire.py - make a SMALL copy of the D-Fire images for Colab (AE training, 128x128).

The originals are ~3 GB. The autoencoder only uses 128x128 images (Resize((128,128)) in
representation/dataset.py), so we pre-resize them once and mirror the SAME relative paths
listed in split_v1.csv. split_v1.csv itself is NOT modified.

NOT valid for the 224x224 models (ResNet fine-tune / ImageNet / BYOL probes).
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

SPLIT = "data/split/split_v1.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Desktop" / "dfire_128"
SIZE, QUALITY = 128, 95


def main():
    df = pd.read_csv(SPLIT)
    n, done, total_bytes = len(df), 0, 0
    for fp in df["filepath"]:
        dst = OUT / fp
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(fp).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
            img.save(dst, "JPEG", quality=QUALITY)
        total_bytes += dst.stat().st_size
        done += 1
        if done % 2000 == 0 or done == n:
            print(f"{done}/{n}  {total_bytes / 1e6:.0f} MB", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()