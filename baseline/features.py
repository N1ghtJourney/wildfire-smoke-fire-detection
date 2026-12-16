"""baseline/features.py - HOG + histogramme couleur HSV (M2).
Usage (depuis la racine du projet) : python baseline/features.py
Sortie : data/processed/{train,val,test}_hog.npy et _color.npy
"""
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

PROC = Path("data/processed")


def hog_features(img):
    """img (128,128,3) uint8 RGB -> vecteur HOG de taille 1764."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys",
               feature_vector=True)


def color_features(img, bins=16):
    """img (128,128,3) uint8 RGB -> histogrammes H, S, V (3 x 16 = 48)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    feats = []
    for canal, maxi in enumerate([180, 256, 256]):
        h = cv2.calcHist([hsv], [canal], None, [bins], [0, maxi]).flatten()
        feats.append(h / h.sum())
    return np.concatenate(feats)


def extract_all(X):
    H = np.array([hog_features(img) for img in tqdm(X, desc="HOG")],
                 dtype=np.float32)
    C = np.array([color_features(img) for img in X], dtype=np.float32)
    return H, C


def main():
    for nom in ["train", "val", "test"]:
        X = np.load(PROC / f"{nom}_X128.npy")
        H, C = extract_all(X)
        np.save(PROC / f"{nom}_hog.npy", H)
        np.save(PROC / f"{nom}_color.npy", C)
        print(nom, "HOG", H.shape, "| couleur", C.shape)


if __name__ == "__main__":
    main()
