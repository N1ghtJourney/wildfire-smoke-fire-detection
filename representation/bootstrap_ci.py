"""representation/bootstrap_ci.py - paired bootstrap on the saved TEST predictions.
No retraining: tells which F1 gaps between models are real and which are noise.

Usage (project root):
  python -m representation.bootstrap_ci
  python -m representation.bootstrap_ci --leak_free
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DIRS = [Path("representation/results"), Path("baseline/results")]
MODELS = ["random_init_probe", "ae_probe", "resnet18_probe", "byol_probe", "resnet_finetune",
          "logreg", "rf", "hgb", "stacking"]
PAIRS = [("ae_probe", "random_init_probe"), ("resnet18_probe", "ae_probe"),
         ("byol_probe", "resnet18_probe"), ("resnet_finetune", "byol_probe"),
         ("stacking", "hgb"), ("ae_probe", "stacking"), ("resnet_finetune", "stacking")]


def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0).mean()


def boot_f1(y, preds, idx):
    """preds: dict name -> array. Same resamples (idx) for every model => paired."""
    out = {n: np.zeros(len(idx)) for n in preds}
    for b, ix in enumerate(idx):
        yb = y[ix]
        for n, p in preds.items():
            cm = np.bincount(yb * 4 + p[ix], minlength=16).reshape(4, 4)
            out[n][b] = macro_f1_from_cm(cm)
    return out


def load(name):
    for d in DIRS:
        f = d / f"{name}_preds.csv"
        if f.exists():
            return pd.read_csv(f)
    return None


def main(a):
    data = {n: load(n) for n in MODELS}
    data = {n: d for n, d in data.items() if d is not None}
    ref = next(iter(data.values()))
    y_all = ref["label"].to_numpy().astype(int)
    keep = np.ones(len(ref), bool)
    if a.leak_free:
        keep = ref["leak_free"].to_numpy().astype(bool)
    preds = {}
    for n, d in data.items():
        if len(d) != len(ref) or not np.array_equal(d["label"].to_numpy().astype(int), y_all):
            print(f"[skip] {n}: rows/labels not aligned with the other files")
            continue
        preds[n] = d["pred"].to_numpy().astype(int)
    y = y_all[keep]
    preds = {n: p[keep] for n, p in preds.items()}
    rs = np.random.RandomState(a.seed)
    idx = rs.randint(0, len(y), size=(a.B, len(y)))
    bs = boot_f1(y, preds, idx)
    print(f"n={len(y)} test images, B={a.B}, {'leak-free only' if a.leak_free else 'full test'}\n")
    rows = []
    for n, p in preds.items():
        cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
        lo, hi = np.percentile(bs[n], [2.5, 97.5])
        rows.append([n, round(macro_f1_from_cm(cm), 3), f"[{lo:.3f}, {hi:.3f}]"])
    print(pd.DataFrame(rows, columns=["model", "macro-F1", "95% CI"]).to_string(index=False))
    print("\npaired differences (A - B):")
    rows = []
    for A, B in PAIRS:
        if A in bs and B in bs:
            d = bs[A] - bs[B]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append([f"{A} - {B}", round(float(d.mean()), 3), f"[{lo:.3f}, {hi:.3f}]",
                         "REAL" if lo > 0 or hi < 0 else "noise (CI contains 0)"])
    print(pd.DataFrame(rows, columns=["pair", "diff", "95% CI", "verdict"]).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--leak_free", action="store_true")
    main(p.parse_args())
