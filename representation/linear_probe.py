"""representation/linear_probe.py - linear probes that produce ae_probe and resnet18_probe (M3).

Same protocol as representation/ssl/byol_finetune.py (probe part):
StandardScaler fitted on TRAIN only, LogisticRegression(class_weight="balanced"),
C chosen on VAL (macro-F1), test evaluated once.

Usage (from the project root):
  python representation/linear_probe.py --encoder ae        # needs ae_latent_*.npz
                                                            # (python representation/train_autoencoder.py first)
  python representation/linear_probe.py --encoder imagenet  # frozen ImageNet ResNet18 -> resnet18_probe
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torchvision import models

from representation.ssl.byol_finetune import extract, metrics
from utils.io import load_split, save_predictions
from utils.logging import set_seed, log_run

OUT = "representation/results"
NAMES = {"ae": "ae_probe", "imagenet": "resnet18_probe"}


def load_ae_latents(part):
    d = np.load(f"{OUT}/ae_latent_{part}.npz")
    X, y = d["z"], d["y"]
    assert len(X) == len(load_split(part)), f"{part}: latents/split size mismatch"
    return X, y


def main(a):
    set_seed(a.seed)
    name = NAMES[a.encoder]
    if a.encoder == "ae":
        (Xtr, ytr), (Xva, yva), (Xte, yte) = [load_ae_latents(p) for p in ("train", "val", "test")]
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bb = models.resnet18(weights="IMAGENET1K_V1")
        bb.fc = nn.Identity()
        bb.to(dev)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = [
            extract(bb, p, dev, a.bs, a.workers) for p in ("train", "val", "test")]
    print("features", Xtr.shape, Xva.shape, Xte.shape, flush=True)

    sc = StandardScaler().fit(Xtr)                      # train only
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

    best = (-1, None, None)
    for C in [0.001, 0.01, 0.1, 1.0]:                   # C chosen on val
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
        f1 = f1_score(yva, clf.predict(Xva), average="macro")
        print(f"C={C} val F1 {f1:.4f}", flush=True)
        if f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best

    prv, prt = clf.predict_proba(Xva), clf.predict_proba(Xte)
    vdf, tdf = load_split("val"), load_split("test")
    save_predictions(vdf, prv, f"{name}_val", OUT, a.seed)
    save_predictions(tdf, prt, name, OUT, a.seed)
    lf = tdf["leak_free"].values.astype(bool)
    pv, pt = prv.argmax(1), prt.argmax(1)
    res = {"val": metrics(yva, pv), "test": metrics(yte, pt),
           "test_leak_free": metrics(yte[lf], pt[lf])}
    log_run(OUT, name, {"C": C, "class_weight": "balanced", "encoder": a.encoder,
                        "seed": a.seed}, res)
    print("TEST F1 macro", res["test"]["f1_macro"],
          "| leak_free", res["test_leak_free"]["f1_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", choices=["ae", "imagenet"], required=True)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
