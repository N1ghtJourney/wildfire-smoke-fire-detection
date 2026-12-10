"""representation/linear_probe.py - linear probes producing ae_probe and resnet18_probe (M3).
2 classes only: smoke (1) and fire (2) -> remapped to 0 / 1.

StandardScaler fitted on TRAIN only, LogisticRegression(class_weight="balanced"),
C chosen on VAL (macro-F1), test evaluated once.

Usage (from the project root):
  python -m representation.linear_probe --encoder ae        # needs ae_latent_*_fire_smoke.npz
  python -m representation.linear_probe --encoder imagenet  # frozen ImageNet ResNet18
Outputs: representation/results/{ae_probe,resnet18_probe}_fire_smoke_preds.csv (+ _val_ and .json)
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

from representation.dataset import make_loader
from representation.preds_io import KEEP, TAG, split_df, save_preds
from utils.logging import set_seed, log_run

OUT = "representation/results"
NAMES = {"ae": "ae_probe", "imagenet": "resnet18_probe"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def metrics(y, p):
    r = recall_score(y, p, average=None, labels=list(range(len(KEEP))), zero_division=0)
    return {"acc": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "recall_smoke": float(r[0]), "recall_fire": float(r[1])}


def load_ae_latents(part):
    d = np.load(f"{OUT}/ae_latent_{part}{TAG}.npz")
    X, y = d["z"], d["y"]
    df = split_df(part)
    assert len(X) == len(df), f"{part}: latents/split size mismatch"
    assert (y == df["label"].values).all(), f"{part}: labels differ"
    return X, y


@torch.no_grad()
def extract(bb, part, dev, bs, workers):
    """Frozen ImageNet ResNet18 features (224x224, ImageNet normalisation), smoke/fire only."""
    bb.eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    loader = make_loader(part, bs, shuffle=False, transform=tf,
                         num_workers=workers, keep_labels=KEEP)
    xs, ys = [], []
    for i, (x, y) in enumerate(loader):
        xs.append(bb(x.to(dev)).cpu().numpy())
        ys.append(y.numpy())
        if (i + 1) % 20 == 0:
            print(f"  {part}: batch {i + 1}/{len(loader)}", flush=True)
    return np.concatenate(xs), np.concatenate(ys)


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
    vdf, tdf = split_df("val"), split_df("test")
    save_preds(vdf, prv, f"{name}{TAG}_val", OUT)
    save_preds(tdf, prt, f"{name}{TAG}", OUT)
    lf = tdf["leak_free"].values.astype(bool)
    pv, pt = prv.argmax(1), prt.argmax(1)
    res = {"val": metrics(yva, pv), "test": metrics(yte, pt),
           "test_leak_free": metrics(yte[lf], pt[lf])}
    log_run(OUT, f"{name}{TAG}", {"C": C, "class_weight": "balanced", "encoder": a.encoder,
                                  "seed": a.seed, "classes": "smoke,fire"}, res)
    print("TEST F1 macro", res["test"]["f1_macro"],
          "| leak_free", res["test_leak_free"]["f1_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", choices=["ae", "imagenet"], required=True)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
