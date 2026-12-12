"""representation/cbir.py - content-based image retrieval (family 3, M3).

Index   : train images (L2-normalised embeddings)
Queries : test images; cosine similarity, full ranking over the train index
Relevant: same class as the query (3 classes: none / smoke / fire)
Metrics : P@k (k=1,5,10) and mAP, overall + macro over classes + per class,
          on all test queries and on the leak-free subset of test queries.
Nothing is tuned here: no choice is made on test.

Usage (project root):
  python -m representation.cbir --models ae imagenet random
  python -m representation.cbir --models byol --byol_ckpt representation/results/ckpt_byol_3c/byol_last.pt
Features are cached in representation/results/cbir_cache/ (do NOT commit it).
Results are appended/merged into representation/results/cbir_3c.csv.
"""
import argparse, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from representation.dataset import DFireDataset
from representation.preds_io import KEEP, TAG, split_df
from utils.logging import set_seed

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUT = "representation/results"
CACHE = f"{OUT}/cbir_cache"
CLASS_NAMES = ["none", "smoke", "fire"][:len(KEEP)]   # assumes KEEP = [0, 1, 2]
KS = (1, 5, 10)


# ---------------------------------------------------------------- features
@torch.no_grad()
def extract(bb, part, dev, bs, workers):
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    dl = DataLoader(DFireDataset(part, transform=tf, keep_labels=KEEP), batch_size=bs,
                    shuffle=False, num_workers=workers)
    bb.eval()
    X, Y = [], []
    for i, (x, y) in enumerate(dl):
        X.append(bb(x.to(dev)).cpu().numpy())
        Y.append(y.numpy())
        if (i + 1) % 20 == 0:
            print(f"  {part}: batch {i + 1}/{len(dl)}", flush=True)
    return np.concatenate(X), np.concatenate(Y)


def build_backbone(name, a, dev):
    if name == "imagenet":
        bb = models.resnet18(weights="IMAGENET1K_V1")
    elif name == "random":
        set_seed(a.seed)
        bb = models.resnet18(weights=None)
    elif name == "byol":
        bb = models.resnet18(weights=None)
    else:
        raise ValueError(name)
    bb.fc = nn.Identity()
    if name == "byol":
        s = torch.load(a.byol_ckpt, map_location="cpu")
        bb.load_state_dict(s["bb"])          # saved by byol_finetune.py (fc = Identity)
    return bb.to(dev)


def get_features(name, a, dev):
    os.makedirs(CACHE, exist_ok=True)
    cf = f"{CACHE}/{name}{TAG}.npz"
    if os.path.exists(cf) and not a.refresh:
        d = np.load(cf)
        print(f"[{name}] features loaded from cache", flush=True)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    if name == "ae":
        tr = np.load(f"{OUT}/ae_latent_train{TAG}.npz")
        te = np.load(f"{OUT}/ae_latent_test{TAG}.npz")
        Xtr, ytr, Xte, yte = tr["z"], tr["y"], te["z"], te["y"]
    else:
        bb = build_backbone(name, a, dev)
        Xtr, ytr = extract(bb, "train", dev, a.bs, a.workers)
        Xte, yte = extract(bb, "test", dev, a.bs, a.workers)
    np.savez_compressed(cf, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


# --------------------------------------------------------------- retrieval
def l2(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def per_query(Xi, yi, Xq, yq, chunk=256):
    """Return P@k for each k and AP, one value per query (full ranking of the index)."""
    Xi, Xq = l2(Xi), l2(Xq)
    pk = {k: np.zeros(len(Xq), dtype=np.float32) for k in KS}
    ap = np.zeros(len(Xq), dtype=np.float32)
    ranks = np.arange(1, len(Xi) + 1, dtype=np.float32)
    for s in range(0, len(Xq), chunk):
        sl = slice(s, s + chunk)
        order = np.argsort(-(Xq[sl] @ Xi.T), axis=1)
        rel = (yi[order] == yq[sl][:, None])
        for k in KS:
            pk[k][sl] = rel[:, :k].mean(1)
        prec = np.cumsum(rel, axis=1, dtype=np.float32) / ranks
        ap[sl] = (prec * rel).sum(1) / np.maximum(rel.sum(1), 1)
    return pk, ap


def summarise(pk, ap, yq, mask):
    row = {"n_queries": int(mask.sum())}
    y = yq[mask]
    for k in KS:
        v = pk[k][mask]
        row[f"P@{k}"] = float(v.mean())
        row[f"macroP@{k}"] = float(np.mean([v[y == c].mean() for c in range(len(KEEP))]))
    a = ap[mask]
    row["mAP"] = float(a.mean())
    row["macro_mAP"] = float(np.mean([a[y == c].mean() for c in range(len(KEEP))]))
    for c, cn in enumerate(CLASS_NAMES):
        row[f"P@10_{cn}"] = float(pk[10][mask][y == c].mean())
        row[f"AP_{cn}"] = float(a[y == c].mean())
    return row


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    tdf = split_df("test")
    lf = tdf["leak_free"].values.astype(bool)
    rows = []
    for name in a.models:
        Xtr, ytr, Xte, yte = get_features(name, a, dev)
        assert len(yte) == len(tdf) and (yte == tdf["label"].values).all(), "test order mismatch"
        print(f"[{name}] index {Xtr.shape} queries {Xte.shape}", flush=True)
        pk, ap = per_query(Xtr, ytr, Xte, yte)
        for subset, mask in (("all", np.ones(len(yte), bool)), ("leak_free", lf)):
            r = {"model": name, "subset": subset}
            r.update(summarise(pk, ap, yte, mask))
            rows.append(r)
            print(f"  {subset:9s} P@1 {r['P@1']:.3f} P@10 {r['P@10']:.3f} "
                  f"macroP@10 {r['macroP@10']:.3f} mAP {r['mAP']:.3f}", flush=True)

    new = pd.DataFrame(rows)
    path = f"{OUT}/cbir{TAG}.csv"
    if os.path.exists(path) and not a.overwrite:           # keep rows of other models
        old = pd.read_csv(path)
        old = old[~old["model"].isin(new["model"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["ae", "imagenet", "random"],
                   choices=["ae", "imagenet", "random", "byol"])
    p.add_argument("--byol_ckpt", default=f"{OUT}/ckpt_byol{TAG}/byol_last.pt")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--refresh", action="store_true", help="recompute cached features")
    p.add_argument("--overwrite", action="store_true", help="do not merge with existing csv")
    main(p.parse_args())
