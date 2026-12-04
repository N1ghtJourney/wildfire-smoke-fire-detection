
"""representation/ssl/byol_finetune.py - BYOL fine-tuning of ResNet18 + linear probe (M3).
--init imagenet --epochs N : BYOL from ImageNet weights (TP CBIR, option 4)
--init random   --epochs 0 : random-init reference row (probe only)"""
import argparse, copy, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score

from representation.dataset import DFireDataset
from utils.io import load_split, save_predictions
from utils.logging import set_seed, log_run

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUT = "representation/results"


class TwoViews:
    def __init__(self, t): self.t = t
    def __call__(self, img): return self.t(img), self.t(img)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, o))


def byol_loss(p, z):
    return (2 - 2 * F.cosine_similarity(p, z.detach(), dim=-1)).mean()


def metrics(y, p):
    r = recall_score(y, p, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"acc": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "recall_none": float(r[0]), "recall_smoke": float(r[1]),
            "recall_fire": float(r[2]), "recall_both": float(r[3])}


@torch.no_grad()
def extract(bb, part, dev, bs, nw):
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    dl = DataLoader(DFireDataset(part, transform=tf), batch_size=bs,
                    shuffle=False, num_workers=nw)
    bb.eval(); X, Y = [], []
    for x, y in dl:
        X.append(bb(x.to(dev)).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(X), np.concatenate(Y)


def main(a):
    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    bb = models.resnet18(weights="IMAGENET1K_V1" if a.init == "imagenet" else None)
    bb.fc = nn.Identity(); bb.to(dev)
    name = "byol_probe" if a.epochs > 0 else f"{a.init}_init_probe"
    hist = []

    if a.epochs > 0:
        proj, pred = mlp(512, 1024, 128).to(dev), mlp(128, 1024, 128).to(dev)
        t_bb, t_proj = copy.deepcopy(bb), copy.deepcopy(proj)
        for p in list(t_bb.parameters()) + list(t_proj.parameters()):
            p.requires_grad = False
        params = list(bb.parameters()) + list(proj.parameters()) + list(pred.parameters())
        opt = torch.optim.Adam(params, lr=a.lr)
        aug = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.3, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.3, 0.02)], p=0.8),
            transforms.RandomGrayscale(0.1),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        dl = DataLoader(DFireDataset("train", transform=TwoViews(aug)), batch_size=a.bs,
                        shuffle=True, num_workers=a.workers, drop_last=True)
        os.makedirs(a.ckpt_dir, exist_ok=True)
        last = f"{a.ckpt_dir}/byol_last.pt"
        start = 0
        if a.resume and os.path.exists(last):
            s = torch.load(last, map_location=dev)
            for m, k in [(bb, "bb"), (proj, "proj"), (pred, "pred"),
                         (t_bb, "t_bb"), (t_proj, "t_proj")]:
                m.load_state_dict(s[k])
            opt.load_state_dict(s["opt"]); start, hist = s["epoch"] + 1, s["hist"]
            print("resumed from epoch", start, flush=True)
        for ep in range(start, a.epochs):
            for m in (bb, proj, pred, t_bb, t_proj): m.train()
            tot, n = 0.0, 0
            for (v1, v2), _ in dl:
                v1, v2 = v1.to(dev), v2.to(dev)
                p1, p2 = pred(proj(bb(v1))), pred(proj(bb(v2)))
                with torch.no_grad():
                    z1, z2 = t_proj(t_bb(v1)), t_proj(t_bb(v2))
                loss = byol_loss(p1, z2) + byol_loss(p2, z1)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for t, o in zip(list(t_bb.parameters()) + list(t_proj.parameters()),
                                    list(bb.parameters()) + list(proj.parameters())):
                        t.mul_(a.tau).add_(o.detach(), alpha=1 - a.tau)
                tot += loss.item(); n += 1
            hist.append({"epoch": ep + 1, "byol_loss": tot / n})
            print(f"epoch {ep+1}/{a.epochs} byol loss {tot/n:.4f}", flush=True)
            torch.save({"bb": bb.state_dict(), "proj": proj.state_dict(),
                        "pred": pred.state_dict(), "t_bb": t_bb.state_dict(),
                        "t_proj": t_proj.state_dict(), "opt": opt.state_dict(),
                        "epoch": ep, "hist": hist}, last)

    # ---- linear probe on frozen backbone (same protocol as resnet18_probe) ----
    Xtr, ytr = extract(bb, "train", dev, a.bs, a.workers)
    Xva, yva = extract(bb, "val", dev, a.bs, a.workers)
    Xte, yte = extract(bb, "test", dev, a.bs, a.workers)
    print("features", Xtr.shape, Xva.shape, Xte.shape, flush=True)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
        f1 = f1_score(yva, clf.predict(Xva), average="macro")
        print(f"C={C} val F1 {f1:.4f}", flush=True)
        if f1 > best[0]: best = (f1, C, clf)
    f1v, C, clf = best
    prv, prt = clf.predict_proba(Xva), clf.predict_proba(Xte)
    pv, pt = prv.argmax(1), prt.argmax(1)
    vdf, tdf = load_split("val"), load_split("test")
    save_predictions(vdf, prv, f"{name}_val", OUT, a.seed)
    save_predictions(tdf, prt, name, OUT, a.seed)
    lf = tdf["leak_free"].values.astype(bool)
    res = {"val": metrics(yva, pv), "test": metrics(yte, pt),
           "test_leak_free": metrics(yte[lf], pt[lf]), "history": hist}
    params = vars(a); params["C"] = C; params["class_weight"] = "balanced"
    log_run(OUT, name, params, res)
    print("TEST F1 macro", res["test"]["f1_macro"],
          "| leak_free", res["test_leak_free"]["f1_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", choices=["imagenet", "random"], default="imagenet")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.99)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt_dir", default="/content/drive/MyDrive/m3_mine/ckpt_byol")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
