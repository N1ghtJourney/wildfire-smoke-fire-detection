"""representation/vit_probe.py - frozen DINOv2 ViT-S/14 + LogisticRegression (M3).

Same split, classes and protocol as linear_probe.py: scaler fitted on train,
C chosen on val, test evaluated once. The ViT itself is not trained.

Run from the project root (GPU):  python -m representation.vit_probe
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

from representation.dataset import make_loader
from representation.preds_io import KEEP, NAMES, TAG, split_df, save_preds
from utils.logging import set_seed, log_run

OUT = "representation/results"
NAME = "dinov2_vits14_probe" + TAG
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def metrics(y, p):
    r = recall_score(y, p, average=None, labels=list(range(len(NAMES))), zero_division=0)
    return {"acc": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            **{f"recall_{n}": float(v) for n, v in zip(NAMES, r)}}


@torch.no_grad()
def extract(net, part, dev):
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    loader = make_loader(part, 64, shuffle=False, transform=tf, num_workers=2, keep_labels=KEEP)
    xs, ys = [], []
    for i, (x, y) in enumerate(loader):
        xs.append(net(x.to(dev)).cpu().numpy())
        ys.append(y.numpy())
        if (i + 1) % 20 == 0:
            print(f"  {part}: batch {i + 1}/{len(loader)}", flush=True)
    return np.concatenate(xs), np.concatenate(ys)


def main():
    set_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [extract(net, p, dev) for p in ("train", "val", "test")]

    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

    best = (-1, None, None)
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
        f1 = f1_score(yva, clf.predict(Xva), average="macro")
        print(f"C={C} val F1 {f1:.4f}", flush=True)
        if f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best

    prv, prt = clf.predict_proba(Xva), clf.predict_proba(Xte)
    vdf, tdf = split_df("val"), split_df("test")
    save_preds(vdf, prv, NAME + "_val", OUT)
    save_preds(tdf, prt, NAME, OUT)
    lf = tdf["leak_free"].values.astype(bool)
    pv, pt = prv.argmax(1), prt.argmax(1)
    res = {"val": metrics(yva, pv), "test": metrics(yte, pt),
           "test_leak_free": metrics(yte[lf], pt[lf])}
    log_run(OUT, NAME, {"C": C, "class_weight": "balanced", "encoder": "dinov2_vits14 frozen",
                        "seed": 42, "classes": ",".join(NAMES)}, res)
    print("VAL  F1", res["val"]["f1_macro"])
    print("TEST F1", res["test"]["f1_macro"], "| leak_free", res["test_leak_free"]["f1_macro"])
    print("confusion matrix (rows = true", NAMES, ")")
    print(confusion_matrix(yte, pt))


if __name__ == "__main__":
    main()
