"""representation/resnet_finetune.py - ResNet18 fine-tuning on split_v1 (M3).
2 classes only: smoke (1) and fire (2) -> remapped to 0 / 1.

Usage (from the project root):
  python -m representation.resnet_finetune --epochs 8
Heavy on CPU: use a GPU (Colab) or fewer epochs (--epochs 4 --freeze_epochs 1).
"""
import argparse, os
import numpy as np, torch, torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score, recall_score

from representation.dataset import make_loader, class_weights
from representation.preds_io import KEEP, TAG, split_df, save_preds
from utils.logging import set_seed, log_run

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUT = "representation/results"


def metrics(y, p):
    r = recall_score(y, p, average=None, labels=list(range(len(KEEP))), zero_division=0)
    return {"acc": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "recall_smoke": float(r[0]), "recall_fire": float(r[1])}


def main(a):
    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    tr_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)])
    ev_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)])
    kw = dict(batch_size=a.bs, num_workers=a.workers, keep_labels=KEEP)
    tl = make_loader("train", transform=tr_tf, shuffle=True, **kw)
    vl = make_loader("val", transform=ev_tf, shuffle=False, **kw)
    tel = make_loader("test", transform=ev_tf, shuffle=False, **kw)

    m = models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(512, len(KEEP))
    m.to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(KEEP).to(dev))

    ck_dir = a.ckpt_dir; os.makedirs(ck_dir, exist_ok=True)
    last, best_pt = f"{ck_dir}/resnet_last.pt", f"{ck_dir}/resnet_best.pt"
    start, best, hist = 0, -1.0, []
    if a.resume and os.path.exists(last):
        s = torch.load(last, map_location=dev)
        m.load_state_dict(s["model"]); start = s["epoch"] + 1
        best, hist = s["best"], s["hist"]
        print("resumed from epoch", start, flush=True)

    def run(loader, opt=None):
        m.train(opt is not None); ys, ps, pr = [], [], []
        with torch.set_grad_enabled(opt is not None):
            for i, (x, y) in enumerate(loader):
                x, y = x.to(dev), y.to(dev)
                o = m(x); l = loss_fn(o, y)
                if opt: opt.zero_grad(); l.backward(); opt.step()
                ys += y.tolist(); ps += o.argmax(1).tolist()
                pr.append(torch.softmax(o, 1).detach().cpu().numpy())
                if opt and (i + 1) % 20 == 0:
                    print(f"  batch {i + 1}/{len(loader)} loss={l.item():.4f}", flush=True)
        return np.array(ys), np.array(ps), np.concatenate(pr)

    for ep in range(start, a.epochs):
        frozen = ep < a.freeze_epochs
        for n, p in m.named_parameters():
            p.requires_grad = (not frozen) or n.startswith("fc")
        lr = a.lr_head if frozen else a.lr_full
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
        run(tl, opt)
        y, p, _ = run(vl)
        f1 = f1_score(y, p, average="macro")
        hist.append({"epoch": ep + 1, "val_f1_macro": float(f1), "lr": lr})
        print(f"epoch {ep+1}/{a.epochs} lr={lr} val F1 macro {f1:.4f}", flush=True)
        if f1 > best:
            best = f1; torch.save(m.state_dict(), best_pt)
        torch.save({"model": m.state_dict(), "epoch": ep, "best": best, "hist": hist}, last)

    # final evaluation: best epoch (chosen on val), test evaluated once
    m.load_state_dict(torch.load(best_pt, map_location=dev))
    vdf, tdf = split_df("val"), split_df("test")
    yv, pv, prv = run(vl)
    yt, pt, prt = run(tel)
    save_preds(vdf, prv, f"resnet_finetune{TAG}_val", OUT)
    save_preds(tdf, prt, f"resnet_finetune{TAG}", OUT)
    lf = tdf["leak_free"].values.astype(bool)
    res = {"val": metrics(yv, pv), "test": metrics(yt, pt),
           "test_leak_free": metrics(yt[lf], pt[lf]),
           "best_val_f1_macro": float(best), "history": hist}
    log_run(OUT, f"resnet_finetune{TAG}", vars(a), res)
    print("TEST F1 macro", res["test"]["f1_macro"],
          "| leak_free", res["test_leak_free"]["f1_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze_epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_full", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt_dir", default=f"{OUT}/ckpt{TAG}")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
