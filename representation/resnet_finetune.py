
"""representation/resnet_finetune.py - ResNet18 fine-tuning on split_v1 (M3)."""
import argparse, os
import numpy as np, torch, torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score, recall_score

from representation.dataset import make_loader, class_weights
from utils.io import load_split, save_predictions
from utils.logging import set_seed, log_run

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUT = "representation/results"


def metrics(y, p):
    r = recall_score(y, p, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"acc": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "recall_none": float(r[0]), "recall_smoke": float(r[1]),
            "recall_fire": float(r[2]), "recall_both": float(r[3])}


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
    kw = dict(batch_size=a.bs, num_workers=2)
    tl = make_loader("train", transform=tr_tf, shuffle=True, **kw)
    vl = make_loader("val", transform=ev_tf, shuffle=False, **kw)
    tel = make_loader("test", transform=ev_tf, shuffle=False, **kw)

    m = models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(512, 4)
    m.to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights().to(dev))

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
            for x, y in loader:
                x, y = x.to(dev), y.to(dev)
                o = m(x); l = loss_fn(o, y)
                if opt: opt.zero_grad(); l.backward(); opt.step()
                ys += y.tolist(); ps += o.argmax(1).tolist()
                pr.append(torch.softmax(o, 1).detach().cpu().numpy())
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

    # evaluation finale: meilleur epoch (choisi sur val), test une seule fois
    m.load_state_dict(torch.load(best_pt, map_location=dev))
    vdf, tdf = load_split("val"), load_split("test")
    yv, pv, prv = run(vl)
    yt, pt, prt = run(tel)
    save_predictions(vdf, prv, "resnet_finetune_val", OUT, a.seed)
    save_predictions(tdf, prt, "resnet_finetune", OUT, a.seed)
    lf = tdf["leak_free"].values.astype(bool)
    res = {"val": metrics(yv, pv), "test": metrics(yt, pt),
           "test_leak_free": metrics(yt[lf], pt[lf]),
           "best_val_f1_macro": float(best), "history": hist}
    log_run(OUT, "resnet_finetune", vars(a), res)
    print("TEST F1 macro", res["test"]["f1_macro"],
          "| leak_free", res["test_leak_free"]["f1_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze_epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_full", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt_dir", default="/content/drive/MyDrive/m3_results/ckpt")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
