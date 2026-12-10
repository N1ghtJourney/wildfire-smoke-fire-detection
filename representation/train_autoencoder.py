"""representation/train_autoencoder.py - train the 128x128 conv autoencoder (M3).

Trains on the TRAIN split only, monitors reconstruction loss on VAL,
saves the best weights, the latent features and a JSON run log.
Use --keep_labels 1 2 to keep only smoke(1) and fire(2) -> remapped to 0, 1 (k = 2).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from representation.autoencoder import ConvAutoencoder
from representation.dataset import make_loader
from utils.io import load_config
from utils.logging import set_seed, log_run

OUT_DIR = Path("representation/results")


def ssim_loss(a, b, win=7, C1=0.01 ** 2, C2=0.03 ** 2):
    """1 - mean SSIM (uniform window). Rewards structure (edges, texture), not just colour."""
    pad = win // 2
    mu_a, mu_b = F.avg_pool2d(a, win, 1, pad), F.avg_pool2d(b, win, 1, pad)
    var_a = F.avg_pool2d(a * a, win, 1, pad) - mu_a ** 2
    var_b = F.avg_pool2d(b * b, win, 1, pad) - mu_b ** 2
    cov = F.avg_pool2d(a * b, win, 1, pad) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2))
    return 1 - s.mean()


def make_criterion(kind):
    if kind == "mse":
        return nn.MSELoss()
    if kind == "l1":
        return nn.L1Loss()
    return lambda r, x: 0.5 * F.mse_loss(r, x) + 0.5 * ssim_loss(r, x)   # mse_ssim


def run_epoch(model, loader, device, criterion, optimizer=None,
              max_batches=None, log_every=20, noise=0.0):
    train = optimizer is not None
    model.train(train)
    total, total_mse, n = 0.0, 0.0, 0
    with torch.set_grad_enabled(train):
        for i, (x, _) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x = x.to(device)
            x_in = (x + noise * torch.randn_like(x)).clamp(0, 1) if (train and noise > 0) else x
            recon, _ = model(x_in)                      # denoising: target stays clean x
            loss = criterion(recon, x)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            total_mse += F.mse_loss(recon.detach(), x).item() * len(x)
            n += len(x)
            if train and (i + 1) % log_every == 0:
                print(f"  batch {i + 1}/{len(loader)}  loss={loss.item():.5f}",
                      flush=True)
    return total / n, total_mse / n


@torch.no_grad()
def extract_latents(model, part, device, batch_size, max_batches=None,
                    keep_labels=None):
    """Return (latent vectors, labels) for one split, in split order."""
    model.eval()
    loader = make_loader(part, batch_size, shuffle=False, keep_labels=keep_labels)
    zs, ys = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        _, z = model(x.to(device))
        zs.append(z.cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent_dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--balanced", action="store_true", help="class-balanced sampler (train only)")
    p.add_argument("--aug", action="store_true", help="flip + color jitter (train only)")
    p.add_argument("--denoise", type=float, default=0.0, help="gaussian noise std on input (train only)")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--loss", choices=["mse", "l1", "mse_ssim"], default="mse")
    p.add_argument("--sched", choices=["none", "cosine"], default="none", help="LR schedule")
    p.add_argument("--patience", type=int, default=0, help="early stopping on val loss (0 = off)")
    p.add_argument("--keep_labels", type=int, nargs="+", default=None,
                   help="labels to keep (0=none,1=smoke,2=fire,3=both), e.g. --keep_labels 1 2")
    p.add_argument("--tag", default="", help="suffix for output files, e.g. _v2 (keeps the old results)")
    p.add_argument("--max_batches", type=int, default=None,
                   help="quick test: use only N batches per epoch")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else load_config()["seed"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} seed={seed} keep_labels={args.keep_labels}", flush=True)

    train_loader = make_loader("train", args.batch_size, augment=args.aug,
                               balanced=args.balanced, keep_labels=args.keep_labels)
    val_loader = make_loader("val", args.batch_size, keep_labels=args.keep_labels)

    model = ConvAutoencoder(args.latent_dim).to(device)
    criterion = make_criterion(args.loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.sched == "cosine" else None)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val, history, bad = float("inf"), [], 0
    for epoch in range(1, args.epochs + 1):
        tr, tr_mse = run_epoch(model, train_loader, device, criterion, optimizer,
                               args.max_batches, noise=args.denoise)
        va, va_mse = run_epoch(model, val_loader, device, criterion,
                               max_batches=args.max_batches)
        if scheduler:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va,
                        "train_mse": tr_mse, "val_mse": va_mse})
        print(f"epoch {epoch:02d}  train={tr:.5f}  val={va:.5f}  (val mse={va_mse:.5f})", flush=True)
        if va < best_val:
            best_val, bad = va, 0
            torch.save(model.state_dict(), OUT_DIR / f"autoencoder_best{args.tag}.pt")
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break

    # latents from the best checkpoint, for every split
    model.load_state_dict(torch.load(OUT_DIR / f"autoencoder_best{args.tag}.pt"))
    for part in ("train", "val", "test"):
        z, y = extract_latents(model, part, device, args.batch_size,
                               args.max_batches, keep_labels=args.keep_labels)
        np.savez_compressed(OUT_DIR / f"ae_latent_{part}{args.tag}.npz", z=z, y=y)
        print(f"saved latents {part}: {z.shape}  classes={np.unique(y).tolist()}", flush=True)

    log_run(OUT_DIR, f"autoencoder_run{args.tag}",
            params={**vars(args), "seed": seed, "device": device},
            metrics={"best_val_loss": best_val, "history": history})
    print("done. best val loss:", best_val)


if __name__ == "__main__":
    main()
