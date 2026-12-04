"""representation/train_autoencoder.py - train the 128x128 conv autoencoder (M3).

Trains on the TRAIN split only, monitors reconstruction loss on VAL,
saves the best weights, the latent features and a JSON run log.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from representation.autoencoder import ConvAutoencoder
from representation.dataset import make_loader
from utils.io import load_config
from utils.logging import set_seed, log_run

OUT_DIR = Path("representation/results")


def run_epoch(model, loader, device, criterion, optimizer=None,
              max_batches=None, log_every=20):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for i, (x, _) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x = x.to(device)
            recon, _ = model(x)
            loss = criterion(recon, x)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            n += len(x)
            if train and (i + 1) % log_every == 0:
                print(f"  batch {i + 1}/{len(loader)}  loss={loss.item():.5f}",
                      flush=True)
    return total / n


@torch.no_grad()
def extract_latents(model, part, device, batch_size, max_batches=None):
    """Return (latent vectors, labels) for one split, in split order."""
    model.eval()
    loader = make_loader(part, batch_size, shuffle=False)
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
    p.add_argument("--max_batches", type=int, default=None,
                   help="quick test: use only N batches per epoch")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else load_config()["seed"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} seed={seed}", flush=True)

    train_loader = make_loader("train", args.batch_size)
    val_loader = make_loader("val", args.batch_size)

    model = ConvAutoencoder(args.latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, device, criterion, optimizer,
                       args.max_batches)
        va = run_epoch(model, val_loader, device, criterion,
                       max_batches=args.max_batches)
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        print(f"epoch {epoch:02d}  train={tr:.5f}  val={va:.5f}", flush=True)
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), OUT_DIR / "autoencoder_best.pt")

    # latents from the best checkpoint, for every split
    model.load_state_dict(torch.load(OUT_DIR / "autoencoder_best.pt"))
    for part in ("train", "val", "test"):
        z, y = extract_latents(model, part, device, args.batch_size,
                               args.max_batches)
        np.savez_compressed(OUT_DIR / f"ae_latent_{part}.npz", z=z, y=y)
        print(f"saved latents {part}: {z.shape}", flush=True)

    log_run(OUT_DIR, "autoencoder_run",
            params={**vars(args), "seed": seed, "device": device},
            metrics={"best_val_loss": best_val, "history": history})
    print("done. best val loss:", best_val)


if __name__ == "__main__":
    main()