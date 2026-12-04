
import argparse, os
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from representation.autoencoder import ConvAutoencoder
from representation.dataset import DFireDataset
from utils.io import CLASS_NAMES

def main(a):
    m = ConvAutoencoder(256)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    m.eval()
    ds = DFireDataset("val", size=128)
    idx = np.random.RandomState(42).choice(len(ds), a.n, replace=False)
    fig, ax = plt.subplots(2, a.n, figsize=(2 * a.n, 4.6))
    mses = []
    with torch.no_grad():
        for j, i in enumerate(idx):
            x, y = ds[int(i)]
            r, _ = m(x.unsqueeze(0))
            r = r[0].clamp(0, 1)
            mses.append(float(((r - x) ** 2).mean()))
            ax[0, j].imshow(x.permute(1, 2, 0).numpy())
            ax[0, j].set_title(CLASS_NAMES[y], fontsize=9)
            ax[1, j].imshow(r.permute(1, 2, 0).numpy())
            ax[0, j].axis("off"); ax[1, j].axis("off")
    os.makedirs(a.out, exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"{a.out}/reconstructions.png", dpi=150)
    print("mean MSE on these images:", float(np.mean(mses)))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default="representation/results/figures")
    main(p.parse_args())
