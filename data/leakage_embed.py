"""Near-duplicate detection with ResNet18 embeddings (cosine similarity)."""
import sys
sys.path.insert(0, "data")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

import split as S

TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class DS(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            return TF(im.convert("RGB"))

def embed(paths):
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Identity(); net.eval()
    out = []
    with torch.no_grad():
        for x in tqdm(DataLoader(DS(paths), batch_size=64, num_workers=4)):
            out.append(net(x).numpy())
    E = np.concatenate(out)
    return E / np.linalg.norm(E, axis=1, keepdims=True)

def groups(E, thr, B=512):
    n = len(E); r, c = [], []
    for s in range(0, n, B):
        sim = E[s:s + B] @ E.T
        ii, jj = np.nonzero(sim > thr)
        ii += s
        keep = jj > ii
        r.append(ii[keep]); c.append(jj[keep])
    r, c = np.concatenate(r), np.concatenate(c)
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]

def main():
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    raw = Path(cfg["paths"]["raw"]) / "dfire"
    df = S.scan(raw, *S.class_ids(raw))

    cache = Path("data/processed/emb_resnet18.npy")
    if cache.exists():
        E = np.load(cache)
    else:
        E = embed(df["filepath"]); np.save(cache, E)

    n_test = (df.official_split == "test").sum()
    print("cos thr | groups | largest | test w/ dup in train")
    for thr in [0.97, 0.95, 0.92, 0.90, 0.85]:
        g = groups(E, thr); df["g"] = g
        trg = set(df.loc[df.official_split == "train", "g"])
        leak = ((df.official_split == "test") & df.g.isin(trg)).sum()
        print(f"{thr:6.2f} | {len(set(g)):6d} | {np.bincount(g).max():7d} | "
              f"{leak} ({100*leak/n_test:.1f}%)")

    # same 8 test images as before (same seed), with cosine similarity
    tr = df.index[df.official_split == "train"].to_numpy()
    te = df.index[df.official_split == "test"].to_numpy()
    pick = np.random.default_rng(42).choice(te, 8, replace=False)
    fig, ax = plt.subplots(2, 8, figsize=(24, 6))
    for c, i in enumerate(pick):
        sims = E[tr] @ E[i]; j = tr[sims.argmax()]
        ax[0, c].imshow(Image.open(df.filepath[i]))
        ax[0, c].set_title(f"pair {c+1}  cos={sims.max():.3f}")
        ax[1, c].imshow(Image.open(df.filepath[j]))
        ax[0, c].axis("off"); ax[1, c].axis("off")
        print(f"pair {c+1}: cos={sims.max():.3f}")
    plt.tight_layout(); plt.savefig("data/processed/leak_pairs_embed.png", dpi=80)

if __name__ == "__main__":
    main()