"""Sweep the pHash threshold and visualise test->train nearest neighbours."""
import split as S
from tqdm import tqdm
from PIL import Image
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
sys.path.insert(0, "data")


cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
raw = Path(cfg["paths"]["raw"]) / "dfire"
smoke_id, fire_id = S.class_ids(raw)
df = S.scan(raw, smoke_id, fire_id)

with ThreadPoolExecutor(8) as ex:
    hs = list(tqdm(ex.map(S.phash_u64, df["filepath"]), total=len(df)))
h = np.array(hs, dtype=np.uint64)

print("thr | groups | largest | test imgs w/ dup in train")
for thr in [0, 1, 2, 3, 4, 5]:
    g = S.near_dup_groups(h, thr)
    df["g"] = g
    tr_groups = set(df.loc[df.official_split == "train", "g"])
    leak = ((df.official_split == "test") & df.g.isin(tr_groups)).sum()
    n_test = (df.official_split == "test").sum()
    print(f"{thr:3d} | {len(set(g)):6d} | {np.bincount(g).max():7d} | "
          f"{leak} ({100*leak/n_test:.1f}%)")

# visual check: 8 random test images and their nearest train image
tr = df.index[df.official_split == "train"].to_numpy()
te = df.index[df.official_split == "test"].to_numpy()
pick = np.random.default_rng(42).choice(te, 8, replace=False)
fig, ax = plt.subplots(2, 8, figsize=(24, 6))
for c, i in enumerate(pick):
    d = S.POPCOUNT[(h[tr] ^ h[i]).view(np.uint8).reshape(-1, 8)].sum(axis=1)
    j = tr[d.argmin()]
    ax[0, c].imshow(Image.open(df.filepath[i]))
    ax[0, c].set_title(f"test (dist={d.min()})")
    ax[1, c].imshow(Image.open(df.filepath[j]))
    ax[1, c].set_title("nearest train")
    ax[0, c].axis("off")
    ax[1, c].axis("off")
plt.tight_layout()
plt.savefig("data/processed/leak_pairs.png", dpi=80)
print("saved data/processed/leak_pairs.png")
