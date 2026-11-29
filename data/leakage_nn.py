"""Direct leakage: share of val/test images whose nearest train image has cos >= thr."""
import sys
sys.path.insert(0, "data")
from pathlib import Path
import numpy as np, yaml
import split as S

cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
raw = Path(cfg["paths"]["raw"]) / "dfire"
df = S.scan(raw, *S.class_ids(raw))
E = np.load("data/processed/emb_resnet18.npy")
assert len(E) == len(df)

tr = np.where(df.official_split == "train")[0]
for sp in ["val", "test"]:
    idx = np.where(df.official_split == sp)[0]
    best = np.concatenate([(E[idx[s:s+512]] @ E[tr].T).max(axis=1)
                           for s in range(0, len(idx), 512)])
    df.loc[idx, "nn_train_cos"] = best
    print(sp, {t: f"{100*(best >= t).mean():.1f}%" for t in [0.99, 0.97, 0.95, 0.92]})

df[["image_id", "nn_train_cos"]].to_csv("data/processed/nn_train_cos.csv", index=False)