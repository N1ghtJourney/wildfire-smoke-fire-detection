"""Build split v1: group by ResNet18 cosine >= thr, stratified group split,
then measure residual leakage and flag leak_free images."""
import sys
sys.path.insert(0, "data")
import json
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.model_selection import StratifiedGroupKFold
import split as S
from leakage_embed import groups

THR_GROUP, THR_LEAK = 0.97, 0.95

cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
seed = cfg["seed"]
raw = Path(cfg["paths"]["raw"]) / "dfire"
df = S.scan(raw, *S.class_ids(raw))
E = np.load("data/processed/emb_resnet18.npy")
assert len(E) == len(df)

df["group_id"] = groups(E, THR_GROUP)
print("groups:", df.group_id.nunique(), "largest:", df.group_id.value_counts().max())

df["split"] = "train"
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
for k, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
    if k == 0: df.loc[idx, "split"] = "test"
    elif k == 1: df.loc[idx, "split"] = "val"

S.verify(df, strict_groups=True)

# residual leakage: nearest train neighbour of each val/test image
tr = np.where(df.split == "train")[0]
df["nn_train_cos"] = np.nan
for sp in ["val", "test"]:
    idx = np.where(df.split == sp)[0]
    df.loc[idx, "nn_train_cos"] = np.concatenate(
        [(E[idx[s:s+512]] @ E[tr].T).max(axis=1) for s in range(0, len(idx), 512)])
    print(sp, {t: f"{100*(df.loc[idx,'nn_train_cos'] >= t).mean():.1f}%"
               for t in [0.99, 0.97, 0.95]})
df["leak_free"] = (df.split == "train") | (df.nn_train_cos < THR_LEAK)

print(df.split.value_counts(normalize=True).round(3))
print(pd.crosstab(df.split, df.label))
print("leak-free test:", int(((df.split == "test") & df.leak_free).sum()))
print(pd.crosstab(df[df.split == "test"].leak_free, df[df.split == "test"].label))

out = Path(cfg["paths"]["split_dir"])
cols = ["image_id", "filepath", "has_fire", "has_smoke", "label", "group_id",
        "split", "official_split", "nn_train_cos", "leak_free"]
df[cols].to_csv(out / "split_v1.csv", index=False)
(out / "split_info_v1.json").write_text(json.dumps({
    "version": "v1", "seed": seed, "group_cos_threshold": THR_GROUP,
    "leak_cos_threshold": THR_LEAK, "embedding": "resnet18 avgpool, 224x224",
    "counts": df.split.value_counts().to_dict()}, indent=2))