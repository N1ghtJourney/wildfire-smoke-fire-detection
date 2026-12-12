"""representation/preds_io.py - shared constants + prediction writer for the 2-class
(smoke / fire) experiments. Labels are remapped: smoke=0, fire=1."""
import pandas as pd

from representation.dataset import _filter_labels
from utils.io import load_split

KEEP = [0, 1, 2]                  # original labels: 0=none, 1=smoke, 2=fire
NAMES = ["none", "smoke", "fire"] # new labels 0, 1, 2
TAG = "_3c"                       # suffix of every 3-class output file
def split_df(part):
    """split_v1 rows of one part, only smoke/fire, labels remapped to 0/1."""
    return _filter_labels(load_split(part), KEEP)


def save_preds(df, probs, name, out):
    """Write {out}/{name}_preds.csv with columns image_id,label,pred,leak_free,p0,p1.
    df must come from split_df(part) and be in the same order as probs."""
    assert len(df) == len(probs), (len(df), len(probs))
    d = pd.DataFrame({
        "image_id": df["image_id"].values,
        "label": df["label"].values.astype(int),
        "pred": probs.argmax(1),
        "leak_free": df["leak_free"].values.astype(bool),
    })
    for k in range(probs.shape[1]):
        d[f"p{k}"] = probs[:, k]
    d.to_csv(f"{out}/{name}_preds.csv", index=False)
