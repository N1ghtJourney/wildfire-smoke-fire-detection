"""utils/io.py - split loading and the shared prediction-file format."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CLASS_NAMES = ["none", "smoke", "fire", "both"]   # label = smoke + 2*fire


def load_config(path="configs/config.yaml"):
    return yaml.safe_load(Path(path).read_text())


def load_split(part=None, path=None):
    """Return the v1 split DataFrame, or only 'train' / 'val' / 'test'."""
    path = path or load_config().get("split_file", "data/split/split_v1.csv")
    df = pd.read_csv(path)
    return df if part is None else df[df.split == part].reset_index(drop=True)


def save_predictions(df, probs, model_name, out_dir, seed):
    """Shared format for M2/M3 -> M4.
    df: split rows (test or val); probs: (N,4) class probabilities."""
    probs = np.asarray(probs)
    assert probs.shape == (len(df), 4)
    out = pd.DataFrame({"image_id": df["image_id"], "label": df["label"],
                        "pred": probs.argmax(1), "seed": seed})
    for k, n in enumerate(CLASS_NAMES):
        out[f"p_{n}"] = probs[:, k]
    out["leak_free"] = df["leak_free"].values
    out["official_split"] = df["official_split"].values
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{model_name}_preds.csv"
    out.to_csv(path, index=False)
    return path


def load_predictions(path):
    return pd.read_csv(path)
