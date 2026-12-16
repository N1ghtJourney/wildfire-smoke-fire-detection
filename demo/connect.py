"""demo/connect.py - finds the teammates' outputs and reads them.
It scans folders instead of relying on file names; overrides go in demo/connect.yaml."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CLASS_NAMES = ["none", "smoke", "fire only", "fire + smoke"]
PCOLS = ["p_none", "p_smoke", "p_fire", "p_both"]          # written by utils.io.save_predictions

DEFAULTS = {
    "checkpoints_dir": "representation/checkpoints", "checkpoint": "", "arch": "auto", "img_size": 224,
    "class_permutation": None, "finetuned_preds_name": "",
    "preds_dirs": ["baseline/results", "representation/results"],
    "exclude_preds_containing": ["_quick"], "figures_dir": "evaluation/results", "custom_backends": [],
}


def load_cfg(path="demo/connect.yaml"):
    cfg = dict(DEFAULTS)
    p = Path(path)
    if p.exists():
        user = yaml.safe_load(p.read_text()) or {}
        cfg.update({k: v for k, v in user.items() if v is not None})
    return cfg


# ---------------------------------------------------------------- checkpoints
def discover_checkpoints(cfg):
    if cfg.get("checkpoint"):
        p = Path(cfg["checkpoint"])
        return [p] if p.exists() else []
    d = Path(cfg["checkpoints_dir"])
    if not d.exists():
        return []
    return sorted([p for p in d.rglob("*") if p.suffix in (".pth", ".pt") and p.stem.lower().startswith("best")])


# ---------------------------------------------------------------- stored predictions
def _probs(df):
    cols = PCOLS if all(c in df.columns for c in PCOLS) else [c for c in df.columns if c.startswith("p_")][:4]
    if len(cols) != 4:
        return None
    return df[cols].to_numpy(dtype=float)


def read_preds_file(path):
    """Returns a DataFrame indexed by image_id with columns label, p0..p3 (+ leak_free), or None if invalid."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if "image_id" not in df.columns or "label" not in df.columns:
        return None
    P = _probs(df)
    if P is None:
        return None
    out = pd.DataFrame({"image_id": df["image_id"].astype(str), "label": df["label"].astype(int)})
    for i in range(4):
        out[f"p{i}"] = P[:, i]
    if "leak_free" in df.columns:
        out["leak_free"] = df["leak_free"].astype(str).str.lower().isin(["true", "1"])
    return out.drop_duplicates("image_id").set_index("image_id")


def discover_preds(cfg):
    """name -> {"test": df, "val": df|None, "path": Path}. Reads <name>_preds.csv and <name>_val_preds.csv."""
    found = {}
    for d in cfg["preds_dirs"]:
        d = Path(d)
        if not d.exists():
            continue
        files = {f.stem[: -len("_preds")]: f for f in sorted(d.glob("*_preds.csv"))}
        for stem, f in files.items():
            if stem.endswith("_val") or any(x in stem for x in cfg["exclude_preds_containing"]):
                continue
            test = read_preds_file(f)
            if test is None:
                continue
            vf = files.get(stem + "_val")
            name = stem if stem not in found else f"{d.parent.name}/{stem}"
            found[name] = {"test": test, "val": read_preds_file(vf) if vf else None, "path": f}
    return found


def stored_probs(df, image_id):
    if image_id not in df.index:
        return None
    return df.loc[image_id, ["p0", "p1", "p2", "p3"]].to_numpy(dtype=float)


def metrics_of(df):
    from sklearn.metrics import f1_score, recall_score
    y = df["label"].to_numpy()
    pred = df[["p0", "p1", "p2", "p3"]].to_numpy().argmax(1)
    rec = recall_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    out = {"n": len(df), "acc": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
           "recall": [float(r) for r in rec], "f1_leak_free": None}
    if "leak_free" in df.columns and df["leak_free"].sum() >= 50:
        s = df[df["leak_free"]]
        ys, ps = s["label"].to_numpy(), s[["p0", "p1", "p2", "p3"]].to_numpy().argmax(1)
        out["f1_leak_free"] = float(f1_score(ys, ps, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    return out


def leaderboard(preds):
    rows = []
    for name, d in preds.items():
        m = metrics_of(d["test"])
        rows.append({"model": name, **m})
    return sorted(rows, key=lambda r: -r["macro_f1"])


def scores_for(preds, name):
    d = preds.get(name)
    if d is None:
        return None
    m = metrics_of(d["test"])
    val = metrics_of(d["val"])["macro_f1"] if d.get("val") is not None else None
    return {"val_macro_f1": val, "test_macro_f1": m["macro_f1"],
            "test_recall": dict(zip(CLASS_NAMES, m["recall"]))}


# ---------------------------------------------------------------- figures and custom code
def discover_figures(cfg, limit=24):
    d = Path(cfg["figures_dir"])
    if not d.exists():
        return []
    return sorted([p for p in d.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])[:limit]


def load_callable(spec):
    """'package.module:function' -> function"""
    sys.path.insert(0, ".")
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)
