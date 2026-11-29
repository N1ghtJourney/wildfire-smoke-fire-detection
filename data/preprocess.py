"""data/split.py - scan D-Fire, hash images, measure leakage, write split.csv.

Usage:
    python data/split.py                  # keep the official split (v0)
    python data/split.py --mode regroup   # re-split by near-duplicate group
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLITS = ["train", "val", "test"]
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def class_ids(raw_dir):
    """Read smoke/fire class IDs from data.yaml instead of guessing."""
    cfg = yaml.safe_load((raw_dir / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    names = [str(n).lower() for n in names]
    print("Classes in data.yaml:", names)
    return names.index("smoke"), names.index("fire")


def scan(raw_dir, smoke_id, fire_id):
    rows = []
    for sp in SPLITS:
        for img in sorted((raw_dir / sp / "images").iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = raw_dir / sp / "labels" / f"{img.stem}.txt"
            classes = set()
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if line.strip():
                        classes.add(int(float(line.split()[0])))
            s, f = int(smoke_id in classes), int(fire_id in classes)
            rows.append(dict(
                image_id=img.stem, filepath=img.as_posix(),
                has_fire=f, has_smoke=s, label=s + 2 * f,  # 0 none,1 smoke,2 fire,3 both
                official_split=sp, label_file_found=lbl.exists()))
    df = pd.DataFrame(rows)
    assert df["image_id"].is_unique, "duplicate image_id across splits"
    return df


def phash_u64(path):
    try:
        with Image.open(path) as im:
            return int(str(imagehash.phash(im.convert("RGB"))), 16)
    except Exception:
        return None


def near_dup_groups(h, thr):
    """Connected components of the graph 'Hamming distance <= thr'."""
    n = len(h)
    rows, cols = [], []
    for i in tqdm(range(n - 1), desc="grouping"):
        x = (h[i + 1:] ^ h[i]).view(np.uint8).reshape(-1, 8)
        d = POPCOUNT[x].sum(axis=1)
        j = np.nonzero(d <= thr)[0] + i + 1
        rows.append(np.full(len(j), i))
        cols.append(j)
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--mode", choices=["official", "regroup"], default="official")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    thr = cfg["split"]["phash_threshold"]
    raw = Path(cfg["paths"]["raw"]) / "dfire"
    out = Path(cfg["paths"]["split_dir"])
    out.mkdir(parents=True, exist_ok=True)

    smoke_id, fire_id = class_ids(raw)
    df = scan(raw, smoke_id, fire_id)
    print("Images found:", len(df))
    print("Missing label files:", int((~df.label_file_found).sum()))

    with ThreadPoolExecutor(max_workers=8) as ex:
        hashes = list(tqdm(ex.map(phash_u64, df["filepath"]),
                           total=len(df), desc="phash"))
    ok = np.array([h is not None for h in hashes])
    print("Corrupt/unreadable images dropped:", int((~ok).sum()))
    df = df[ok].reset_index(drop=True)
    h = np.array([x for x in hashes if x is not None], dtype=np.uint64)

    df["group_id"] = near_dup_groups(h, thr)

    # ---- leakage measurement on the OFFICIAL split ----
    n_splits_per_group = df.groupby("group_id")["official_split"].nunique()
    leaky = df["group_id"].map(n_splits_per_group > 1)
    sizes = df["group_id"].value_counts()
    train_groups = set(df.loc[df.official_split == "train", "group_id"])
    leak = {
        "groups_total": int(df["group_id"].nunique()),
        "groups_spanning_several_splits": int((n_splits_per_group > 1).sum()),
        "images_in_such_groups": int(leaky.sum()),
        "largest_group_size": int(sizes.max()),
        "test_images_with_dup_in_train": int(
            ((df.official_split == "test") & df.group_id.isin(train_groups)).sum()),
        "val_images_with_dup_in_train": int(
            ((df.official_split == "val") & df.group_id.isin(train_groups)).sum()),
    }
    print(json.dumps(leak, indent=2))

    # ---- final split ----
    if args.mode == "official":
        df["split"] = df["official_split"]
    else:
        df["split"] = "train"
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
        for k, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
            if k == 0:
                df.loc[idx, "split"] = "test"
            elif k == 1:
                df.loc[idx, "split"] = "val"

    verify(df, strict_groups=(args.mode == "regroup"))

    cols = ["image_id", "filepath", "has_fire", "has_smoke", "label",
            "group_id", "split", "official_split"]
    df[cols].to_csv(out / "split.csv", index=False)

    info = {
        "mode": args.mode, "seed": seed, "phash_threshold": thr,
        "class_ids": {"smoke": smoke_id, "fire": fire_id},
        "n_images": len(df),
        "counts": df["split"].value_counts().to_dict(),
        "class_counts": pd.crosstab(df["split"], df["label"]).to_dict(),
        "leakage_official_split": leak,
    }
    (out / "split_info.json").write_text(json.dumps(info, indent=2))
    print(pd.crosstab(df["split"], df["label"], normalize="index").round(3))


def verify(df, strict_groups):
    paths = {s: set(df.loc[df.split == s, "filepath"]) for s in SPLITS}
    assert paths["train"].isdisjoint(paths["val"])
    assert paths["train"].isdisjoint(paths["test"])
    assert paths["val"].isdisjoint(paths["test"])
    for s in SPLITS:
        assert set(df.loc[df.split == s, "label"]) == {0, 1, 2, 3}, f"missing class in {s}"
    if strict_groups:
        g = {s: set(df.loc[df.split == s, "group_id"]) for s in SPLITS}
        assert g["train"].isdisjoint(g["val"]) and g["train"].isdisjoint(g["test"]) \
            and g["val"].isdisjoint(g["test"]), "near-duplicate group spans two splits"
    print("verify_split: OK")


if __name__ == "__main__":
    main()