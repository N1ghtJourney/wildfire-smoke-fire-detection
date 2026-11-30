"""data/class_balance.py - class counts per split (table + figure for the report).

Usage: python data/class_balance.py
Output: report/figures/class_balance.png, report/figures/class_balance.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

NAMES = ["none", "smoke", "fire only", "fire + smoke"]
ORDER = ["train", "val", "test"]


def main():
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    df = pd.read_csv(cfg.get("split_file", "data/split/split_v1.csv"))
    out = Path("report/figures")
    out.mkdir(parents=True, exist_ok=True)

    counts = pd.crosstab(df["split"], df["label"]).reindex(ORDER)
    counts.columns = NAMES
    counts["total"] = counts.sum(axis=1)
    counts.loc["all"] = counts.sum()
    share = (counts[NAMES].div(counts["total"], axis=0) * 100).round(1)

    table = counts.astype(str) + " (" + share.reindex(counts.index).astype(str).reindex(
        columns=counts.columns, fill_value="") + "%)"
    for c in NAMES:
        table[c] = counts[c].astype(str) + " (" + share[c].astype(str) + "%)"
    table["total"] = counts["total"]
    table.to_csv(out / "class_balance.csv")
    print(table.to_string())

    lf = df[(df.split == "test") & df.leak_free]
    lf_counts = lf["label"].value_counts().reindex(range(4), fill_value=0)
    print("\nleak-free test:", len(lf), dict(zip(NAMES, lf_counts.tolist())))
    print("imbalance ratio (max/min class):",
          round(counts.loc["all", NAMES].max() / counts.loc["all", NAMES].min(), 2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pct = counts.loc[ORDER, NAMES].div(counts.loc[ORDER, "total"], axis=0) * 100
    pct.plot(kind="bar", ax=ax[0], rot=0)
    ax[0].set_ylabel("Share of split (%)")
    ax[0].set_title("Class distribution per split (v1)")
    ax[0].legend(title="Class", fontsize=8)

    tot = counts.loc["all", NAMES]
    bars = ax[1].bar(NAMES, tot.values, color="tab:gray")
    ax[1].bar_label(bars)
    ax[1].set_ylabel("Number of images")
    ax[1].set_title("Total class counts (21,527 images)")
    ax[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(out / "class_balance.png", dpi=150)
    print("saved", out / "class_balance.png")


if __name__ == "__main__":
    main()