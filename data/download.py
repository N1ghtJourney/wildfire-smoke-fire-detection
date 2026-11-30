"""data/download.py - get D-Fire into data/raw/dfire and verify it.

Usage:
    python data/download.py            # verify only (or download if a URL is set)
Optional: put the Drive folder link from the official repo in configs/config.yaml
(dfire_url) and `pip install gdown` to download automatically.
"""
from pathlib import Path

import yaml

# official split, 21,527 total
EXPECTED = {"train": 14122, "val": 3099, "test": 4306}
IMG_EXT = {".jpg", ".jpeg", ".png"}
REPO = "https://github.com/gaiasd/DFireDataset"


def verify(raw):
    ok = True
    if not (raw / "data.yaml").exists():
        print("MISSING:", raw / "data.yaml")
        ok = False
    for sp, n_exp in EXPECTED.items():
        imgs = raw / sp / "images"
        lbls = raw / sp / "labels"
        n = sum(1 for p in imgs.iterdir() if p.suffix.lower()
                in IMG_EXT) if imgs.exists() else 0
        m = len(list(lbls.glob("*.txt"))) if lbls.exists() else 0
        status = "OK" if (n == n_exp and m == n_exp) else "PROBLEM"
        print(f"{sp:5s} images={n} labels={m} expected={n_exp} -> {status}")
        ok &= (status == "OK")
    return ok


def main():
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    raw = Path(cfg["paths"]["raw"]) / "dfire"
    url = cfg.get("dfire_url")

    if not raw.exists() and url:
        import gdown                                  # pip install gdown
        raw.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(url, output=str(raw), quiet=False)

    if raw.exists() and verify(raw):
        print("D-Fire is ready.")
        return
    print(f"""
D-Fire is missing or incomplete at {raw}.
1. Open {REPO} and use the link 'Training, validation and test sets'.
2. Download and unzip it so that this layout exists:
     {raw}/train/images, train/labels, val/..., test/..., data.yaml
3. Run this script again to verify.
Do not commit the data (it is gitignored).""")


if __name__ == "__main__":
    main()
