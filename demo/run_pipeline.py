"""demo/run_pipeline.py - one command from data check to a ready demo.
    python demo/run_pipeline.py            # check data, quick model
    python demo/run_pipeline.py --launch   # ... then open the app
Steps whose script is missing in this repo are skipped."""
import argparse
import subprocess
import sys
from pathlib import Path

STEPS = [
    ("1/4 check the data", "data/download.py"),
    ("2/4 class balance table and figure", "data/class_balance.py"),
    ("3/4 quick model on cached embeddings", "demo/train_quick_model.py"),
    ("4/4 what the demo found of the team's work", "demo/check_connections.py"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true")
    args = ap.parse_args()
    for title, script in STEPS:
        print(f"\n=== {title} ===")
        if not Path(script).exists():
            print(f"skipped ({script} not found)")
            continue
        subprocess.run([sys.executable, script], check=True)
    if args.launch:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "demo/app.py"], check=True)
