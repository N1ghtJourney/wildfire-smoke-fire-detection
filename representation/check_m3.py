"""representation/check_m3.py - audit of the M3 deliverables (smoke/fire, 2 classes):
what exists, what is missing, red flags.
Usage (project root): python -m representation.check_m3 [results_dir]   (default: representation/results)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from representation.preds_io import TAG, NAMES, KEEP, split_df

R = Path(sys.argv[1] if len(sys.argv) > 1 else "representation/results")
FILES = [f"autoencoder_best{TAG}.pt", f"autoencoder_run{TAG}.json",
         f"ae_latent_train{TAG}.npz", f"ae_latent_val{TAG}.npz", f"ae_latent_test{TAG}.npz",
         "figures/reconstructions.png", "figures/ae_confusion.png",
         "figures/ae_tsne.png", f"comparison{TAG}.csv"]
MODELS = {"random_init_probe": "ResNet18 random-init + LogReg", "ae_probe": "Autoencoder + LogReg",
          "resnet18_probe": "ResNet18 ImageNet + LogReg", "byol_probe": "BYOL + LogReg",
          "resnet_finetune": "ResNet18 fine-tune"}
try:
    n_test = len(split_df("test"))
except Exception:
    n_test = None

print(f"== 1. files in {R} ==")
for f in FILES:
    print(f"  {'OK     ' if (R / f).exists() else 'MISSING'} {f}")

print("\n== 2. predictions on TEST (smoke/fire) ==")
rows = []
for name, label in MODELS.items():
    p, pv = R / f"{name}{TAG}_preds.csv", R / f"{name}{TAG}_val_preds.csv"
    if not p.exists():
        rows.append([label, None, None, None, None, "MISSING"]); continue
    d = pd.read_csv(p)
    if n_test is None:
        n_test = len(d)
    lf = d[d.leak_free == True]
    rec = recall_score(d.label, d.pred, average=None, labels=list(range(len(KEEP))), zero_division=0)
    f, fl = f1_score(d.label, d.pred, average="macro"), f1_score(lf.label, lf.pred, average="macro")
    note = []
    if len(d) != n_test: note.append(f"rows {len(d)}!={n_test}")
    if f < 0.55: note.append("near chance (2 classes)")
    if rec.min() < 0.10: note.append(f"recall_{NAMES[int(rec.argmin())]}={rec.min():.2f}")
    if f - fl > 0.05: note.append(f"leak gap {f - fl:.2f}")
    if not pv.exists(): note.append("no val preds")
    rows.append([label, round(accuracy_score(d.label, d.pred), 3), round(f, 3), round(fl, 3),
                 "/".join(f"{r:.2f}" for r in rec), "; ".join(note) or "ok"])
print(pd.DataFrame(rows, columns=["model", "acc", "F1", "F1_leak_free",
                                  "recall smoke/fire", "flags"]).to_string(index=False))

print("\n== 3. autoencoder training curve ==")
j = R / f"autoencoder_run{TAG}.json"
if j.exists():
    m = json.load(open(j))["metrics"]; h = m["history"]
    va = [e["val_loss"] for e in h]; tr = [e["train_loss"] for e in h]
    print(f"  epochs={len(h)} best_val={m['best_val_loss']:.5f} final_train={tr[-1]:.5f} final_val={va[-1]:.5f}")
    if int(np.argmin(va)) >= len(va) - 2: print("  -> val still improving at the end: train more epochs")
    if va[-1] > 1.15 * min(va): print("  -> val rising vs its best: overfitting")
    if va[-1] > 1.5 * tr[-1]: print("  -> big train/val gap: add augmentation / weight decay")
    print("  (sane range for 128x128 images in [0,1]: MSE ~0.005-0.02)")
else:
    print(f"  {j.name} missing (the training run was interrupted before the log was written)")
