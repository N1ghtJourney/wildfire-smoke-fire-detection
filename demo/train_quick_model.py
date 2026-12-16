"""demo/train_quick_model.py - logistic regression on the cached ResNet18 embeddings.
Run from the project root: python demo/train_quick_model.py
C is chosen on VAL only; test is evaluated once at the end."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score

from utils.io import load_split
from utils.logging import set_seed

set_seed(42)
emb_path = Path("data/processed/emb_resnet18.npy")
if not emb_path.exists():
    sys.exit("Missing data/processed/emb_resnet18.npy (ResNet18 features of all images, "
             "row order of split_v1.csv). Copy it from the team.")
E = np.load(emb_path)
df = load_split()                      # full table, same row order as the embeddings
assert len(E) == len(df), (len(E), len(df))
y = df["label"].to_numpy()
tr, va, te = [(df["split"] == s).to_numpy() for s in ("train", "val", "test")]

best = None
for C in [1, 10, 100, 1000]:
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(E[tr], y[tr])
    f1 = f1_score(y[va], clf.predict(E[va]), average="macro")
    print(f"C={C:<5} val macro-F1 = {f1:.3f}")
    if best is None or f1 > best[0]:
        best = (f1, C, clf)
f1_val, C, clf = best

lf = te & df["leak_free"].to_numpy(dtype=bool)
pred = clf.predict(E[te])
metrics = {
    "model": "logistic regression on frozen ResNet18 features",
    "C": C,
    "val_macro_f1": round(float(f1_val), 3),
    "test_macro_f1": round(float(f1_score(y[te], pred, average="macro")), 3),
    "test_leak_free_macro_f1": round(float(f1_score(y[lf], clf.predict(E[lf]), average="macro")), 3),
    "test_recall": dict(zip(
        ["none", "smoke", "fire only", "fire + smoke"],
        recall_score(y[te], pred, average=None, labels=[0, 1, 2, 3]).round(3).tolist())),
}
Path("demo/models").mkdir(parents=True, exist_ok=True)
joblib.dump(clf, "demo/models/logreg_resnet18.joblib")
Path("demo/models/metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
