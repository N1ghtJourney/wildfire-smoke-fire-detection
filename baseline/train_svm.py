"""baseline/train_svm.py - baseline HOG + couleur -> SVM (M2).
Usage : python baseline/train_svm.py --quick   (test rapide, 3000 images)
        python baseline/train_svm.py           (entrainement complet)
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utils.io import load_split, save_predictions, CLASS_NAMES
from utils.logging import set_seed, log_run

SEED = 42
PROC = Path("data/processed")
OUT = Path("baseline/results")
PARAMS = {"C": 10, "gamma": "scale", "kernel": "rbf", "pca": 200,
          "class_weight": "balanced"}


def charger(nom):
    H = np.load(PROC / f"{nom}_hog.npy")
    C = np.load(PROC / f"{nom}_color.npy")
    y = np.load(PROC / f"{nom}_y.npy")
    return np.hstack([H, C]), y


def evaluer(nom, y, pred):
    m = {"acc": accuracy_score(y, pred),
         "f1_macro": f1_score(y, pred, average="macro")}
    rec = recall_score(y, pred, average=None, labels=[0, 1, 2, 3])
    for n, r in zip(CLASS_NAMES, rec):
        m[f"recall_{n}"] = float(r)
    print(f"\n[{nom}] acc={m['acc']:.3f}  F1 macro={m['f1_macro']:.3f}")
    print("  rappel par classe :",
          {n: round(float(r), 3) for n, r in zip(CLASS_NAMES, rec)})
    return {k: float(v) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    set_seed(SEED)
    t0 = time.time()

    Xtr, ytr = charger("train")
    Xva, yva = charger("val")
    Xte, yte = charger("test")

    if args.quick:   # sous-ensemble pour tester le code vite
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(Xtr), 3000, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    # tout est ajuste sur le TRAIN uniquement
    scaler = StandardScaler().fit(Xtr)
    pca = PCA(n_components=PARAMS["pca"], random_state=SEED).fit(
        scaler.transform(Xtr))
    f = lambda X: pca.transform(scaler.transform(X))

    clf = SVC(C=PARAMS["C"], gamma=PARAMS["gamma"], kernel=PARAMS["kernel"],
              class_weight=PARAMS["class_weight"], probability=True,
              random_state=SEED)
    clf.fit(f(Xtr), ytr)
    print(f"Entrainement fini en {time.time() - t0:.0f} s")

    p_va, p_te = clf.predict_proba(f(Xva)), clf.predict_proba(f(Xte))
    metrics = {"val": evaluer("val", yva, p_va.argmax(1)),
               "test": evaluer("test", yte, p_te.argmax(1))}

    nom = "svm_hog_quick" if args.quick else "svm_hog"
    save_predictions(load_split("val"), p_va, nom + "_val", OUT, SEED)
    save_predictions(load_split("test"), p_te, nom, OUT, SEED)
    log_run(OUT, nom, {**PARAMS, "seed": SEED, "quick": args.quick}, metrics)
    print("Resultats sauvegardes dans", OUT)


if __name__ == "__main__":
    main()
