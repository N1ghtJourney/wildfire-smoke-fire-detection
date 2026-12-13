"""baseline/common.py - classes utilisees et fonctions partagees (M2)."""
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

from utils.io import load_split, CLASS_NAMES

# ===== SEUL ENDROIT A CHANGER =====
# Codes de M1 : 0 none, 1 smoke, 2 fire, 3 both
CLASSES = [1, 2]          # etape 1 : smoke + fire
# CLASSES = [0, 1, 2]     # etape 2 : on rajoute none
# ==================================

TAG = f"{len(CLASSES)}c"
PROC = Path("data/processed")
OUT = Path(f"baseline/results_{TAG}")


def charger(nom):
    """Features HOG+couleur, labels et split, gardes seulement pour CLASSES."""
    H = np.load(PROC / f"{nom}_hog.npy")
    C = np.load(PROC / f"{nom}_color.npy")
    y = np.load(PROC / f"{nom}_y.npy")
    df = load_split(nom)
    assert (df["label"].to_numpy() == y).all(), "ordre des images different"
    masque = np.isin(y, CLASSES)
    X = np.hstack([H, C])[masque]
    return X, y[masque], df[masque].reset_index(drop=True)


def vers_4_colonnes(probs, classes):
    """(N, k) -> (N, 4) : zeros pour les classes absentes (format de M1)."""
    out = np.zeros((len(probs), 4))
    out[:, list(classes)] = probs
    return out


def evaluer(nom, y, pred):
    m = {"acc": accuracy_score(y, pred),
         "f1_macro": f1_score(y, pred, average="macro", labels=CLASSES)}
    rec = recall_score(y, pred, average=None, labels=CLASSES)
    for c, r in zip(CLASSES, rec):
        m[f"recall_{CLASS_NAMES[c]}"] = float(r)
    print(f"  [{nom}] acc={m['acc']:.3f} F1={m['f1_macro']:.3f} rappels="
          f"{ {CLASS_NAMES[c]: round(float(r), 2) for c, r in zip(CLASSES, rec)} }")
    return {k: float(v) for k, v in m.items()}
