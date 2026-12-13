"""baseline/train_svm.py - baseline HOG + couleur -> SVM (M2).
Usage : python -m baseline.train_svm --quick
        python -m baseline.train_svm
"""
import argparse
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline.common import CLASSES, OUT, charger, evaluer, vers_4_colonnes
from utils.io import save_predictions
from utils.logging import set_seed, log_run

SEED = 42
PARAMS = {"C": 10, "gamma": "scale", "kernel": "rbf", "pca": 200,
          "class_weight": "balanced"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    set_seed(SEED)
    t0 = time.time()

    Xtr, ytr, _ = charger("train")
    Xva, yva, dva = charger("val")
    Xte, yte, dte = charger("test")
    print("classes :", CLASSES, "| images train :", len(ytr),
          "| par classe :", np.bincount(ytr)[CLASSES])

    if quick:
        idx = np.random.RandomState(SEED).choice(len(Xtr), 2000,
                                                 replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    scaler = StandardScaler().fit(Xtr)
    pca = PCA(n_components=PARAMS["pca"], random_state=SEED).fit(
        scaler.transform(Xtr))
    f = lambda X: pca.transform(scaler.transform(X))

    clf = SVC(C=PARAMS["C"], gamma=PARAMS["gamma"], kernel=PARAMS["kernel"],
              class_weight=PARAMS["class_weight"], probability=True,
              random_state=SEED)
    clf.fit(f(Xtr), ytr)
    print(f"Entrainement fini en {time.time() - t0:.0f} s")

    p_va = vers_4_colonnes(clf.predict_proba(f(Xva)), clf.classes_)
    p_te = vers_4_colonnes(clf.predict_proba(f(Xte)), clf.classes_)
    metrics = {"val": evaluer("val", yva, p_va.argmax(1)),
               "test": evaluer("test", yte, p_te.argmax(1))}

    nom = "svm_hog_quick" if quick else "svm_hog"
    save_predictions(dva, p_va, nom + "_val", OUT, SEED)
    save_predictions(dte, p_te, nom, OUT, SEED)
    log_run(OUT, nom, {**PARAMS, "seed": SEED, "quick": quick,
                       "classes": CLASSES}, metrics)
    print("Resultats sauvegardes dans", OUT)


if __name__ == "__main__":
    main()
