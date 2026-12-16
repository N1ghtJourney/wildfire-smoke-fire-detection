"""baseline/ensembles.py - bagging, boosting et stacking OOF (M2).
Usage : python -m baseline.ensembles --quick
        python -m baseline.ensembles
"""
import argparse
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from baseline.common import CLASSES, OUT, charger, evaluer, vers_4_colonnes
from utils.io import save_predictions
from utils.logging import set_seed, log_run

SEED = 42
PCA_DIM = 200
NOMS = ["logreg", "rf", "hgb"]


def make(nom):
    if nom == "logreg":
        return LogisticRegression(C=0.1, max_iter=500,
                                  class_weight="balanced")
    if nom == "rf":   # bagging, avec erreur OOB
        return RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                      class_weight="balanced_subsample",
                                      oob_score=True, random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                          random_state=SEED)   # boosting


def fit_model(nom, X, y):
    m = make(nom)
    if nom == "hgb":
        m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        m.fit(X, y)
    return m


def oof_probs(nom, X, y, groups):
    """Predictions out-of-fold, plis par groupe (pas de quasi-doublons
    des deux cotes d'un pli)."""
    oof = np.zeros((len(X), len(CLASSES)))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X, y, groups):
        oof[va] = fit_model(nom, X[tr], y[tr]).predict_proba(X[va])
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    set_seed(SEED)
    t0 = time.time()

    Xtr, ytr, dtr = charger("train")
    Xva, yva, dva = charger("val")
    Xte, yte, dte = charger("test")
    groups = dtr["group_id"].to_numpy()
    print("classes :", CLASSES, "| images train :", len(ytr))
    if quick:
        idx = np.random.RandomState(SEED).choice(len(Xtr), 2000,
                                                 replace=False)
        Xtr, ytr, groups = Xtr[idx], ytr[idx], groups[idx]

    scaler = StandardScaler().fit(Xtr)
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(
        scaler.transform(Xtr))
    f = lambda X: pca.transform(scaler.transform(X))
    Ztr, Zva, Zte = f(Xtr), f(Xva), f(Xte)

    suffixe = "_quick" if quick else ""
    oof, pva, pte, metrics = {}, {}, {}, {}

    for nom in NOMS:
        print(f"\n== {nom} ==  ({time.time() - t0:.0f} s)")
        m = fit_model(nom, Ztr, ytr)
        if nom == "rf":
            print(f"  erreur OOB (RF) = {1 - m.oob_score_:.3f}")
        pva[nom], pte[nom] = m.predict_proba(Zva), m.predict_proba(Zte)
        v4, t4 = (vers_4_colonnes(pva[nom], CLASSES),
                  vers_4_colonnes(pte[nom], CLASSES))
        metrics[nom] = {"val": evaluer("val", yva, v4.argmax(1)),
                        "test": evaluer("test", yte, t4.argmax(1))}
        oof[nom] = oof_probs(nom, Ztr, ytr, groups)
        save_predictions(dva, v4, nom + suffixe + "_val", OUT, SEED)
        save_predictions(dte, t4, nom + suffixe, OUT, SEED)

    print(f"\n== stacking ==  ({time.time() - t0:.0f} s)")
    meta = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    meta.fit(np.hstack([oof[n] for n in NOMS]), ytr)
    sva = vers_4_colonnes(
        meta.predict_proba(np.hstack([pva[n] for n in NOMS])), CLASSES)
    ste = vers_4_colonnes(
        meta.predict_proba(np.hstack([pte[n] for n in NOMS])), CLASSES)
    metrics["stacking"] = {"val": evaluer("val", yva, sva.argmax(1)),
                           "test": evaluer("test", yte, ste.argmax(1))}
    save_predictions(dva, sva, "stacking" + suffixe + "_val", OUT, SEED)
    save_predictions(dte, ste, "stacking" + suffixe, OUT, SEED)

    log_run(OUT, "ensembles" + suffixe,
            {"seed": SEED, "pca": PCA_DIM, "base": NOMS, "quick": quick,
             "classes": CLASSES,
             "cv": "StratifiedGroupKFold(5) par group_id"}, metrics)
    print("\nTermine. Resultats dans", OUT)


if __name__ == "__main__":
    main()
