

import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")

OUT = Path("evalution2/results")
OUT.mkdir(parents=True, exist_ok=True)
NAMES4 = ["none", "smoke", "fire", "both"]
NAMES3 = ["none", "smoke", "fire"]

# (display name, family, csv path) - 4 classes: none/smoke/fire/both
MODELS_4C = [
    ("HOG+SVM", "M2 baseline", "baseline/results/svm_hog_preds.csv"),
    ("Logistic regression", "M2 ensembles", "baseline/results/logreg_preds.csv"),
    ("Random forest", "M2 ensembles", "baseline/results/rf_preds.csv"),
    ("HistGradBoosting", "M2 ensembles", "baseline/results/hgb_preds.csv"),
    ("Stacking", "M2 ensembles", "baseline/results/stacking_preds.csv"),
    ("ResNet18 random init + LR", "M3 representation",
     "representation/results/random_init_probe_preds.csv"),
    ("Autoencoder + LR", "M3 representation",
     "representation/results/ae_probe_preds.csv"),
    ("ResNet18 frozen + LR", "M3 representation",
     "representation/results/resnet18_probe_preds.csv"),
    ("BYOL (SSL) + LR", "M3 representation",
     "representation/results/byol_probe_preds.csv"),
    ("ResNet18 fine-tune", "M3 representation",
     "representation/results/resnet_finetune_preds.csv"),
]
# 3 classes (none/smoke/fire): only M2 ran this variant in the repo
MODELS_3C = [(n, f, p.replace("baseline/results/", "baseline/results_3c/"))
             for n, f, p in MODELS_4C if p.startswith("baseline/")]


def load(models):
    """dict name -> DataFrame sorted by image_id; checks all models share the same images."""
    out, ref = {}, None
    for name, fam, path in models:
        d = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)
        ids = d.image_id.tolist()
        if ref is None:
            ref = ids
        assert ids == ref, f"{name}: image ids differ from the other models"
        d.attrs["family"] = fam
        out[name] = d
    return out


def scores(y, p, labels):
    pr, rc, f1, _ = precision_recall_fscore_support(
        y, p, labels=labels, zero_division=0)
    return {"n": len(y), "acc": accuracy_score(y, p),
            "f1_macro": f1_score(y, p, labels=labels, average="macro", zero_division=0),
            "precision": pr, "recall": rc, "f1": f1}


def evaluate(models, names, tag):
    labels = list(range(len(names)))
    data = load(models)
    rows, per = [], []
    for name, d in data.items():
        for subset, m in (("test", np.ones(len(d), bool)), ("test_leak_free", d.leak_free.to_numpy(bool))):
            s = scores(d.label[m], d.pred[m], labels)
            rows.append({"model": name, "family": d.attrs["family"], "subset": subset, "n": s["n"],
                         "acc": s["acc"], "f1_macro": s["f1_macro"],
                         "fire_recall": s["recall"][2], "fire_precision": s["precision"][2], "fire_f1": s["f1"][2]})
            for k, c in enumerate(names):
                per.append({"model": name, "subset": subset, "class": c, "precision": s["precision"][k],
                            "recall": s["recall"][k], "f1": s["f1"][k]})
    m = pd.DataFrame(rows)
    p = pd.DataFrame(per)
    m.round(4).to_csv(OUT / f"metrics_{tag}.csv", index=False)
    p.round(4).to_csv(OUT / f"per_class_{tag}.csv", index=False)
    return m, p


def draw_confusion_matrix(ax, y, p, names, title):
    k = len(names)
    cm = confusion_matrix(y, p, labels=range(k))
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > .55 else "black", fontsize=7)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("predicted", fontsize=8)
    ax.set_ylabel("true", fontsize=8)
    ax.set_title(title, fontsize=9)


def grid_confusion_matrices(models, names, tag):
    data = load(models)
    n = len(data)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(
        3.3 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, d) in zip(axes.ravel(), data.items()):
        ax.axis("on")
        draw_confusion_matrix(ax, d.label, d.pred, names, name)
    fig.suptitle(f"Confusion matrices - v1 test ({tag})", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{tag}.png", dpi=150)
    plt.close(fig)
    return data


def pca_visualization(models, tag):
    """PCA figure on class-probability space of the best model (ResNet18 fine-tune)."""
    data = load(models)
    d = data["ResNet18 fine-tune"]
    COL = {0: "#2ca02c", 1: "#7f7f7f", 2: "#d62728", 3: "#ff7f0e"}

    X = d[[f"p_{n}" for n in NAMES4]].to_numpy()
    pca = PCA(2, random_state=42).fit(X)
    Z = pca.transform(X)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, n in enumerate(NAMES4):
        m = d.label.to_numpy() == k
        ax[0].scatter(Z[m, 0], Z[m, 1], s=6, c=COL[k], label=n, alpha=.6)
    ax[0].set_title("true label")
    ax[0].legend(markerscale=3, fontsize=8)
    wrong = (d.label != d.pred).to_numpy()
    ax[1].scatter(Z[~wrong, 0], Z[~wrong, 1], s=5,
                  c="#bbbbbb", label="correct", alpha=.5)
    ax[1].scatter(Z[wrong, 0], Z[wrong, 1], s=7,
                  c="#d62728", label="error", alpha=.7)
    ax[1].set_title("errors")
    ax[1].legend(markerscale=3, fontsize=8)
    for a in ax:
        a.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
        a.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    fig.suptitle(f"PCA of ResNet18 fine-tune - v1 test - {tag}")
    fig.tight_layout()
    fig.savefig(OUT / f"pca_resnet_finetune_{tag}.png", dpi=150)
    plt.close(fig)
    print(f"saved pca_resnet_finetune_{tag}.png | explained:",
          pca.explained_variance_ratio_.round(3))


def error_analysis(models):
    """Error analysis from the prediction files."""
    data = load(models)
    ref = data["ResNet18 fine-tune"]
    n = len(ref)

    # 1) most frequent confusions per model
    rows = []
    for name, d in data.items():
        e = d[d.label != d.pred]
        for (t, p), c in e.groupby(["label", "pred"]).size().items():
            rows.append({"model": name, "true": NAMES4[t], "pred": NAMES4[p], "count": c,
                         "share_of_errors": c / len(e), "share_of_true_class": c / (d.label == t).sum()})
    conf = pd.DataFrame(rows).sort_values(
        ["model", "count"], ascending=[True, False])
    conf.round(4).to_csv(OUT / "top_confusions.csv", index=False)

    # 2) confident errors of the best model
    pcols = [f"p_{c}" for c in NAMES4]
    e = ref[ref.label != ref.pred].copy()
    e["confidence"] = e[pcols].max(axis=1)
    e["true_name"] = e.label.map(dict(enumerate(NAMES4)))
    e["pred_name"] = e.pred.map(dict(enumerate(NAMES4)))
    e = e.sort_values("confidence", ascending=False)
    e[["image_id", "true_name", "pred_name", "confidence", "leak_free", "official_split"]].head(100) \
        .round(4).to_csv(OUT / "confident_errors.csv", index=False)

    # 3) errors by origin split and by leak-free subset
    rows = []
    for name, d in data.items():
        for key, g in d.groupby("official_split"):
            rows.append({"model": name, "group": f"official_{key}", "n": len(
                g), "error_rate": (g.label != g.pred).mean()})
        for key, g in d.groupby("leak_free"):
            rows.append({"model": name, "group": f"leak_free={key}", "n": len(
                g), "error_rate": (g.label != g.pred).mean()})
    pd.DataFrame(rows).round(4).to_csv(
        OUT / "errors_by_origin.csv", index=False)

    # 4) agreement between models
    P = pd.DataFrame({k: d.pred.to_numpy() for k, d in data.items()})
    y = ref.label.to_numpy()
    ok = (P.to_numpy() == y[:, None])
    fam = {"M2": [k for k, d in data.items() if d.attrs["family"].startswith("M2")],
           "M3": [k for k, d in data.items() if d.attrs["family"].startswith("M3")]}
    agr = pd.DataFrame([
        {"set": "all models", "never_correct": (
            ~ok.any(1)).mean(), "oracle_acc": ok.any(1).mean()},
        {"set": "M2 only", "never_correct": (~ok[:, [list(P).index(k) for k in fam['M2']]].any(1)).mean(),
         "oracle_acc": ok[:, [list(P).index(k) for k in fam['M2']]].any(1).mean()},
        {"set": "M3 only", "never_correct": (~ok[:, [list(P).index(k) for k in fam['M3']]].any(1)).mean(),
         "oracle_acc": ok[:, [list(P).index(k) for k in fam['M3']]].any(1).mean()}])
    agr.round(4).to_csv(OUT / "model_agreement.csv", index=False)
    hard = ref.loc[~ok.any(1), ["image_id", "label"]]
    hard.to_csv(OUT / "never_correct_images.csv", index=False)

    # summary
    print(
        f"best model: ResNet18 fine-tune | test n={n} | errors={len(e)} ({len(e)/n:.1%})")
    print("\nTop confusions (ResNet18 fine-tune):")
    print(conf[conf.model ==
          'ResNet18 fine-tune'].head(6).round(3).to_string(index=False))
    print("\nFire class (true=fire) - where it goes, per model:")
    for name, d in data.items():
        f = d[d.label == 2]
        print(f"  {name:28s} n={len(f)} ->",
              {NAMES4[k]: int((f.pred == k).sum()) for k in range(4)})
    print("\nFalse alarms on 'none' predicted fire/both, per model:")
    for name, d in data.items():
        z = d[d.label == 0]
        print(f"  {name:28s} {(z.pred.isin([2, 3])).sum()}/{len(z)}")
    print("\nAgreement:")
    print(agr.round(3).to_string(index=False))
    print("\nError rate by official origin (best model):")
    print(pd.DataFrame(rows)[lambda r: r.model ==
          'ResNet18 fine-tune'].round(3).to_string(index=False))
    print("\nConfident errors (top 5):")
    print(e.head(5)[["image_id", "true_name", "pred_name",
          "confidence"]].round(3).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["metrics", "confusion", "pca", "error"], default="metrics")
    args = parser.parse_args()

    if args.mode == "metrics":
        for models, names, tag in ((MODELS_4C, NAMES4, "4c"), (MODELS_3C, NAMES3, "3c")):
            m, _ = evaluate(models, names, tag)
            print(f"\n=== {tag}: test (v1) and test leak-free ===")
            piv = m.pivot(index="model", columns="subset", values=[
                          "acc", "f1_macro", "fire_recall"]).round(3)
            print(piv.sort_values(("f1_macro", "test"), ascending=False).to_string())
    elif args.mode == "confusion":
        for models, names, tag in ((MODELS_4C, NAMES4, "4c"), (MODELS_3C, NAMES3, "3c")):
            grid_confusion_matrices(models, names, tag)
            print(f"saved confusion_{tag}.png")
    elif args.mode == "pca":
        pca_visualization(MODELS_4C, "4c")
    elif args.mode == "error":
        error_analysis(MODELS_4C)
