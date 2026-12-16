"""representation/eval_latents.py - nearest-centroid, k-NN (k=5), confusion matrices,
t-SNE on AE latents + final comparison table (M3). CPU only.

2 classes only: smoke (0) and fire (1) after remapping.
Comparison table: uses {name}_fire_smoke_preds.csv (2-class) when it exists; otherwise falls
back to the old 4-class file filtered to smoke/fire and marks the row "(4-class, filtered)".
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import TSNE

from representation.preds_io import KEEP, NAMES, TAG, split_df

R = "representation/results"
FIG = f"{R}/figures"
os.makedirs(FIG, exist_ok=True)
SEED = 42
K = 5                          # k of k-NN (fixed)
NC = len(KEEP)


def load_latent(part):
    d = np.load(f"{R}/ae_latent_{part}{TAG}.npz")
    X = [d[k] for k in d.files if d[k].ndim == 2 and d[k].shape[1] == 256][0]
    df = split_df(part)
    assert len(X) == len(df), (part, X.shape, len(df))
    assert (df["label"].values == d["y"]).all(), f"{part}: labels differ from the saved latents"
    return X, df["label"].values, df["leak_free"].values.astype(bool)


def f1(y, p): return float(f1_score(y, p, average="macro"))


Xtr, ytr, _ = load_latent("train")
Xva, yva, _ = load_latent("val")
Xte, yte, lfte = load_latent("test")
print("latents", Xtr.shape, Xva.shape, Xte.shape)

# ---- nearest-centroid (Euclidean), centroids from train only ----
mu = np.stack([Xtr[ytr == k].mean(0) for k in range(NC)])
def nc(X): return ((X[:, None, :] - mu[None]) ** 2).sum(-1).argmin(1)
pva, pte = nc(Xva), nc(Xte)
res = {"ae_nearest_centroid": (accuracy_score(yte, pte), f1(yte, pte), f1(yte[lfte], pte[lfte]), f1(yva, pva))}

# ---- k-NN, k fixed = 5 ----
knn = KNeighborsClassifier(K).fit(Xtr, ytr)
val_f1 = f1(yva, knn.predict(Xva))
print(f"k={K} val F1 {val_f1:.4f}")
pk = knn.predict(Xte)
res[f"ae_knn_k{K}"] = (accuracy_score(yte, pk), f1(yte, pk), f1(yte[lfte], pk[lfte]), val_f1)

# ---- confusion matrices (row-normalised) ----
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (n, p) in zip(ax, [("nearest-centroid", pte), (f"k-NN k={K}", pk)]):
    cm = confusion_matrix(yte, p, normalize="true")
    a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(NC)); a.set_xticklabels(NAMES)
    a.set_yticks(range(NC)); a.set_yticklabels(NAMES)
    for i in range(NC):
        for j in range(NC): a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
    a.set_title(f"AE latent - {n}")
plt.tight_layout(); plt.savefig(f"{FIG}/ae_confusion.png", dpi=150); plt.close()

# ---- t-SNE on a val subsample ----
n_sub = min(2000, len(Xva))
idx = np.random.RandomState(SEED).choice(len(Xva), n_sub, replace=False)
Z = TSNE(2, perplexity=30, random_state=SEED).fit_transform(Xva[idx])
plt.figure(figsize=(6, 5))
for k in range(NC):
    m = yva[idx] == k
    plt.scatter(Z[m, 0], Z[m, 1], s=6, label=NAMES[k])
plt.legend(); plt.title(f"t-SNE of AE latent (val, {n_sub} pts)")
plt.tight_layout(); plt.savefig(f"{FIG}/ae_tsne.png", dpi=150); plt.close()

# ---- final comparison table ----
def read_preds(name, label):
    new = f"{R}/{name}{TAG}_preds.csv"
    old = f"{R}/{name}_preds.csv"
    if os.path.exists(new):                                   # true 2-class predictions
        d = pd.read_csv(new)
        g = lambda t: f1(t.label, t.pred)
    elif os.path.exists(old):                                 # old 4-class predictions
        d = pd.read_csv(old)
        d = d[d.label.isin(KEEP)]                             # none/both predictions count as errors
        g = lambda t: float(f1_score(t.label, t.pred, labels=KEEP, average="macro"))
        label += " (4-class, filtered)"
    else:
        print("missing predictions for", name); return None
    lf = d[d.leak_free == True]
    return [label, accuracy_score(d.label, d.pred), g(d), g(lf)]


rows = []
for name, label in [("random_init_probe", "ResNet18 random-init + LogReg"),
                    ("ae_probe", "Autoencoder + LogReg"),
                    ("resnet18_probe", "ResNet18 ImageNet frozen + LogReg"),
                    ("byol_probe", "BYOL (ImageNet+SSL) + LogReg"),
                    ("resnet_finetune", "ResNet18 fine-tune")]:
    r = read_preds(name, label)
    if r: rows.append(r)
for n, (a_, f_, l_, _) in res.items():
    rows.append([n, a_, f_, l_])
t = pd.DataFrame(rows, columns=["model", "acc", "f1_macro", "f1_leak_free"]).round(3)
t.to_csv(f"{R}/comparison{TAG}.csv", index=False)
print(t.to_string(index=False))
