"""representation/eval_latents.py - nearest-centroid, k-NN, confusion matrices,
t-SNE on AE latents + final comparison table (M3). CPU only."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import TSNE
from utils.io import load_split, CLASS_NAMES

R = "representation/results"
FIG = f"{R}/figures"
import os; os.makedirs(FIG, exist_ok=True)
SEED = 42


def load_latent(part):
    d = np.load(f"{R}/ae_latent_{part}.npz")
    X = [d[k] for k in d.files if d[k].ndim == 2 and d[k].shape[1] == 256][0]
    df = load_split(part)
    assert len(X) == len(df), (part, X.shape, len(df))
    return X, df["label"].values, df["leak_free"].values.astype(bool)


def f1(y, p): return float(f1_score(y, p, average="macro"))


Xtr, ytr, _ = load_latent("train")
Xva, yva, _ = load_latent("val")
Xte, yte, lfte = load_latent("test")
print("latents", Xtr.shape, Xva.shape, Xte.shape)

# ---- nearest-centroid (Euclidean), centroids from train only ----
mu = np.stack([Xtr[ytr == k].mean(0) for k in range(4)])
def nc(X): return ((X[:, None, :] - mu[None]) ** 2).sum(-1).argmin(1)
pva, pte = nc(Xva), nc(Xte)
res = {"ae_nearest_centroid": (accuracy_score(yte, pte), f1(yte, pte), f1(yte[lfte], pte[lfte]), f1(yva, pva))}

# ---- k-NN, k chosen on val ----
best = (-1, None)
for k in [1, 3, 5, 11, 21, 51]:
    s = f1(yva, KNeighborsClassifier(k).fit(Xtr, ytr).predict(Xva))
    print(f"k={k} val F1 {s:.4f}")
    if s > best[0]: best = (s, k)
knn = KNeighborsClassifier(best[1]).fit(Xtr, ytr)
pk = knn.predict(Xte)
res[f"ae_knn_k{best[1]}"] = (accuracy_score(yte, pk), f1(yte, pk), f1(yte[lfte], pk[lfte]), best[0])

# ---- confusion matrices (row-normalised) ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (n, p) in zip(ax, [("nearest-centroid", pte), (f"k-NN k={best[1]}", pk)]):
    cm = confusion_matrix(yte, p, normalize="true")
    a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(4)); a.set_xticklabels(CLASS_NAMES)
    a.set_yticks(range(4)); a.set_yticklabels(CLASS_NAMES)
    for i in range(4):
        for j in range(4): a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
    a.set_title(f"AE latent - {n}")
plt.tight_layout(); plt.savefig(f"{FIG}/ae_confusion.png", dpi=150); plt.close()

# ---- t-SNE on a val subsample ----
idx = np.random.RandomState(SEED).choice(len(Xva), 2000, replace=False)
Z = TSNE(2, perplexity=30, random_state=SEED).fit_transform(Xva[idx])
plt.figure(figsize=(6, 5))
for k in range(4):
    m = yva[idx] == k
    plt.scatter(Z[m, 0], Z[m, 1], s=6, label=CLASS_NAMES[k])
plt.legend(); plt.title("t-SNE of AE latent (val, 2000 pts)")
plt.tight_layout(); plt.savefig(f"{FIG}/ae_tsne.png", dpi=150); plt.close()

# ---- final comparison table (from preds CSVs + the rows above) ----
rows = []
for name, label in [("random_init_probe", "ResNet18 random-init + LogReg"),
                    ("ae_probe", "Autoencoder + LogReg"),
                    ("resnet18_probe", "ResNet18 ImageNet frozen + LogReg"),
                    ("byol_probe", "BYOL (ImageNet+SSL) + LogReg"),
                    ("resnet_finetune", "ResNet18 fine-tune")]:
    d = pd.read_csv(f"{R}/{name}_preds.csv"); lf = d[d.leak_free == True]
    rows.append([label, accuracy_score(d.label, d.pred), f1(d.label, d.pred), f1(lf.label, lf.pred)])
for n, (a_, f_, l_, _) in res.items():
    rows.append([n, a_, f_, l_])
t = pd.DataFrame(rows, columns=["model", "acc", "f1_macro", "f1_leak_free"]).round(3)
t.to_csv(f"{R}/comparison.csv", index=False)
print(t.to_string(index=False))
