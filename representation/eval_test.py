"""representation/eval_test.py - final TEST evaluation, leak-free scores and figures (M3).

What it does (3 classes, D-Fire-Classification, seed 42):
  1. Test predictions for: ResNet50 fine-tune (read from results/test_preds_resnet50_3cls.csv),
     ResNet50 ImageNet + KNN7, SimCLR (KNN7 + linear probe), Autoencoder (KNN7 + linear probe).
     SimCLR and Autoencoder need their saved weights (.pt); they are searched in OUT and on Drive.
  2. Sanity check: validation Macro-F1 recomputed here vs the value recorded in results/*.json.
  3. Leak-free test scores: test images whose best cosine similarity to TRAIN (ResNet50 ImageNet
     embeddings) is below a threshold. This threshold is on THESE embeddings, not on ResNet18.
  4. Figures: test confusion matrices, PCA + t-SNE of the latent spaces, AE reconstructions,
     random error examples of the ResNet50 fine-tune.
The test set is only used here, for final scoring. Nothing is trained or tuned on it.

Run from the project root (Colab):
    python -m representation.eval_test --num-classes 3
"""
import sys, os, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet18, resnet50, ResNet50_Weights
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

HERE = Path(__file__).resolve().parent
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
COLORS = {'fire': '#d62728', 'smoke': '#7f7f7f', 'neither': '#2ca02c'}


# ---------- images ----------
def _is_bad(f):
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        Image.open(f).convert('RGB')
        return False
    except Exception:
        return True
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = True


def ensure_images(dfs):
    """Copy images to local disk, then delete + re-copy empty/truncated copies."""
    copy_images(dfs)
    n = 0
    for df in dfs.values():
        for p in df.image_path:
            f = LOCAL / p
            if f.exists() and (f.stat().st_size == 0 or _is_bad(f)):
                f.unlink(); n += 1
    if n:
        print('re-copying', n, 'corrupted local images', flush=True)
        copy_images(dfs)


class ImgDS(Dataset):
    def __init__(self, df, tf): self.p, self.tf = [LOCAL / x for x in df.image_path], tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert('RGB'))


@torch.no_grad()
def extract(df, tf, fn, bs=128):
    dl = DataLoader(ImgDS(df, tf), bs, num_workers=2)
    return torch.cat([fn(x.to(DEV)).float().cpu() for x in dl]).numpy()


@torch.no_grad()
def top1_sim(Fq, Fg, chunk=512):
    """Best cosine similarity of every query to the gallery."""
    q = nn.functional.normalize(torch.from_numpy(Fq), dim=1)
    g = nn.functional.normalize(torch.from_numpy(Fg), dim=1).to(DEV)
    return torch.cat([(q[s:s + chunk].to(DEV) @ g.T).max(1).values.cpu()
                      for s in range(0, len(q), chunk)]).numpy()


# ---------- weights ----------
def find_ckpt(name, given=None):
    if given:
        return Path(given) if Path(given).exists() else None
    if (OUT / name).exists():
        return OUT / name
    root, found = Path('/content/drive/MyDrive'), []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.lower().startswith('d-fire') and d != '.Trash']
        rel = os.path.relpath(dp, root)
        if (0 if rel == '.' else rel.count(os.sep) + 1) >= 3:
            dn[:] = []
        if name in fn:
            found.append(Path(dp) / name)
    if found:
        found.sort(key=lambda p: p.stat().st_mtime)
        print(f'  {name}: found {len(found)} file(s), using the most recent:', *found, sep='\n    ')
        return found[-1]
    return None


def down(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
def up(i, o):   return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())


def build_ae():   # same architecture as representation/autoencoder.py
    enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256), down(256, 256),
                        nn.Flatten(), nn.Linear(256 * 4 * 4, 256))
    dec = nn.Sequential(nn.Linear(256, 256 * 4 * 4), nn.Unflatten(1, (256, 4, 4)),
                        up(256, 256), up(256, 128), up(128, 64), up(64, 32),
                        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
    return enc, dec


# ---------- metrics ----------
def scores(y, p, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    return {'n': int(len(y)), 'accuracy': float(accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, average='macro'))}


def recorded(fname, key):
    f = HERE / 'results' / fname
    return json.load(open(f)).get(key) if f.exists() else None


def val_check(name, pv, yva, rec):
    f1 = float(f1_score(yva, pv, average='macro'))
    if rec is None:
        print(f'  val check {name}: recomputed {f1:.4f} (no recorded value)')
    else:
        ok = 'OK' if abs(f1 - rec) < 0.01 else 'DIFFERENT -> weights/protocol differ from the notebook run'
        print(f'  val check {name}: recomputed {f1:.4f} vs recorded {rec:.4f}  {ok}')
    return f1


# ---------- figures ----------
def plot_cms(P, yte, classes, path):
    names = list(P); cols = 3; rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.1 * rows))
    axes = np.atleast_1d(axes).ravel(); k = len(classes)
    for ax, nm in zip(axes, names):
        cm = confusion_matrix(yte, P[nm][1], labels=list(range(k)))
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, vmin=0, vmax=1, cmap='Blues')
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f'{cm[i, j]}\n{pct[i, j] * 100:.0f}%', ha='center', va='center',
                        color='white' if pct[i, j] > 0.5 else 'black', fontsize=8)
        ax.set_xticks(range(k)); ax.set_xticklabels(classes, fontsize=8)
        ax.set_yticks(range(k)); ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(nm, fontsize=9)
    for ax in axes[len(names):]:
        ax.axis('off')
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_latents(embs, yte, classes, path):
    keys = list(embs)
    fig, axes = plt.subplots(2, len(keys), figsize=(5 * len(keys), 9), squeeze=False)
    for c, k in enumerate(keys):
        X = StandardScaler().fit_transform(embs[k])
        p2 = PCA(2, random_state=SEED).fit_transform(X)
        p50 = PCA(min(50, X.shape[1]), random_state=SEED).fit_transform(X)
        t2 = TSNE(n_components=2, perplexity=30, init='pca', random_state=SEED).fit_transform(p50)
        for r, (E, ttl) in enumerate(((p2, 'PCA'), (t2, 't-SNE'))):
            ax = axes[r, c]
            for i, cl in enumerate(classes):
                m = yte == i
                ax.scatter(E[m, 0], E[m, 1], s=5, c=COLORS.get(cl), label=cl, alpha=0.6)
            ax.set_title(f'{k} - {ttl} (test)', fontsize=10)
    axes[0, 0].legend(markerscale=3)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_recon(enc, dec, te, path, n=8):
    idx = np.random.RandomState(SEED).choice(len(te), n, replace=False)
    tf = T.Compose([T.Resize((128, 128)), T.ToTensor()])
    x = torch.stack([tf(Image.open(LOCAL / te.image_path[i]).convert('RGB')) for i in idx]).to(DEV)
    with torch.no_grad():
        r = dec(enc(x)).cpu()
    fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 4.4))
    for k in range(n):
        ax[0, k].imshow(x[k].cpu().permute(1, 2, 0)); ax[0, k].set_title(te.label[idx[k]], fontsize=8)
        ax[1, k].imshow(r[k].permute(1, 2, 0))
    for a in ax.ravel():
        a.axis('off')
    fig.suptitle('Autoencoder (test images): top = original, bottom = reconstruction', fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_errors(te, yte, pt, classes, path, n=12):
    bad = np.where(yte != pt)[0]
    if len(bad) == 0:
        return
    idx = np.random.RandomState(SEED).choice(bad, min(n, len(bad)), replace=False)  # random, not cherry-picked
    cols = 4; rows = (len(idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, idx):
        ax.imshow(Image.open(LOCAL / te.image_path[i]).convert('RGB'))
        ax.set_title(f'true: {classes[yte[i]]}\npred: {classes[pt[i]]}', fontsize=9, color='red')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'ResNet50 fine-tune: random errors on test ({len(bad)} errors in total)', fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


# ---------- main ----------
def main(n_classes, thr, ae_ckpt, simclr_ckpt, no_viz):
    classes, suf = get_classes(n_classes), suffix(n_classes)
    set_seed(); OUT.mkdir(parents=True, exist_ok=True)
    dfs = load_splits(classes, splits=('train', 'validation', 'test'))
    ensure_images(dfs)
    tr, va, te = dfs['train'], dfs['validation'], dfs['test']
    enc_y = lambda d: np.array([classes.index(l) for l in d.label])
    ytr, yva, yte = enc_y(tr), enc_y(va), enc_y(te)
    print('train/val/test:', len(tr), len(va), len(te), flush=True)

    P, embs, missing, val_f1 = {}, {}, [], {}   # P[name] = (val_pred or None, test_pred)

    # ResNet50 ImageNet embeddings -> KNN7 + leakage flags
    print('ResNet50 embeddings ...', flush=True)
    w = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=w); net.fc = nn.Identity(); net.eval().to(DEV)
    R = {k: extract(d, w.transforms(), net) for k, d in (('train', tr), ('validation', va), ('test', te))}
    sim = top1_sim(R['test'], R['train'])
    embs['resnet50_imagenet'] = R['test']
    variants = [('with_synth', np.ones(len(tr), bool))]
    if 'data_source' in tr.columns:
        variants.append(('without_synth', (tr.data_source == 'original').values))
    for tag, mask in variants:
        knn = KNeighborsClassifier(7, metric='cosine').fit(R['train'][mask], ytr[mask])
        P[f'resnet50_knn7_{tag}'] = (knn.predict(R['validation']), knn.predict(R['test']))
        val_f1[f'resnet50_knn7_{tag}'] = val_check(f'resnet50_knn7_{tag}', P[f'resnet50_knn7_{tag}'][0], yva,
                                                   recorded(f'knn{suf}.json', f'val_macro_f1_{tag}'))

    # ResNet50 fine-tune: predictions already saved by the notebook run
    f = HERE / 'results' / f'test_preds_resnet50{suf}.csv'
    if f.exists():
        d = pd.read_csv(f).drop_duplicates('image_path').set_index('image_path')
        if set(te.image_path) <= set(d.index):
            d = d.loc[te.image_path]
            assert (d.y_true.values == yte).all(), 'labels in the csv do not match labels.csv'
            P['resnet50_finetune'] = (None, d.y_pred.values.astype(int))
        else:
            missing.append('resnet50_finetune (csv does not cover the test images)')
    else:
        missing.append(f'resnet50_finetune ({f.name} not found)')

    # SimCLR
    print('SimCLR ...', flush=True)
    ck = find_ckpt(f'simclr_resnet18{suf}.pt', simclr_ckpt)
    if ck:
        bb = resnet18(weights=None); bb.fc = nn.Identity()
        bb.load_state_dict(torch.load(ck, map_location='cpu')); bb.eval().to(DEV)
        tf = T.Compose([T.Resize((128, 128)), T.ToTensor()])
        S = {k: extract(d, tf, bb) for k, d in (('train', tr), ('validation', va), ('test', te))}
        sc = StandardScaler().fit(S['train'])
        knn = KNeighborsClassifier(7, metric='cosine').fit(S['train'], ytr)
        lin = LogisticRegression(max_iter=3000, class_weight='balanced').fit(sc.transform(S['train']), ytr)
        P['simclr_knn7'] = (knn.predict(S['validation']), knn.predict(S['test']))
        P['simclr_linear'] = (lin.predict(sc.transform(S['validation'])), lin.predict(sc.transform(S['test'])))
        for n_, k_ in (('simclr_knn7', 'knn7'), ('simclr_linear', 'linear_probe')):
            val_f1[n_] = val_check(n_, P[n_][0], yva, recorded(f'simclr{suf}.json', k_))
        embs['simclr'] = S['test']
    else:
        missing.append('simclr (weights simclr_resnet18%s.pt not found)' % suf)

    # Autoencoder
    print('Autoencoder ...', flush=True)
    ck = find_ckpt(f'autoencoder{suf}.pt', ae_ckpt)
    enc = dec = None
    if ck:
        enc, dec = build_ae()
        st = torch.load(ck, map_location='cpu')
        enc.load_state_dict(st['encoder']); dec.load_state_dict(st['decoder'])
        enc.eval().to(DEV); dec.eval().to(DEV)
        tf = T.Compose([T.Resize((128, 128)), T.ToTensor()])
        Z = {k: extract(d, tf, enc) for k, d in (('train', tr), ('validation', va), ('test', te))}
        sc = StandardScaler().fit(Z['train'])
        Ztr, Zva, Zte = (sc.transform(Z[k]) for k in ('train', 'validation', 'test'))
        knn = KNeighborsClassifier(7).fit(Ztr, ytr)
        lin = LogisticRegression(max_iter=3000, class_weight='balanced').fit(Ztr, ytr)
        P['ae_knn7'] = (knn.predict(Zva), knn.predict(Zte))
        P['ae_linear'] = (lin.predict(Zva), lin.predict(Zte))
        for n_, k_ in (('ae_knn7', 'knn7'), ('ae_linear', 'linear_probe')):
            val_f1[n_] = val_check(n_, P[n_][0], yva, recorded(f'autoencoder{suf}.json', k_))
        embs['autoencoder'] = Z['test']
    else:
        missing.append('autoencoder (weights autoencoder%s.pt not found)' % suf)

    # scores: all test images vs leak-free subsets
    sweep = sorted({0.90, 0.95, thr, 0.99})
    out = {'classes': classes, 'seed': SEED, 'leak_thr': thr, 'similarity': 'ResNet50 ImageNet cosine, test vs train',
           'n_test': int(len(te)), 'n_test_below_thr': int((sim < thr).sum()),
           'val_macro_f1_recomputed': val_f1, 'missing': missing, 'models': {}}
    print(f'\ntest images with top-1 cosine < {thr}: {(sim < thr).sum()} / {len(te)}')
    print(f'{"model":28s} {"F1 all":>8s} {"acc all":>8s} {"F1 leak-free":>13s} {"acc leak-free":>14s}')
    for nm, (pv, pt) in P.items():
        r = {'test_all': scores(yte, pt)}
        for t in sweep:
            r[f'test_sim_below_{t:.2f}'] = scores(yte, pt, sim < t)
        r['per_class_test'] = classification_report(yte, pt, target_names=classes, output_dict=True, zero_division=0)
        out['models'][nm] = r
        a, b = r['test_all'], r[f'test_sim_below_{thr:.2f}']
        print(f'{nm:28s} {a["macro_f1"]:8.4f} {a["accuracy"]:8.4f} {b["macro_f1"]:13.4f} {b["accuracy"]:14.4f}')
    out['leak_free_class_counts'] = {c: int(((yte == i) & (sim < thr)).sum()) for i, c in enumerate(classes)}
    print('class counts in the leak-free subset:', out['leak_free_class_counts'])
    if missing:
        print('\nMISSING:', *missing, sep='\n  ')

    json.dump(out, open(OUT / f'test_eval{suf}.json', 'w'), indent=2,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    pd.DataFrame({'image_path': te.image_path, 'y_true': yte, 'top1_sim_train': sim,
                  **{n_: v[1] for n_, v in P.items()}}).to_csv(OUT / f'test_preds_all{suf}.csv', index=False)

    if not no_viz and P:
        print('\nfigures ...', flush=True)
        plot_cms(P, yte, classes, OUT / f'cm_test{suf}.png')
        if 'resnet50_finetune' in P:
            plot_errors(te, yte, P['resnet50_finetune'][1], classes, OUT / f'errors_resnet50_ft_test{suf}.png')
        if enc is not None:
            plot_recon(enc, dec, te, OUT / f'ae_reconstructions{suf}.png')
        plot_latents(embs, yte, classes, OUT / f'latents_test{suf}.png')
    print('saved to', OUT)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-classes', type=int, default=3)
    ap.add_argument('--thr', type=float, default=0.97)
    ap.add_argument('--ae-ckpt', default=None)
    ap.add_argument('--simclr-ckpt', default=None)
    ap.add_argument('--no-viz', action='store_true')
    a = ap.parse_args()
    main(a.num_classes, a.thr, a.ae_ckpt, a.simclr_ckpt, a.no_viz)
