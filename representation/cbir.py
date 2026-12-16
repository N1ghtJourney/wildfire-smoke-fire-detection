"""representation/cbir.py - content-based image retrieval (CBIR) on D-Fire-Classification (M3).

Queries  = validation images.  Gallery = train images.  The test set is NOT used.
Embedding: ResNet50 (ImageNet weights), 2048-d, L2-normalised, cosine similarity.
A retrieved image is "relevant" when it has the same class as the query.
Metrics: Precision@k (k = 1, 5, 10) and mAP, overall and per class.
Leakage note: the train/val split contains near-duplicates, so scores are optimistic.
We also report the metrics on queries whose best match in train has a cosine
similarity below --leak-thr (this threshold is on THESE embeddings, not on the
ResNet18 ones used elsewhere in the project).

Run from the project root (Colab):
    python -m representation.cbir --num-classes 3
"""
import sys, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

KS = (1, 5, 10)


class ImgDS(Dataset):
    def __init__(self, df, t): self.df, self.t = df, t
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        return self.t(Image.open(LOCAL / self.df.image_path[i]).convert('RGB'))


@torch.no_grad()
def embed(df, net, tf, device):
    dl = DataLoader(ImgDS(df, tf), 64, num_workers=2)
    out = [torch.nn.functional.normalize(net(x.to(device)).float(), dim=1).cpu() for x in dl]
    return torch.cat(out)


def retrieval_metrics(Q, G, ql, gl, device='cpu', chunk=256):
    """Q, G: L2-normalised embeddings (torch). ql, gl: label arrays.
    Returns per-query dict: p@k for each k, ap, and top-1 cosine similarity."""
    classes = sorted(set(ql.tolist()))
    cid = {c: i for i, c in enumerate(classes)}
    qy = torch.tensor([cid[c] for c in ql]); gy = torch.tensor([cid[c] for c in gl]).to(device)
    G = G.to(device)
    res = {f'p@{k}': [] for k in KS}; res['ap'] = []; res['top1_sim'] = []
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk].to(device)
        sim = q @ G.T
        order = sim.argsort(dim=1, descending=True)
        rel = (gy[order] == qy[s:s + chunk].to(device)[:, None]).float()
        for k in KS:
            res[f'p@{k}'] += rel[:, :k].mean(1).cpu().tolist()
        cum = rel.cumsum(1)
        prec = cum / torch.arange(1, rel.shape[1] + 1, device=device)
        res['ap'] += ((prec * rel).sum(1) / rel.sum(1).clamp(min=1)).cpu().tolist()
        res['top1_sim'] += sim.max(1).values.cpu().tolist()
    return {k: np.array(v) for k, v in res.items()}


def summarize(res, mask=None):
    m = np.ones(len(res['ap']), bool) if mask is None else mask
    out = {k: float(res[k][m].mean()) for k in res if k != 'top1_sim'}
    out['n_queries'] = int(m.sum())
    return out


def plot_examples(dq, dg, Q, G, device, path, n_show=5):
    classes = sorted(dq.label.unique())
    rng = np.random.RandomState(SEED)
    fig, axes = plt.subplots(len(classes), n_show + 1, figsize=(2.2 * (n_show + 1), 2.4 * len(classes)))
    for r, c in enumerate(classes):
        qi = int(rng.choice(np.where(dq.label.values == c)[0]))
        top = (Q[qi:qi + 1] @ G.T).squeeze(0).argsort(descending=True)[:n_show].tolist()
        axes[r, 0].imshow(Image.open(LOCAL / dq.image_path[qi]).convert('RGB'))
        axes[r, 0].set_title(f'query: {c}', fontsize=8)
        for j, gi in enumerate(top):
            ok = dg.label[gi] == c
            axes[r, j + 1].imshow(Image.open(LOCAL / dg.image_path[gi]).convert('RGB'))
            axes[r, j + 1].set_title(dg.label[gi], fontsize=8, color='green' if ok else 'red')
    for a in axes.ravel(): a.axis('off')
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def main(n_classes, leak_thr):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, suf = get_classes(n_classes), suffix(n_classes)
    set_seed(); OUT.mkdir(parents=True, exist_ok=True)
    dfs = load_splits(classes); copy_images(dfs)
    dg, dq = dfs['train'], dfs['validation']

    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=weights); net.fc = torch.nn.Identity(); net.eval().to(device)
    G = embed(dg, net, weights.transforms(), device)
    Q = embed(dq, net, weights.transforms(), device)

    res = retrieval_metrics(Q, G, dq.label.values, dg.label.values, device)
    out = {'model': 'resnet50_imagenet_v2', 'similarity': 'cosine', 'queries': 'validation',
           'gallery': 'train', 'classes': classes, 'seed': SEED, 'leak_thr': leak_thr,
           'all_queries': summarize(res),
           'queries_below_leak_thr': summarize(res, res['top1_sim'] < leak_thr),
           'per_class': {c: summarize(res, dq.label.values == c) for c in classes}}
    print(json.dumps(out, indent=2))
    json.dump(out, open(OUT / f'cbir{suf}.json', 'w'), indent=2)
    plot_examples(dq, dg, Q, G, device, OUT / f'cbir_examples{suf}.png')
    print('saved to', OUT)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-classes', type=int, default=3)
    ap.add_argument('--leak-thr', type=float, default=0.97)
    a = ap.parse_args()
    main(a.num_classes, a.leak_thr)