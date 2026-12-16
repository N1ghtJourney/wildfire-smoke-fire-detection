import sys, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet18
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from common import *

aug = T.Compose([T.RandomResizedCrop(128, scale=(0.4, 1.0), antialias=True),
                 T.RandomHorizontalFlip(),
                 T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                 T.RandomGrayscale(p=0.2)])

class TwoViews(Dataset):
    def __init__(self, I): self.I = I
    def __len__(self): return len(self.I)
    def __getitem__(self, i): return aug(self.I[i]), aug(self.I[i])

def nt_xent(z1, z2, temp=0.5):
    z = nn.functional.normalize(torch.cat([z1, z2]).float(), dim=1)
    sim = z @ z.T / temp
    sim.fill_diagonal_(-1e9)
    n = len(z1)
    target = torch.cat([torch.arange(n, 2*n), torch.arange(0, n)]).to(z.device)
    return nn.functional.cross_entropy(sim, target)

def main(n_classes, epochs=50):
    device = 'cuda'
    classes, suf = get_classes(n_classes), suffix(n_classes)
    set_seed()
    dfs = load_splits(classes); copy_images(dfs)
    Itr, Iva = load_tensor(dfs['train']), load_tensor(dfs['validation'])
    ytr, yva = dfs['train'].label.values, dfs['validation'].label.values

    dl = DataLoader(TwoViews(Itr), 256, shuffle=True, num_workers=2, drop_last=True)
    backbone = resnet18(weights=None); backbone.fc = nn.Identity()
    head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
    backbone.to(device); head.to(device)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    for epoch in range(epochs):
        backbone.train(); head.train(); total = 0
        for a, b in dl:
            with torch.amp.autocast('cuda'):
                z = head(backbone(torch.cat([a, b]).to(device)))
            loss = nt_xent(*z.chunk(2))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item()
        sch.step()
        print(f"epoch {epoch+1}  loss = {total/len(dl):.4f}")
        if (epoch + 1) % 10 == 0:
            torch.save(backbone.state_dict(), OUT / f'simclr_resnet18{suf}.pt')

    backbone.eval()
    @torch.no_grad()
    def embed(I): return torch.cat([backbone(b.to(device)).cpu() for b in I.split(128)]).numpy()
    Ftr, Fva = embed(Itr), embed(Iva)
    np.savez(OUT / f'simclr_features{suf}.npz', Ftr=Ftr, Fva=Fva, ytr=ytr, yva=yva)

    sc = StandardScaler(); Str, Sva = sc.fit_transform(Ftr), sc.transform(Fva)
    res = {}
    for name, clf, a, b in [('knn7', KNeighborsClassifier(7, metric='cosine'), Ftr, Fva),
                            ('linear_probe', LogisticRegression(max_iter=3000, class_weight='balanced'), Str, Sva)]:
        p = clf.fit(a, ytr).predict(b)
        res[name] = f1_score(yva, p, average='macro')
        print("\n", name); print(classification_report(yva, p, digits=4))
        print(confusion_matrix(yva, p, labels=classes))
    json.dump({'model': 'simclr_resnet18', 'classes': classes, 'epochs': epochs, 'batch': 256,
               'temp': 0.5, 'seed': SEED, **res}, open(OUT / f'simclr{suf}.json', 'w'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--num-classes', type=int, default=3)
    main(ap.parse_args().num_classes)
