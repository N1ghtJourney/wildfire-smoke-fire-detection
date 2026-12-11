import sys, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import torch
from torch import nn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from common import *

def down(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
def up(i, o):   return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

def main(n_classes, epochs=30):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, suf = get_classes(n_classes), suffix(n_classes)
    set_seed()
    dfs = load_splits(classes); copy_images(dfs)
    Itr, Iva = load_tensor(dfs['train']), load_tensor(dfs['validation'])
    ytr, yva = dfs['train'].label.values, dfs['validation'].label.values

    enc = nn.Sequential(down(3,32), down(32,64), down(64,128), down(128,256), down(256,256),
                        nn.Flatten(), nn.Linear(256*4*4, 256)).to(device)
    dec = nn.Sequential(nn.Linear(256, 256*4*4), nn.Unflatten(1, (256,4,4)),
                        up(256,256), up(256,128), up(128,64), up(64,32),
                        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)

    for epoch in range(epochs):
        enc.train(); dec.train(); total = 0
        for idx in torch.randperm(len(Itr)).split(64):
            x = Itr[idx].to(device)
            loss = nn.functional.mse_loss(dec(enc(x)), x)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch+1}  mse = {total/len(Itr):.4f}")

    enc.eval(); dec.eval()
    torch.save({'encoder': enc.state_dict(), 'decoder': dec.state_dict()}, OUT / f'autoencoder{suf}.pt')

    @torch.no_grad()
    def encode(I): return torch.cat([enc(b.to(device)).cpu() for b in I.split(128)]).numpy()

    sc = StandardScaler()
    Ztr = sc.fit_transform(encode(Itr)); Zva = sc.transform(encode(Iva))
    res = {}
    for name, clf in [('knn7', KNeighborsClassifier(7)),
                      ('linear_probe', LogisticRegression(max_iter=3000, class_weight='balanced'))]:
        p = clf.fit(Ztr, ytr).predict(Zva)
        res[name] = f1_score(yva, p, average='macro')
        print("\n", name); print(classification_report(yva, p, digits=4))
        print(confusion_matrix(yva, p, labels=classes))
    json.dump({'model': 'conv_autoencoder', 'classes': classes, 'latent': 256,
               'epochs': epochs, 'seed': SEED, **res}, open(OUT / f'autoencoder{suf}.json', 'w'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--num-classes', type=int, default=3)
    main(ap.parse_args().num_classes)
