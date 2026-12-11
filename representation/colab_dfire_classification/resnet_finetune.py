import sys, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from common import *

class LabelDS(Dataset):
    def __init__(self, df, t, classes): self.df, self.t, self.classes = df, t, classes
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        img = Image.open(LOCAL / self.df.image_path[i]).convert('RGB')
        return self.t(img), self.classes.index(self.df.label[i])

def run_ft(n_classes, use_synth=True, epochs=5):
    device = 'cuda'
    classes, suf = get_classes(n_classes), suffix(n_classes)
    tag = 'with_synth' if use_synth else 'real_only'
    dfs = load_splits(classes); copy_images(dfs)
    train_df = dfs['train']
    if not use_synth:
        # TODO: check the real column name in labels.csv that marks synthetic images
        assert 'data_source' in train_df.columns, "adapt this filter to the labels.csv column"
        train_df = train_df[train_df.data_source == 'original']
    train_df = train_df.reset_index(drop=True)

    weights = ResNet50_Weights.IMAGENET1K_V2
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(mean, std)])
    val_dl = DataLoader(LabelDS(dfs['validation'], weights.transforms(), classes), 64, num_workers=2)

    set_seed()
    dl = DataLoader(LabelDS(train_df, train_tf, classes), 32, shuffle=True, num_workers=2)
    net = resnet50(weights=weights); net.fc = nn.Linear(2048, len(classes)); net.to(device)
    n = train_df.label.value_counts()
    w = torch.tensor([len(train_df) / (len(classes) * n[c]) for c in classes],
                     dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    best, best_P, best_G = 0, None, None
    for epoch in range(epochs):
        net.train()
        for x, t in dl:
            x, t = x.to(device), t.to(device)
            opt.zero_grad()
            with torch.amp.autocast('cuda'):
                loss = loss_fn(net(x), t)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        net.eval(); P_, G_ = [], []
        with torch.no_grad():
            for x, t in val_dl:
                P_ += net(x.to(device)).argmax(1).cpu().tolist(); G_ += t.tolist()
        f1 = f1_score(G_, P_, average='macro')
        print(f"[{tag}] epoch {epoch+1}  val macro-F1 = {f1:.4f}")
        if f1 > best:   # model selection on validation only
            best, best_P, best_G = f1, P_.copy(), G_
            torch.save(net.state_dict(), OUT / f'resnet50_ft{suf}_{tag}.pt')
    print(classification_report(best_G, best_P, target_names=classes, digits=4))
    print(confusion_matrix(best_G, best_P))
    json.dump({'model': 'resnet50_ft', 'classes': classes, 'tag': tag, 'seed': SEED, 'lr': 1e-4,
               'batch': 32, 'epochs': epochs, 'val_macro_f1': best}, open(OUT / f'ft{suf}_{tag}.json', 'w'))
    return best

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-classes', type=int, default=3)
    ap.add_argument('--no-synth', action='store_true')
    a = ap.parse_args()
    run_ft(a.num_classes, use_synth=not a.no_synth)
