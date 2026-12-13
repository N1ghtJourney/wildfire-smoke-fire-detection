import os, random, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms as T

SEED = 42
ROOT = Path('/content/drive/MyDrive/D-Fire')
SRC = ROOT / 'D-Fire-Classification'
LOCAL = Path('/content/data')
OUT = Path(os.environ.get('M3_OUT', '/content/drive/MyDrive/M3_results_colab'))

def get_classes(n): return ['fire', 'smoke'] if n == 2 else ['fire', 'smoke', 'neither']
def suffix(n): return '' if n == 2 else '_3cls'

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def load_splits(classes, splits=('train', 'validation')):
    # test is NOT loaded by default
    dfs = {}
    for s in splits:
        df = pd.read_csv(SRC / s / 'labels.csv')
        dfs[s] = df[df.label.isin(classes)].reset_index(drop=True)
    return dfs

def _copy_one(rel):
    dst = LOCAL / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC / rel, dst)

def copy_images(dfs):
    for df in dfs.values():
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(_copy_one, df.image_path))

def load_tensor(df, size=128):
    t = T.Compose([T.Resize((size, size)), T.ToTensor()])
    return torch.stack([t(Image.open(LOCAL / p).convert('RGB')) for p in df.image_path])
