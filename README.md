# Wildfire Smoke and Fire Detection from Surveillance Images

Master 2 I2A, RFVI. Dataset: D-Fire (GAIA, Brazil).
Pipeline: HOG/SVM baseline → Autoencoder/ResNet/SSL → Stacking/Boosting.

## Project structure
| Folder | Content |
|---|---|
| `data/` | download, preprocessing, augmentation, split and leakage analysis |
| `utils/` | shared helpers (seeding, logging, split loading, prediction format) |
| `baseline/` | HOG + SVM baseline, stacking/boosting ensembles |
| `representation/` | autoencoder, ResNet fine-tuning, SSL pretraining |
| `evaluation/` | metrics, confusion matrices, PCA, error analysis |
| `demo/` | demo application and pipeline script |
| `report/` | report, figures, bibliography |
| `configs/` | `config.yaml` (seed, paths, hyperparameters) |
| `notebooks/` | exploration only |

## Setup
    pip install -r requirements.txt
Run every script from the project root (`python data/split.py`).

## Dataset
D-Fire: 21,527 images with YOLO bounding boxes (class 0 = smoke, 1 = fire).
Source: https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
License: see the official repository (secondary sources report CC0 1.0).
The data is NOT in this repo. Download it and place it at:

    data/raw/dfire/{train,val,test}/{images,labels}/  and  data/raw/dfire/data.yaml

### Citation
Venâncio, P.V.A.B., Lisboa, A.C., Barbosa, A.V.: An automatic fire detection
system based on deep convolutional neural networks for low-power,
resource-constrained devices. Neural Computing and Applications (see the
official repository for the exact reference).

### Image-level labels
Derived from the YOLO files: `label = has_smoke + 2*has_fire`
(0 none, 1 smoke, 2 fire only, 3 both). Counts: 9,838 / 5,867 / 1,164 / 4,658
(imbalance about 8:1, use class weights and per-class recall).
Detection is out of scope: we do image-level classification.

## Split (use `data/split/split_v1.csv`)
The official D-Fire split leaks: 35.8% of its test images have a near-identical
image (ResNet18 cosine >= 0.99) in train, and 60.3% have one at >= 0.95.
v1 groups near-duplicates (cosine >= 0.97) and re-splits by group, stratified
(seed 42): train 71.4% / val 14.3% / test 14.3%. Residual leakage at >= 0.97 is 0%;
35.2% of test still has a train neighbour at 0.95-0.97, so the `leak_free`
column (nearest-train cosine < 0.95) marks a stricter subset.

Columns: image_id, filepath, has_fire, has_smoke, label, group_id, split,
official_split, nn_train_cos, leak_free.
`split.csv` (v0, official split) is kept only for history. Do not use it.

Report results on: official test, v1 test, and v1 test with `leak_free`.

## Shared code
- `utils/io.py`: `load_split`, `save_predictions` (common prediction format for all models)
- `utils/logging.py`: `set_seed`, `log_run`
- `data/preprocess.py`: 128x128 arrays, ResNet transform, `fit_scaler` (train only)
- `data/augment.py`: `train_transform` (train only), `eval_transform`

## Reproduce the split (optional, not needed to use it)
`data/split/split_v1.csv` is already provided. Do not regenerate it for your
experiments. To audit how it was built (the embedding step takes about 2 hours on CPU):

    python data/leakage_embed.py     # ResNet18 embeddings, cached
    python data/build_v1.py          # rewrites data/split/split_v1.csv
