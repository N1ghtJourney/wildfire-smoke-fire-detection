# M3 - Learned representations and SSL (D-Fire-Classification)

Official M3 results of the team. Split: ready-made D-Fire-Classification
(train 12993 / val 2530 / test 2531), classes fire / smoke / neither.
Train contains AI-generated smoke images (`data_source` column of labels.csv).
Seed 42. Large files (.pt, .npz) are kept on Drive, not in Git.

## Known limitation (leakage)
A nearest-neighbour check (ResNet18 cosine >= 0.97) found that about 56% of the
validation and test images have a near-duplicate in train. Scores below are
therefore likely optimistic.

## Code (run from the project root, in Colab T4)
    python -m representation.autoencoder --num-classes 3
    python -m representation.resnet_finetune --num-classes 3   # add --no-synth for real images only
    python -m representation.ssl.simclr --num-classes 3
`common.py` holds the Drive paths and the loaders. The scripts were rebuilt
from the notebook cells used for the experiments; the numbers in `results/`
come from those notebook runs.

## Results (Macro-F1)
3 classes, validation:
| Model | Macro-F1 |
|---|---|
| ResNet50 fine-tune (with synthetic) | 0.931 |
| ResNet50 ImageNet + KNN7 | 0.909 (with synth) / 0.925 (without) |
| SimCLR ResNet18, KNN7 / linear (epoch 40 of 50) | 0.855 / 0.795 |
| Autoencoder, KNN7 / linear | 0.783 / 0.680 |

3 classes, test (evaluated once): ResNet50 fine-tune, accuracy 0.940, Macro-F1 0.922.

2 classes (fire / smoke), test (evaluated once): ResNet50 fine-tune 0.971,
SimCLR linear 0.936 / KNN7 0.932, Autoencoder linear 0.885 / KNN7 0.877.

## Files in results/
- `val_preds_*.csv`: filename, y_true, y_pred. `test_predictions_2cls.csv`: image_path, true, one column per model.
- `cm_val_resnet50_ft.png`, `cm_val_simclr_knn7.png`: order fire, smoke, neither.
  `cm_val_simclr_knn7_norm.png` (row-normalized): order neither, smoke, fire.

## CBIR (content-based image retrieval)
    python -m representation.cbir --num-classes 3
ResNet50 (ImageNet) embeddings, cosine similarity. Queries = validation, gallery = train, test not used.
A retrieved image is relevant if it has the same class as the query.

| Queries | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|
| all (2530) | 0.951 | 0.919 | 0.889 | 0.531 |
| top-1 cosine < 0.97 (1357) | 0.916 | 0.880 | 0.850 | 0.522 |

mAP is computed over the full ranking of the gallery. The threshold 0.97 is on ResNet50 embeddings
(not the ResNet18 ones of the 56% figure above). Files: `results/cbir_3cls.json`, `results/cbir_examples_3cls.png`.

## Final test evaluation and leakage analysis
    python -m representation.eval_test --num-classes 3
3 classes, test set. "Leak-free" = 1376 of 2531 test images whose top-1 cosine to train
(ResNet50 ImageNet embeddings) is below 0.97. This lowers leakage but does not guarantee its absence.

| Model | F1 all | Acc all | F1 leak-free | Acc leak-free |
|---|---|---|---|---|
| ResNet50 fine-tune | 0.922 | 0.940 | 0.916 | 0.938 |
| ResNet50 KNN7 (with synth) | 0.921 | 0.936 | 0.896 | 0.912 |
| ResNet50 KNN7 (without synth) | 0.932 | 0.940 | 0.912 | 0.919 |
| SimCLR KNN7 | 0.849 | 0.868 | 0.793 | 0.818 |
| SimCLR linear | 0.807 | 0.826 | 0.761 | 0.778 |
| Autoencoder KNN7 | 0.792 | 0.842 | 0.692 | 0.756 |
| Autoencoder linear | 0.682 | 0.712 | 0.627 | 0.658 |
