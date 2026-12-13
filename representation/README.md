# Colab experiments on D-Fire-Classification (NOT split_v1)

These results use the ready-made D-Fire-Classification split
(train 12993 / val 2530 / test 2531 with 3 classes, AI-generated smoke images included in train).
A nearest-neighbour check (ResNet18 cosine >= 0.97) found that ~56% of its
validation and test images have a near-duplicate in train, versus 0% in split_v1.
Numbers here are likely optimistic and must not be compared with split_v1 results.

Models: ResNet50 fine-tune, SimCLR ResNet18 (3 classes: epoch 40 of 50, Colab session interrupted),
Autoencoder. Single seed (42). 3-class results: validation only, test not evaluated.
Large files (.pt, .npz) are kept on Drive, not in Git.

2-class (fire/smoke) models were evaluated once on this split's test set
(test_results_2cls.json, test_predictions_2cls.csv); these test numbers are also
subject to the near-duplicate caveat above.

## Code
common.py (paths, SEED=42, loaders), autoencoder.py, resnet_finetune.py, simclr.py.
Run in Colab (T4): python autoencoder.py --num-classes 3 (same for the others).
These scripts were reconstructed from the notebook cells used for the experiments;
they were not re-run end-to-end as scripts. The numbers in results/ come from the notebook runs.
ResNet50 + KNN baseline and the validation-prediction cells are not included as scripts.
The --no-synth option needs the column of labels.csv that marks synthetic images (to be checked).

## Notes on results/
- val_preds_*.csv columns: filename, y_true, y_pred. test_predictions_2cls.csv columns: image_path, true, one column per model.
- cm_val_resnet50_ft.png and cm_val_simclr_knn7.png use the order fire, smoke, neither;
  cm_val_simclr_knn7_norm.png (row-normalized) uses the order neither, smoke, fire.
