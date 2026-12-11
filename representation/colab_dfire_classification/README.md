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
