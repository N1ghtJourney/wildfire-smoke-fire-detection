# M3 - Representation learning (split_v1, 3 classes)

Data: D-Fire with `data/split/split_v1.csv`. Classes: none / smoke / fire.
Images labelled `both` (fire and smoke together) are excluded.

| Split | none | smoke | fire | total |
|---|---|---|---|---|
| train | 7028 | 4190 | 831 | 12049 |
| val | 1405 | 838 | 166 | 2409 |
| test | 1405 | 839 | 167 | 2411 |

`leak_free` (1489 test images): nearest train image has cosine < 0.95. Leakage is reduced, not removed.

## Run (from the project root, GPU)
    python -m representation.train_autoencoder --keep_labels 0 1 2 --tag _3c --balanced --epochs 8 --batch_size 128 --patience 3
    python -m representation.linear_probe --encoder ae
    python -m representation.linear_probe --encoder imagenet
    python -m representation.ssl.byol_finetune --init random --epochs 0
    python -m representation.ssl.byol_finetune --init imagenet --epochs 8 --bs 128 --workers 2
    python -m representation.resnet_finetune --epochs 8 --freeze_epochs 2 --bs 128 --workers 2
    python -m representation.cbir
    python -m representation.bootstrap_ci
    python -m representation.bootstrap_ci --leak_free

The class list is set in `preds_io.py` (`KEEP`, `TAG`). Some older docstrings still say "2 classes".

## Test results
| Model | Accuracy | Macro-F1 (95% CI) | Macro-F1 leak-free |
|---|---|---|---|
| ResNet18 fine-tune | 0.764 | 0.786 (0.768-0.802) | 0.836 |
| ResNet18 ImageNet frozen + LogReg | 0.708 | 0.721 (0.700-0.742) | 0.747 |
| BYOL (ImageNet init) + LogReg | 0.632 | 0.675 (0.653-0.695) | 0.742 |
| Random-init ResNet18 + LogReg | 0.619 | 0.604 (0.579-0.626) | 0.601 |
| Autoencoder + LogReg | 0.621 | 0.599 (0.573-0.622) | 0.586 |

On the full test set, the autoencoder is not distinguishable from the random-init reference
(paired bootstrap), and BYOL is below the frozen ImageNet ResNet18. On the leak-free subset,
the difference between BYOL and the frozen ResNet18 is within noise.

Three further fine-tuning runs (`resnet_finetune_3c_s1..s3`) give test Macro-F1 0.789, 0.803, 0.767.

## CBIR (queries = test, index = train)
See `results/cbir_3c.csv` (P@1/5/10 and mAP for AE, ImageNet and random-init embeddings).

## Extra experiment: frozen DINOv2 ViT-S/14
    python -m representation.vit_probe

| Model (frozen + LogReg) | Val Macro-F1 | Test Macro-F1 | Test leak-free |
|---|---|---|---|
| ResNet18 ImageNet | 0.763 | 0.721 | 0.747 |
| DINOv2 ViT-S/14 | 0.836 | 0.689 | 0.770 |

DINOv2 is higher on val and leak-free, but lower on the full test set.
The fine-tuned ResNet18 remains the best model (0.845 / 0.786 / 0.836).