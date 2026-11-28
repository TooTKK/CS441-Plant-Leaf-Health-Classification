# Plant Leaf Health Classification

CS 441 final project: classify **tomato, grape, and apple** leaves as Healthy (0) or Diseased (1).

| Data | Images |
|---|---:|
| Training | 18,970 |
| Validation | 4,747 |
| Independent test candidates | 107 |

## Download data

[Download both ZIP files from the dataset release](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/tag/data-v1).
Extract both into this repository folder to create `data/train/`, `data/val/`, and `data/test_pending_review/`.

Training/validation use [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), split approximately 80/20 with seed 42 and leaf grouping. Test photos were collected separately from non-ML sources; their labels still need team review.

Image lists, labels, and sources are in `metadata/`. See [data notes](data/README.md) for usage and attribution.

Model code will be added next: KNN, Logistic Regression, frozen ResNet18 features + LR, fine-tuned ResNet18, and fine-tuned ResNet18 with augmentation.

Optional data check: `python scripts/verify_dataset.py --data-root .` (install `requirements.txt` first).
