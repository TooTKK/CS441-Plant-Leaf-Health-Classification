# Plant Leaf Health Classification

CS 441 final project: classify **tomato, grape, and apple** leaves as Healthy (0) or Diseased (1).

| Data | Images |
|---|---:|
| Training | 18,970 |
| Validation | 4,747 |
| Independent test candidates | 107 |
| Final evaluation | 48 |

## Download data

[Download the ZIP files from the dataset release](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/tag/data-v1).
Extract them at the repository root. The [final evaluation ZIP](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/download/data-v1/leaf_final_evaluation_v1.zip) contains the 48 images, their frozen manifest and photo credits.

Training and validation use PlantVillage, split approximately 80/20 with seed 42 and leaf grouping. The 107 original test candidates are pending review. The final evaluation uses eight apparently healthy and eight diseased photos per crop from individual iNaturalist observations. [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) · [Final evaluation methods](data/final_evaluation/README.md)

Image lists, labels, and sources are in `metadata/`. See [data notes](data/README.md) for usage and attribution.

## ResNet18 baseline

The validation-selected checkpoint classified 4,742 of 4,747 validation photos correctly (99.89%). On the independent final set it classified all 48 photos as diseased, giving 24 correct predictions (50%). [Per-image predictions](runs/resnet18/final_evaluation/predictions.csv) · [Final metrics](runs/resnet18/final_evaluation/metrics.json) · [Background and leaf-size controls](runs/domain_shift/final_evaluation/summary.json)

Save the evaluated checkpoint as `runs/resnet18/best.pt` and score the frozen set with `python scripts/evaluate_resnet18.py --split final_evaluation --device cpu`. To score the 107 original candidates, use `--split test_candidates`. To train the baseline, run `python scripts/train_resnet18.py`. [Download the evaluated ResNet18 checkpoint](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/download/data-v1/resnet18_epoch6_ace9080c.pt)

Optional data check: `python scripts/verify_dataset.py --data-root .` (install `requirements.txt` first).
