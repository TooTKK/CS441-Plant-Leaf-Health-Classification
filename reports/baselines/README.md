# Baseline experiments

All three baselines were fitted on 18,970 PlantVillage training images. We chose the settings by macro F1 on 4,747 validation images. The raw-pixel models use 32 × 32 RGB images. The frozen ImageNet ResNet18 extracts 512 features from 192 × 192 images. The selected settings were five neighbors for KNN and C = 0.1 for both logistic regression models.

| Model | PlantVillage validation accuracy | Original 48-photo test | Simple-background panel |
| --- | ---: | ---: | ---: |
| Raw-pixel KNN | 90.77% | 25/48 (52.08%) | 36/60 (60.00%) |
| Raw-pixel logistic regression | 83.40% | 22/48 (45.83%) | 33/60 (55.00%) |
| Frozen ResNet18 features + logistic regression | 98.31% | 24/48 (50.00%) | 42/60 (70.00%) |
| Fine-tuned ResNet18 with augmentation | 99.89% | 24/48 (50.00%) | 50/60 (83.33%) |

The 60-photo simple-background panel has ten apparently healthy and ten visibly diseased photos for each crop. Twenty-four of the healthy labels are provisional visual judgments. Some images come from the same source figure. We assembled this exploratory panel after reviewing the original test results and used the saved models with their original decision thresholds. The two panels differ in image sources, disease mix and framing, so the score difference cannot isolate the effect of background. The simple-background panel and the 60-photo Wikimedia cross-source check in the project README are distinct evaluations.

[Validation metrics](validation.csv) · [Original test metrics](final_evaluation.csv) · [Supplementary metrics](simple_background.csv)

From the repository root, install `requirements.txt` and extract the original dataset release archives. To train the three baselines and score the selected models:

```sh
python scripts/train_baselines.py
python scripts/train_baselines.py --evaluate-only final_evaluation
```

If you have the team's local simple-background archive, extract it so its manifest is at `data/simple_background_test_v2/candidates.csv`. Score the same three saved models with `python scripts/train_baselines.py --evaluate-only simple_background_test_v2`. The augmentation model result in the table uses the team's original epoch-six ResNet18 checkpoint and its documented preprocessing.
