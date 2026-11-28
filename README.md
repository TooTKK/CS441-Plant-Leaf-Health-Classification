# Plant Leaf Health Classification

CS 441 Applied Machine Learning final project, Fall 2026.

Classify an RGB leaf photograph as **Healthy (0)** or **Diseased (1)**. The current primary crop groups are tomato, grape, and apple.

## Current status

Dataset preparation is available. Model training and evaluation have **not** been implemented or run yet. This repository is an initial collaboration workspace, not a completed project submission.

| Split | Images | Purpose |
|---|---:|---|
| Training | 18,970 | Fit models |
| Validation | 4,747 | Select models and hyperparameters |
| Independent test candidates | 107 | Pending team review and final freezing |

One additional strawberry photograph is kept separately as an optional unseen-crop candidate. It is not part of the 107-image primary candidate set.

## Repository contents

```text
metadata/             Image manifests, source links, labels, and provenance
reports/summary.json  Dataset counts and completed checks
scripts/verify_dataset.py
data/README.md        Instructions for obtaining the locally prepared image files
requirements.txt      Dependencies for the dataset verifier
```

Large image archives and model checkpoints are not tracked in Git. The prepared data archives must be shared separately with collaborators. No trained weights are currently available.

## Dataset verification

Download and extract the two prepared archives into the same parent directory; they merge into `leaf-health-dataset/`. Keep this dataset folder alongside the repository, or supply another path explicitly.

```bash
python -m pip install -r requirements.txt
python scripts/verify_dataset.py --data-root ../leaf-health-dataset
```

The verifier checks file existence, SHA-256 hashes, labels, and exact overlap across splits. Use `--decode` to additionally open and verify every image. It also checks shared physical-leaf IDs between training and validation. These checks do not guarantee the absence of every near-duplicate or repeated physical plant.

Directories use `0_healthy` and `1_diseased` so alphabetical class order agrees with the numeric labels. Manifest `relative_path` values are relative to the dataset root, not this repository.

## Training and validation provenance

Use the original color images from [PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), distributed through the author's recommended [Hugging Face release](https://huggingface.co/datasets/mohanty/PlantVillage).

The approximately 80/20 split uses seed 42, grouping physical leaves, exact duplicates, and detected near-duplicates before assigning groups to a split. Original disease labels and leaf IDs are retained. The three-crop subset was selected from the existing four-crop preparation after independent test collection established the available crops. Tomato spider-mite damage is excluded from the disease class.

The saved official data card declares CC-BY-SA-3.0. Cite Mohanty, Hughes & Salathe (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, DOI: [10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).

The training data is imbalanced. Any weighting, subsampling, or augmentation must be applied only to training and documented. Never choose test images or hyperparameters based on final test performance.

## Independent test provenance and limitations

Images were individually collected from non-ML botanical observations, university extension/plant pathology pages, and government agricultural pages. Source URLs, attribution, license information, label evidence, and preliminary review status are retained in `metadata/test_candidates.csv`.

**All 107 images remain candidates pending team review.** AI-assisted visual screening was used. An apparently asymptomatic leaf is not certified disease-free; research-grade botanical identification supports species identity, not health. The team must confirm captions, crop identity, primary-leaf visibility, labels, duplicates, and usage permissions before freezing the final set.

Healthy candidates predominantly come from botanical observations and plant references, while diseased candidates predominantly come from pathology pages. This source/label correlation, background variation, uncertain plant-level independence, and previously unseen disease types must be considered when interpreting results.

Photos with unknown redistribution permission must not be uploaded to a public repository merely because the original webpage is accessible. Share manifests/source links and check individual rights before distributing image files.

## Planned comparisons

1. KNN on resized pixels.
2. Logistic Regression on resized pixels.
3. Frozen pretrained ResNet18 features with Logistic Regression.
4. Fine-tuned ResNet18.
5. Fine-tuned ResNet18 with training augmentation.

These are planned experiments, not completed implementations. Record preprocessing, seeds, hyperparameters, and checkpoints; save validation results and evaluate a frozen final test set only after model selection.

## Collaboration and submission

Use branches or small commits to coordinate work. Colab may clone this repository and load separately shared data; GitHub storage does not allocate a GPU. Record the exact commit used for final experiments.

Before submission, add runnable model code, environment details, results, team contributions, acknowledgements, and accessible data instructions. The report must link to code accessible to the instructor and TA. This private repository requires explicit collaborator access.
