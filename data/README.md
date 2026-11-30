# Data notes

Download the dataset ZIPs from the repository's `data-v1` release and extract them into the repository root. The release contains the image files.

- `train/` and `val/`: tomato, grape, apple; Healthy=0, Diseased=1. Original disease labels and leaf IDs are retained in `metadata/`.
- `test_pending_review/`: 107 independently collected photos of the same three crops (45 tomato, 37 grape, 25 apple), pending team review. Do not use them to train or select hyperparameters.
- `final_evaluation/` contains 48 photos from distinct iNaturalist observers, balanced by crop and visible leaf health. [Selection and licensing](final_evaluation/README.md) · [Frozen manifest](../metadata/final_evaluation.csv)
- Directories are named `0_healthy` and `1_diseased` to preserve the label order.

Training source: [PlantVillage official release](https://huggingface.co/datasets/mohanty/PlantVillage), whose data card declares CC-BY-SA-3.0. Citation: Mohanty, Hughes & Salathe (2016), DOI: [10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).

Test sources, photo credits, licenses, and label evidence are in `metadata/test_candidates.csv`. Screening was AI-assisted; apparently healthy is not expert-certified disease-free. Please review labels and possible same-plant photos before freezing the test set. Source/background differences and unseen disease types may affect results.

These downloads are for private class collaboration. Some test-photo redistribution permissions are unknown; do not make those photos public without checking. Follow each source's attribution and license requirements.
