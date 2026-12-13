# LeafCheck data access

## Independent validation and test

The [current evaluation](../reports/independent/README.md) uses individual iNaturalist observations. The [validation manifest](../metadata/independent_validation.csv) and [test manifest](../metadata/independent_test.csv) contain each photo URL, source page, attribution, license, label, visual evidence and SHA-256 digest. The authors retain their rights. Follow each license, including noncommercial and attribution conditions. The earlier Drive archives below cover a different collection.

Run these commands from the repository root using Python 3.9 or newer. The first two commands work offline without weights or images. The third fetches the 120 original iNaturalist large JPEG derivatives, about 63 MiB. It preserves existing files and rejects changed content. The last command checks all local image files offline.

```sh
python3 scripts/independent_data.py --prior
python3 scripts/independent_eval.py verify
python3 scripts/independent_data.py --download
python3 scripts/independent_data.py --images
```

If a source disappears or changes, use the matching archived photo from the team. Keep the paths in the manifests. A replacement photo would change the frozen evaluation.

## Earlier Google Drive archives

[Open the CS 441 project data folder in Google Drive](https://drive.google.com/drive/folders/1tCWw_wMxbjxaC0nQIFvWzw1aCZi9MZT7)

## Request or grant access

- **Students and graders** — Sign in with the Google account you intend to use. Open the folder link above. If access is restricted, select **Request access** and mention your CS 441 team or grading role. After approval, reopen the link with the same account. Access to GitHub and Google Drive is managed separately.
- **Folder owner** — In Google Drive, select **LeafCheck - CS 441 Project Data** and choose **Share**. Add the teammate or grader's Google email, choose **Viewer**, and confirm. For an existing request, grant the same role. Keep general access **Restricted** and share the project folder only. This gives the recipient access to all the files inside it. [Google Drive sharing guide](https://support.google.com/drive/answer/7166529?hl=en)
- **Before submission** — Give each reviewer access in advance when you have their account. Ask a teammate with Viewer access to open the folder and download the small records ZIP. A folder link alone does not grant access.

## Choose your downloads

For the **original 48-photo evaluation**, use the first row alone. To **recompute all five models' statistics**, use the records ZIP alone. To **train the original baselines**, download all four PlantVillage training parts and the validation ZIP. Add the first row to evaluate them on the 48 photos.

| Google Drive download | Contents | Purpose |
|---|---|---|
| [`leaf_final_evaluation_v1.zip`](https://drive.google.com/file/d/1gRXYAy0Gcav1WeuIIdDJAud5xZJWV_mC/view?usp=drivesdk) | 48 photos, original labels, credits and sampling notes | Original evaluation with eight photos per crop and health class |
| [`leaf_evaluation_records.zip`](https://drive.google.com/file/d/1qGFR9n4zYvH8J3IcrlVNjKv-iKcQ_ntO/view?usp=drivesdk) | 368 first-view scores per model, source records, annotations and paired decisions | Recalculate results without model weights or photos |
| [`leaf_additional_evaluation.zip`](https://drive.google.com/file/d/1GGC93girDErORkS0f3txdlHqr0K9uQGb/view?usp=drivesdk) | 36 field, 70 photo health, 60 Wikimedia and 66 genus transfer photos | Four additional evaluations with 232 photos |
| [`leaf_pairs_fresh.zip`](https://drive.google.com/file/d/1u_hA7VxK2C8QacyXck_UA3YuQTCR5KU5/view?usp=drivesdk) | 52 observations, 104 photos | Newly paired observations |
| [`leaf_pairs_historical.zip`](https://drive.google.com/file/d/15xu9fdkqpFIZ0WSa3t4SWoY5D3y7KPdF/view?usp=drivesdk) | 95 observations, 190 photos | Earlier observations with an additional view |
| [`leaf_development_fit.zip`](https://drive.google.com/file/d/1uge-X1-ogQ3KZLa94e8MwklXb4VBW43i/view?usp=drivesdk) and [`leaf_development_select.zip`](https://drive.google.com/file/d/1lAzbIUkXFM2nG7rHkewUhhsLFxRmdGHe/view?usp=drivesdk) | 166 fit and 62 selection photos | Development supplement from individual iNaturalist observations |
| PlantVillage training [1](https://drive.google.com/file/d/15OPCF8ep6wGgbiQ01Cs_V5L5vxlRsuA2/view?usp=drivesdk) · [2](https://drive.google.com/file/d/1_wtOnAL7-NQxHap_QSocstF-Iy9eJQOu/view?usp=drivesdk) · [3](https://drive.google.com/file/d/1I4i26PLxJGxmmx_N8KZXmZMOd9gPTswL/view?usp=drivesdk) · [4](https://drive.google.com/file/d/1djnbUvl0ZCwKKVbA2RTuXdM5BNbEf-G3/view?usp=drivesdk) | 18,970 photos across four ZIPs | Baseline training |
| [`leaf_plantvillage_val.zip`](https://drive.google.com/file/d/18oXvi2-pbs9ZKJUhUtR35oJHwRc7VOZT/view?usp=drivesdk) | 4,747 photos | Baseline validation |

All 12 archives together are about 739 MB. The four `leaf_plantvillage_train_*.zip` files each contain a different set of photos and a copy of the full training manifest. Download both paired archives to reconstruct all 147 observations or both development archives for the full supplement.

## Restore and verify

1. Download the individual ZIPs you need to the same directory. Keep their original names. If Drive wraps a multiple-file download in an outer ZIP, unpack that wrapper first.
2. From the repository root, replace `/path/to/downloads` with that directory. The following commands use the Python standard library. The first command is optional and performs verification only.

```sh
python scripts/restore_drive_data.py /path/to/downloads --verify-only
python scripts/restore_drive_data.py /path/to/downloads
```

The [restore script](../scripts/restore_drive_data.py) checks the selected archives against [SHA-256 digests](../metadata/drive_sha256.txt). It restores paths under `data/`, `metadata/` and `runs/`, keeps identical files, and stops on conflicting local files. You can also extract each ZIP manually at the repository root. For example, the original images belong under `data/final_evaluation/`. The CSV column `relative_path` is relative to the repository root.

### Recompute the comparison from saved scores

After restoring `leaf_evaluation_records.zip`, run the following commands in a compatible Python environment.

```sh
python -m pip install -r requirements.txt
python scripts/compare_leaf_models.py --from-scores runs/detail_review/comparison/all_scores.csv --output runs/recomputed
```

The output in `runs/recomputed/comparisons.json` includes counts, accuracy, macro F1, intervals and paired tests. Compare it with `runs/detail_review/comparison/comparisons.json`. See the [experiment notes](../DETAIL_REVIEW.md) for methods and limitations. Running fresh inference or the model integrity checks in `evaluate_spot_check.py` requires separate checkpoints and model configuration files.

## Reading the evaluation data

- The [original 48 photos](final_evaluation/README.md) came from 48 separate iNaturalist observer accounts. The project defined the sampling rules and binary labels. A label of 0 means apparently healthy, and 1 means visibly diseased. Review was AI-assisted. No laboratory confirmation was performed.
- The first 332 cases consist of 48 original photos, 232 additional photos and 52 new first views. The two paired ZIPs include 95 first photos already in those earlier panels. The 147 second views bring the total to 479 distinct evaluation photos. Count each observation once and use second views for the retake analysis.
- The 368-case retrospective analysis adds 36 university article checks to those 332 cases. The records ZIP includes source pages, labels and hashes in `runs/tomato_crosscheck/check_only.csv`. Use `runs/tomato_crosscheck/evaluation_inventory.csv` for the first 332 cases. The 36 article images are omitted because redistribution permission was not established.
- The [107 earlier candidates](../metadata/test_candidates.csv) are pending review and their photos are excluded from Drive. The separate [simple-background evaluation](../reports/baselines/README.md) uses a team archive outside this folder. It is distinct from the 60-photo Wikimedia panel.

## Sources and reuse

Keep each photo with its original attribution, source page and license from the corresponding [manifest](../metadata/). Some iNaturalist photos have noncommercial terms. Use the shared folder for noncommercial coursework and check the individual terms before redistributing any images. The [original evaluation notes](final_evaluation/README.md#files-and-photo-permissions) describe the v1 licenses.

The baseline training and validation photos come from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), recorded as CC BY-SA 3.0. See [Mohanty, Hughes and Salathé (2016)](https://doi.org/10.3389/fpls.2016.01419). For later model development, obtain [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) and [PlantWild v2](https://huggingface.co/datasets/uqtwei2/PlantWild/blob/main/plantwild_v2.zip) separately using the [training instructions](../README.md#photo-model-development).
