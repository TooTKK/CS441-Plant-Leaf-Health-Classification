# Plant Leaf Health Classification

**[Final technical report](reports/final/README.md)** · [One-page PDF](reports/final/LeafCheck.pdf) · [Android retake walkthrough](reports/final/README.md#leafcheck-on-android) · [Evaluation records](reports/independent/README.md)

This CS 441 project screens **tomato, grape, and apple** photos for visible leaf symptoms. A negative result means the leaves appear healthy in this view. The app cannot confirm a diagnosis.

## Independent validation and final test

The [current evaluation](reports/independent/README.md) uses 120 individual iNaturalist observations from 120 accounts. We defined the task and the labels, matched framing within each crop and locked two balanced sets before scoring. The eight fixed pipelines share [60 validation photos](metadata/independent_validation.csv). The Android context model scored **44/60 (73.3%)** on validation. No difference against a baseline reached significance after correcting for seven comparisons.

Only the previously fixed Android model ran on the [60 final test photos](metadata/independent_test.csv). It scored **49/60 (81.7%)** with all first views counted and detected 21 of 30 photos with visible symptoms. AI-assisted visual labels have no expert confirmation. The [data guide](data/README.md#independent-validation-and-test) explains how to retrieve the photos and verify the scores.

## Earlier data releases

The [supplementary comparison](reports/final/README.md#5-supplementary-comparison-on-60-simple-background-photos) uses only the team's 60 simple-background photos. The app scored **54/60 (90.00%)** and 53/59 (89.83%) after excluding one known training overlap. The earlier iNaturalist cases are excluded. This comparison stays separate from both independent splits.

**Project data** · [Google Drive folder](https://drive.google.com/drive/folders/1tCWw_wMxbjxaC0nQIFvWzw1aCZi9MZT7) · [Request access, share with a grader and restore the data](data/README.md)

The Drive archives cover earlier work, including the [original 48 photos](https://drive.google.com/file/d/1gRXYAy0Gcav1WeuIIdDJAud5xZJWV_mC/view?usp=drivesdk) and [retrospective scores and source records](https://drive.google.com/file/d/1qGFR9n4zYvH8J3IcrlVNjKv-iKcQ_ntO/view?usp=drivesdk). The original 48, Wikimedia Commons, university articles and other previously examined cases are supplementary checks. None contribute to the current validation or test totals. Sign in with the account you want to use and select **Request access** if prompted.

## Android app

[LeafCheck for Android](android/README.md) runs the context model offline. Take a photo, select one from the gallery or try a sample. An interactive results page opens automatically. Tap a yellow ring to inspect a possible symptom or hide the rings to see the original details. If the first view is uncertain, the app can check one additional view of the same plant. The app does not request Internet access. The build guide includes model export, device verification and an offline browser demo.

## Earlier context model and paired comparison

The [experiment notes](DETAIL_REVIEW.md) cover the latest classifier, first-view accuracy, coverage after one retake and comparisons with four earlier pipelines. The original 48 photos remain a separate evaluation. On those photos the new classifier got 47/48, the whole-frame DINOv2 got 48/48 and the original ResNet18 got 24/48. These photos have been examined during earlier work.

With the local model files present, run `python scripts/leaf_camera.py --model-dir runs/detail_review --joint-retake --port 8443`. The context model already includes its scoring rule. Use `python scripts/compare_leaf_models.py` to reproduce the five-way comparison on the 48 images in the local review bundle.

## Spot review and experimental fusion

The optional spot model highlights one area to inspect. It can combine local evidence with the whole-photo score. The [66-photo transfer check](metadata/spot_genus_check.csv) improved from 58 to 62 correct whole-photo classifications. These results cover the apple and grape genera only. [Methods, limitations, and earlier panels](SPOT_REVIEW.md)

With the local model and report in `runs/spot_review`, start the [experimental checker](http://127.0.0.1:8442/) and [interactive review](http://127.0.0.1:8442/report) with

```bash
python scripts/leaf_camera.py --model-dir runs/spot_review --fusion --port 8442 --report runs/spot_review/index.html
```

The standalone `runs/spot_review/leaf_spot_kit.zip` contains the model, browser interface, report and setup instructions. The separate `runs/spot_review/spot_genus_check.zip` contains the 66 original renditions, credits, labels, scores and offline report generator. Both archives stay local.

## Check a photo

The local model checks a whole photo for visible leaf disease. It assumes the user has provided apple, grape or tomato foliage. If the first photo falls below the confidence threshold, the browser requests a second view of the same plant. A second low-margin result stays unresolved. The model can use any part of the frame, including the background.

With the local artifacts in `runs/photo_health/`, run `python scripts/leaf_camera.py` and open [the local photo checker](http://127.0.0.1:8441/). For a phone on the same trusted network, run `python scripts/leaf_camera.py --host 0.0.0.0` and open port 8441 on the computer's reachable LAN address. The camera button uses the phone's native image picker. The server processes each upload in memory. The command-line equivalent is `python scripts/predict_photo_health.py path/to/photo.jpg`. The signed margin measures distance from the decision boundary. Positive values indicate suspected disease.

The local `runs/paired_photos/leaf_retake_kit.zip` includes the updated browser workflow, the single-photo CLI, a TorchScript model and setup instructions. The scripts are at the top level.

## Does one extra view help?

The [paired photo manifest](metadata/paired_photos.csv) contains two different photographs for each observation. We locked the [sampling and scoring rules](metadata/paired_photos_lock.json) before inference and kept the existing DINOv2 weights and cutoff. We used the first eligible photo in observation order. When its absolute margin fell below the cutoff, we requested one more view and used the second decision only if it cleared the same cutoff.

| Decision on 52 new observations | First view only | With one optional retake |
|---|---:|---:|
| Correct direct answers | 31 | 38 |
| Incorrect direct answers | 0 | 0 |
| Unresolved | 21 | 14 |
| Coverage | 59.6% | 73.1% |

Forcing a label for every observation gave 49/52 on the first view, 43/52 on the second view, and 49/52 by averaging both margins. Averaging corrected three cases and introduced three errors. All three initial mistakes remained unresolved by the retake policy. In reverse order, 27 decisions were direct on the first try and 38 after a retake. We kept a separate historical check with 95 previously evaluated first views. Its coverage went from 69/95 to 84/95.

We selected individual iNaturalist records, with one observation per contributor in each analysis. The new observations exclude development contributors. Thirteen of the 52 photographers had other observations in earlier evaluations at least 90 days apart. The 39 new contributors gave 37/39 forced first-view decisions correct and 30/39 direct answers after one retake. Two views of an observation approximate a retake. They may show different leaves or plants. The reference applies to the observation and combines the source identification with AI-assisted visual review. Each crop has balanced labels, with 24 apple, 24 grape and only four tomato observations. Powdery mildew accounts for 19/26 positive references. These estimates are specific to this sample.

Extract the local `runs/paired_photos/paired_review.zip` to view both photos and their credits in `index.html`. Run `python scripts/evaluate_paired_photos.py --verify-only` to verify the files. With the original frozen model in `runs/photo_health/`, run `python scripts/evaluate_paired_photos.py --device cuda` to regenerate the paired scores, or omit the device option to use CPU.

## Earlier independent photo check

We chose the model and its retake rule on development images before reviewing the new panel. We selected 70 individual photos from 70 different iNaturalist accounts, balancing health status within crop. The panel excludes known contributors from earlier project evaluations and supplementary training. We screened for exact and perceptual overlap with 27,691 prior photos, including mirrored versions. The model gets one vote per photo. [Evidence, credits and image hashes](metadata/photo_health_confirmation.csv)

| Whole-photo reference | Prior field ResNet18 | DINOv2 with pooled patch features |
|---|---:|---:|
| All new photos | 54/70 (77.1%) | 67/70 (95.7%) |
| Apparently healthy | 27/35 | 32/35 |
| Visibly diseased | 27/35 | 35/35 |
| Apple | 19/24 | 23/24 |
| Grape | 20/24 | 23/24 |
| Tomato | 15/22 | 21/22 |
| Close-ups | 43/55 | 52/55 |
| Wider views | 11/15 | 15/15 |

The new model corrected 16 errors and made three new ones. All three were false alarms on close-ups, one per crop. A fixed margin rule flagged 26 of the 70 photos for another view. The remaining 44 were all correct, giving 62.9% coverage. The main result includes every flagged image. Its descriptive 95% Wilson interval is 88.1–98.5%.

The reference combines community identification with AI-assisted visual review. For positives we required an identified pathogen, documented host and compatible symptoms in the frame. Healthy means foliage with no clear disease visible. There was no laboratory confirmation. Powdery mildew accounts for 23 of 35 positives. The panel and part of the training data share a platform. Performance on prospective phone photos, other species and less common diseases remains uncertain. On two historical panels that motivated the work, the new model scored 48/48 and 34/36. Those are retrospective checks.

The single-photo CPU path reproduced all 70 GPU classifications and retake flags. In follow-up checks, multiplying pixel brightness by 0.60 or 1.35 preserved all binary decisions. Resizing to a maximum side of 640 pixels and saving at JPEG quality 65 changed one decision. These checks reuse the same 70 photos.

The earlier synthetic background experiment remains a failure case. On 90 healthy validation photos the new model made zero false alarms. On the same masked leaves pasted at full size, it produced 190/720 false alarms with flat backgrounds and 424/720 with field scenes. The latter condition triggered 688 retake suggestions, including 393 of the 424 errors. Changing the background and introducing a cutout boundary can affect the prediction. The 720 pairings reuse 90 validation photos and 24 scenes. The earlier local report is stored at `runs/photo_health/photo_health_results.pdf` in the development workspace.

## Cross-source photo check

We selected 60 individual Wikimedia Commons photographs from 52 contributor credits. Each crop has equal numbers of apparently healthy and symptomatic images. We used file descriptions, categories and AI-assisted visual review, then froze the [references and photo credits](metadata/web_photo_check.csv) before scoring. The [selection record](metadata/web_photo_check_lock.json) includes the protocol and model hashes. Of 122 candidates checked against 27,761 earlier photos, 15 were duplicates and two more were likely related to earlier shoots. We excluded those and screened for eligible views and independent scenes. Two of the 30 positive photos show powdery mildew.

| Whole photographs | Field ResNet18 | DINOv2 |
|---|---:|---:|
| All | 44/60 (73.3%) | 52/60 (86.7%) |
| Apparently healthy | 26/30 | 26/30 |
| Visible disease | 18/30 | 26/30 |
| Apple | 10/18 | 15/18 |
| Grape | 17/18 | 15/18 |
| Tomato | 17/24 | 22/24 |
| Plant or environment in view | 33/45 | 38/45 |
| Isolated leaf or detail | 11/15 | 14/15 |

The DINOv2 accuracy has a descriptive 95% Wilson interval of 75.8–93.1%. Its fixed retake rule flagged 28 photos, including all eight mistakes. It answered 32 directly, all correctly, for 53.3% coverage. We retained all 60 in the main estimate. Some contributors recur. One apple scab reference relies on a Commons category and visible symptoms. These visual labels and deliberately balanced scenes cannot establish accuracy for everyday phone users.

The local archive `runs/web_photo_check/web_photo_check.zip` includes the photos, sources, offline report and per-photo scores. With the photo files in place, run `python scripts/evaluate_web_photos.py --verify-only`. With both frozen checkpoints available, run `python scripts/evaluate_web_photos.py --device cuda` or omit the device option to use CPU. Scores go to `runs/web_photo_check/`.

## Photo model development

The classifier uses a frozen DINOv2 ViT-B/14 at 448 × 448. We compared nine combinations of training sources and feature pooling at three cutoffs. The selected head uses the final global token and the channel-wise mean and standard deviation across the final patch tokens. It was fitted on 582 PlantDoc images, 600 PlantVillage images, 2,657 PlantWild v2 images and 166 individually reviewed observation photos. Some training positives illustrate mildew on other hosts. The selected model scored 133/136 on PlantDoc selection and 57/62 on supplemental selection. PlantDoc and PlantWild are model-development sources. [DINOv2](https://github.com/facebookresearch/dinov2) · [PlantWild v2](https://tqwei05.github.io/PlantWild/) · [Supplemental photo metadata](metadata/photo_health_development.csv)

To reproduce the local experiment, first prepare PlantDoc as described below. Place the [PlantWild archive](https://huggingface.co/datasets/uqtwei2/PlantWild/blob/main/plantwild_v2.zip) at `data/plantwild_v2.zip`, restore the referenced observation JPEGs from the manifests, and use the [official DINOv2 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) under `checkpoints/`. The DINOv2 checkout in `data/dinov2_compat` uses revision `3a3217b0c05b4c2e1dd861210e9afe3494f5fcb5`. Run the following steps in a separate checkout to preserve the original model lock.

```sh
python scripts/prepare_photo_health.py wild
python scripts/prepare_photo_health.py manifest
python scripts/extract_photo_features.py --device cuda --batch 12
python scripts/fit_photo_health.py
```

To verify the reported scores with the original locked artifacts, run `python scripts/evaluate_photo_health.py --include-history`. It checks the frozen model, panel, image hashes and previous ResNet checkpoint. [Evaluation script](scripts/evaluate_photo_health.py) · [Selection script](scripts/fit_photo_health.py)

## Original project data

| Data | Images |
|---|---:|
| Training | 18,970 |
| Validation | 4,747 |
| Original candidates | 107 |
| Original evaluation | 48 |

## Download data

Use the [Drive download guide](data/README.md#choose-your-downloads) to select the evaluation, paired-view, development or PlantVillage archives. Save the individual ZIPs to one directory and run `python scripts/restore_drive_data.py /path/to/downloads` from the repository root. This verifies each selected archive against [its SHA-256 checksum](metadata/drive_sha256.txt) before extracting it.

The earlier [data-v1 release](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/tag/data-v1) remains a separate download option for repository members. The [original evaluation ZIP](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/download/data-v1/leaf_final_evaluation_v1.zip) includes the 48 images, frozen manifest and photo credits.

Original baseline training and internal validation use PlantVillage, split approximately 80/20 with seed 42 and leaf grouping. The original 48-photo evaluation uses eight apparently healthy and eight symptomatic photos per crop from individual iNaturalist observations. [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) · [Original evaluation methods](data/final_evaluation/README.md)

Image lists, labels, and sources are in `metadata/`. See [data notes](data/README.md) for usage and attribution.

## Three additional baselines

The raw-pixel KNN, raw-pixel logistic regression and frozen ResNet18 features with logistic regression use the original PlantVillage training and validation splits. The [baseline experiment notes](reports/baselines/README.md) show their validation scores, their predictions on the original 48-photo test in aggregate, and results on a separate 60-photo simple-background panel.

## ResNet18 baseline

The validation-selected checkpoint classified 4,742 of 4,747 PlantVillage validation photos correctly (99.89%). On the original 48 photos it classified all as diseased, giving 24 correct predictions (50%). [Per-image predictions](runs/resnet18/final_evaluation/predictions.csv) · [Original metrics](runs/resnet18/final_evaluation/metrics.json) · [Background and leaf-size controls](runs/domain_shift/final_evaluation/summary.json)

Save the evaluated checkpoint as `runs/resnet18/best.pt` and score the frozen set with `python scripts/evaluate_resnet18.py --split final_evaluation --device cpu`. To score the 107 original candidates, use `--split test_candidates`. To train the baseline, run `python scripts/train_resnet18.py`. [Download the evaluated ResNet18 checkpoint](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/download/data-v1/resnet18_epoch6_ace9080c.pt)

Optional data check: `python scripts/verify_dataset.py --data-root .` (install `requirements.txt` first).

## Per-leaf predictions on the original photographs

We visually boxed 293 identifiable apple and grape leaf blades or tomato leaflets across the 48 test photographs. Each photograph contributes one prediction based on the mean of its crop scores. On these same images the leaf mean classified 25/48 correctly (52.1%) and the full-frame baseline classified 24/48 correctly (50.0%). This paired analysis was designed after the baseline result was known. Health reference labels apply at the photograph level. [Reviewed leaf boxes](metadata/final_evaluation_leaf_boxes.csv)

Run `python scripts/evaluate_leaf_crops.py` with the evaluated checkpoint to generate the individual scores, the mean score and fraction of positive crops per photograph, and a ZIP of the numbered previews and lossless crops under `runs/resnet18/leaf_crop_evaluation/`. The ZIP includes the source photo credits and licenses. [Evaluation script](scripts/evaluate_leaf_crops.py)

## Field-trained ResNet18

We used the original PlantDoc TRAIN photographs and leaf boxes for development. We screened against the project's existing photos, grouped perceptual duplicates and filename series, and kept one photo per group. This left 582 photos for fitting, 136 for model selection and 180 for a separate development audit. Training sampled equally across the six crop-by-health groups. Each epoch drew 900 PlantDoc views and 300 PlantVillage training views. A field view could be the whole photograph or an annotated leaf. [PlantDoc authors' data](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) · [PlantDoc paper](https://arxiv.org/abs/1911.10317)

Four candidates competed on the mean recall of the six groups, giving healthy and diseased photos of each crop equal weight. The selection split favored an ImageNet-initialized ResNet18 after two epochs, using a whole photo and a disease-score threshold of 0.5. On the 180-photo development audit, mean recall was 63.4% for the original model, 67.8% after adjusting only its threshold, 90.9% for the field-trained candidate initialized with the old project weights, and 87.5% for the locked model. The audit contained 144 diseased and 36 healthy photos. Ordinary audit accuracy was 154/180 for the original model and 152/180 for the locked model.

| Whole-photo evaluation | Original ResNet18 | Locked field-trained ResNet18 |
|---|---:|---:|
| Previously examined 48 project photos | 24/48 (50.0%) | 42/48 (87.5%) |
| New 36-photo project confirmation | 17/36 (47.2%) | 27/36 (75.0%) |
| Apparently healthy photos in the confirmation | 0/18 | 16/18 |
| Visibly diseased photos in the confirmation | 17/18 | 11/18 |
| Original PlantVillage validation | 4,742/4,747 (99.9%) | 4,627/4,747 (97.5%) |

On the previously examined 48, averaging the new model's per-leaf probabilities gave 41/48. The independent confirmation used 36 individually selected iNaturalist observations from 36 different observers. Its six equally sized groups, image-level references and image hashes were frozen before scoring. The 36 photos were screened for overlap against 24,770 existing project or development photos. Visual review was AI-assisted. Each positive photo has both visible foliar symptoms and a community-identified pathogen with documented host evidence. The healthy reference means apparently healthy in the photograph. [Confirmation manifest, photo credits and licenses](metadata/field_confirmation_v1.csv)

The new model corrected 16 original decisions and lost six on the 36-photo panel. Its accuracy has a descriptive 95% Wilson interval of 58.9–86.2%. The panel is deliberately balanced, and 13 of the 18 diseased photos show powdery mildew. Four powdery mildew photos, two grape downy mildew photos and one tomato late blight photo account for the seven missed cases.

For inference, extract the local `runs/field_transfer/field_resnet18.zip` and run `python predict_field_resnet18.py path/to/photo.jpg` from the extracted directory. To reproduce the development experiment, place the PlantDoc source checkout at `data/plantdoc_source` at Git revision `4730a233a555b30ee98e0879c63ad25d82407455`. After restoring the original project weights, ImageNet ResNet18 weights and project images, run `python scripts/prepare_field_development.py`, then `python scripts/research_field_transfer.py fit --device cuda` and `python scripts/research_field_transfer.py evaluate --device cuda`. The latter also uses the artifacts of the per-leaf analysis above. [Whole-photo inference](scripts/predict_field_resnet18.py) · [Confirmation scoring](scripts/evaluate_field_confirmation.py)
