# Local symptom review

The model assigns one binary decision to a full photograph. A ring marks the center of the most suspicious patch when the display rules permit it. The user can magnify that position, hide the ring or supply a second photo when prompted. An empty overlay can mean weak evidence. A ring alone cannot confirm a disease or delineate its boundaries.

## New transfer check

We chose the model, fusion rule, and review thresholds on the original development data. We then reviewed individual public iNaturalist observations and froze the [manifest](metadata/spot_genus_check.csv) and [evaluation plan](metadata/spot_genus_check_lock.json) before scoring this panel. The data came from 66 distinct contributors. Each contributed one photo from one observation. The manifest includes the observer, attribution, source link, license, visual evidence and approximate target rectangles. For instance, [this grape observation](https://www.inaturalist.org/observations/230564810) shows one small brown spot between two veins.

| New photos | Whole frame | Whole frame + peak |
|---|---:|---:|
| Malus | 24/28 | 26/28 |
| Vitis | 34/38 | 36/38 |
| All photos, including retake prompts | 58/66 (87.9%) | 62/66 (93.9%) |
| Missed visible disease | 3/33 | 2/33 |
| False alarms on apparently healthy foliage | 5/33 | 2/33 |
| Direct answers at the first view | 40/66 | 39/66 |
| Correct among those direct answers | 39/40 | 39/39 |

Fusion fixed four decisions and lost none. The two-sided exact McNemar p-value is 0.125. The descriptive 95% Wilson interval for fusion accuracy is 85.4–97.6%. The sample is small and selected. A reliable gain in general use remains unconfirmed. All four fusion errors fall among the 27 retake prompts. We did not collect second views for these 66 observations.

The highest local score landed inside a previously drawn target in **31/33** positive photos. Centering the point gave 18/33. A uniformly random patch would hit 13.8% on average. The interface showed a ring on 32 positive photos, with 30 hits, and on 8 of the 33 healthy controls. The report exposes the peak on every photo for auditing. Reference boxes cover representative visible symptoms and can omit other valid regions.

For 11 positives, the union of reference boxes covered at most 10% of the 32 by 32 patch grid. The peak hit 11/11, the photo classifier detected 9/11 and fusion detected 10/11. Small annotated area describes framing and symptom extent only. Clinical severity was unknown.

### Sampling limits

We reviewed 170 first eligible photos, 30 positive candidates and 55 control candidates per genus. The positive pool prioritized alternatives to powdery mildew. We selected legible foliage with visible abnormalities and a Research Grade disease identification supported by at least two identifiers and host evidence. Controls required a Research Grade plant identification and no clear visible disease. The project defined the task, labels and assessment. No machine-learning benchmark supplied any of these 66 images as a test split.

We excluded known iNaturalist contributors from earlier project panels and supplementary development. We checked SHA-256, dHash and pHash against earlier project files and within the panel, including reflections. This cannot exclude overlap with the original unsupervised pretraining corpus. The positive group includes wild species, ornamental plants and genus-only identifications. The control group uses *Malus domestica* and *Vitis vinifera*. Host, scene and framing can correlate with the labels. No tomato observations were included. Labels and boxes used AI-assisted visual review without expert or laboratory confirmation.

## Model selection

1. The [sparse points](metadata/spot_points.csv) mark 326 symptom examples and 233 controls in 77 disease-positive fit photos. We also sampled 16 patches per photo from 522 healthy fit images. Training clicks and [reference boxes](metadata/spot_targets.csv) are percentages of the EXIF-corrected image, measured from the upper left. Training and model selection use separate photo IDs.
2. A frozen DINOv2 ViT-B/14 supplies 1,024 patch vectors on a 448-pixel square. The [fitting script](scripts/fit_spot_review.py) learns a regularized linear classifier on sparse patch examples. Averages over a 3 by 3 neighborhood contribute half of each patch score. We compared blocks 4, 8, 11 and their concatenation using equal weight for peak AUROC on 198 selection photos and the pointing hit rate on 36 localizable positives. Block 11 won with 33/36 hits.
3. The [selection comparison](scripts/evaluate_spot_review.py) evaluated full frames, peak-centered crops at half the original width and height, matching center crops, and score combinations. Full frames, peak crops, and center crops got 190, 186, and 179 correct out of 198. Both local combinations reached 190/198. The original source-balanced, class-sensitive development objective favored adding the local peak, scoring 0.953 compared with 0.928 for adding the crop and 0.937 for the whole photo.
4. The chosen margin is `whole + 0.5 * (peak - 1.9525408744812012)`. The peak midpoint averages the two class medians on selection photos. A positive margin indicates visible disease. The review threshold of 1.90648 is the selection 20th percentile of absolute fused margins. The marker is hidden below the 90th percentile of healthy selection peaks or on a confident healthy prediction. The original global branch and its retake cutoff remain available by omitting `--fusion`.

## Retrospective checks

These panels had already been evaluated in previous experiments. We also used the Commons photos to measure pointing against 28 sets of boxes, excluding two diffuse cases. The peak hit 25/28 versus 16/28 for the image center. Neither the earlier panels nor their annotations entered probe fitting or fusion selection.

| Prior panel | Whole | Whole + peak | Whole + crop |
|---|---:|---:|---:|
| Wikimedia Commons | 52/60 | 53/60 | 48/60 |
| iNaturalist confirmation | 67/70 | 70/70 | 64/70 |
| First views from paired observations | 49/52 | 51/52 | 49/52 |
| Original evaluation | 48/48 | 47/48 | 47/48 |
| Field confirmation | 34/36 | 35/36 | 35/36 |
| Combined descriptive total | 250/266 | 256/266 | 243/266 |

The peak approach reduced false alarms from ten to three, with seven misses compared with six. It fixed eight decisions and lost two. After an optional second view on the previous 52 pairs, fusion gave 37 direct decisions with 15 unresolved, compared with 38 direct decisions and 14 unresolved for the original model. All direct decisions in that particular paired sample matched the observation labels. Individual photos from a pair may show different leaves. Crops and retakes never count as additional independent samples.

## Local reproduction

For one photo, run `python scripts/predict_photo_health.py --model-dir runs/spot_review --fusion image.jpg`. A displayed focus has normalized x and y coordinates in the upright image. The score is a signed margin. The offline viewer can be opened by double-clicking `runs/spot_review/index.html`.

With the original photo model and the locked spot artifacts available locally, run the following commands from the project root. Omit the device option for CPU.

```bash
python scripts/evaluate_spot_check.py --verify-only
python scripts/evaluate_spot_check.py --device cuda
python scripts/render_spot_report.py
python scripts/evaluate_spot_review.py recheck --device cuda
python scripts/verify_spot_retake.py --device cuda
python scripts/package_spot_review.py
```

To repeat model development, use a separate working copy with the same original model, DINOv2 source and pretraining checkpoint, and development files described in the README. Run `python scripts/fit_spot_review.py --device cuda`, then `python scripts/evaluate_spot_review.py select --device cuda`. These steps write new model and selection files. Re-exporting a TorchScript model may change the file digest. The independent evaluation script checks the original freeze record and expects the original artifacts.
