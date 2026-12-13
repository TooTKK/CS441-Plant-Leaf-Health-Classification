# Independent evaluation of LeafCheck

LeafCheck screens an apple, grape or tomato photograph for visible leaf symptoms. The locked Android model classified **49 of 60 final test photos correctly (81.7%)**. It detected **21 of 30 symptomatic photos (70.0%)**. A negative screen cannot establish that a plant is healthy.

## Where the photos came from

The project defined the screening task, inclusion criteria, labels and split. The photos came from individual [iNaturalist observations](https://www.inaturalist.org/pages/about). No benchmark split or existing ML health labels were used. The [validation](../../metadata/independent_validation.csv) and [test](../../metadata/independent_test.csv) manifests record source links, photographer credits, licenses, host evidence, visual notes and file hashes. Photos remain subject to their individual licenses.

| Stage | Sources | Role |
|---|---|---|
| Baseline development | 18,970 PlantVillage training and 4,747 internal validation images | Fit and select the original baselines |
| Context classifier fitting | 600 PlantVillage, 582 PlantDoc, 2,657 PlantWild v2, 166 previous iNaturalist photos | Fit on 4,005 photos with frozen DINOv2 features |
| Context model selection | 136 PlantDoc and 62 previous iNaturalist photos | Choose the head and set the retake threshold on 198 photos |
| External validation | 60 fresh iNaturalist observations | Compare eight fixed pipelines on identical photos |
| Final test | 60 further iNaturalist observations | Evaluate only the fixed Android export once |

[PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) and [PlantWild](https://tqwei05.github.io/PlantWild/) are ML development sources. The earlier 48 photos, the larger retrospective analysis, Wikimedia Commons and university article checks are excluded from both new splits. The previous checks explored changes in source, framing and symptom mix. The model and operating thresholds were fixed before the new collection was scored.

## Sampling and reference labels

1. We queried the [iNaturalist observations API](https://api.inaturalist.org/v1/observations) by host alone, using *Malus domestica*, *Vitis vinifera* and *Solanum lycopersicum*. Searches covered July through November in four year windows from 2016 to 2026, up to two pages of 180 records per host and window, sorted by observation date. Both labels came from the same search. We required a Research Grade host record, at least two current identifiers supporting the taxon, and a credited JPEG with a permitted Creative Commons license and a long side of at least 600 pixels.
2. We excluded previously cached observation IDs and known prior project observers, observations and photo IDs. We ordered remaining records by SHA-256 of `leaf-host-only-cs441-v3-` followed by the observation ID. We kept one record per account across crops, taking the second eligible photo when available and the first otherwise. This left 827 apple, 362 grape and 798 tomato candidates. We screened 192, 192 and 798 respectively.
3. AI-assisted visual review used the candidate photos without model predictions or split assignments. A **0** indicates interpretable leaves with no clear symptoms. A **1** indicates visible repeated lesions, distinct spots, patterned discoloration with lesions or mildew-like patches. Fruit alone, unclear foliage, ambiguous decline, simple aging and isolated chewing damage were insufficient. The community identified the host. The project assigned the symptom labels. No expert or laboratory confirmation was available. Some spots can have insect, environmental or other causes.
4. We checked the [138 shortlisted photos](../../metadata/independent_shortlist.txt) against one another and 28,122 prior image fingerprints using SHA-256, dHash distance at most 5 or pHash distance at most 6, including horizontal reflections. No shortlisted image was flagged. This screen covers available project data. It cannot rule out overlap with pretraining data or different accounts photographing the same plant.
5. We took the first 20 accepted positives per crop in ranked order and paired each with the first available control of the same crop and broad framing. Close views emphasize individual blades or leaflets. Wider views show more of the plant. We shuffled pairs within crop with Python seed 4411213 and assigned ten pairs per crop to each split. The 120 photos represent 120 accounts. No crop, transformation or retake counts as another case.

The [protocol](../../metadata/independent_protocol.json) records the model hashes and plan. The [split record](../../metadata/independent_lock.json) stores the manifest digests and freeze time. These are local reproducibility records. This is a balanced, visually selected sample. It cannot estimate disease prevalence or accuracy on arbitrary phone photos.

## Shared validation

Each method predicts one label per full image. Every low-confidence result counts. The last column compares each method with the Android context classifier using two-sided exact McNemar tests with Holm correction across seven comparisons.

| Fixed method | Correct | Accuracy | Macro F1 | False alarms | Misses | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Pixel KNN, k = 5 | 30/60 | 50.0% | 0.451 | 24 | 6 | 0.201 |
| Pixel logistic regression | 35/60 | 58.3% | 0.583 | 13 | 12 | 0.544 |
| Frozen ImageNet ResNet18 features + logistic regression | 30/60 | 50.0% | 0.333 | 30 | 0 | 0.201 |
| PlantVillage ResNet18 | 29/60 | 48.3% | 0.326 | 30 | 1 | 0.166 |
| Field-trained ResNet18 | 42/60 | 70.0% | 0.688 | 3 | 15 | 1.000 |
| Whole-frame DINOv2 | 43/60 | 71.7% | 0.707 | 3 | 14 | 1.000 |
| DINOv2 with peak correction | 43/60 | 71.7% | 0.707 | 3 | 14 | 1.000 |
| Android DINOv2 context classifier | **44/60** | **73.3%** | **0.726** | **3** | **13** | Reference |

The context classifier led by one correct decision over the other DINOv2 variants. No comparison reached the 0.05 threshold after adjustment. The sample is small and the tests assume independent observations. The methods also differ in training data, so the score differences cannot isolate architecture effects. Internal PlantVillage scores are poor guides to performance on this sample. The PlantVillage ResNet18 flagged every apparently healthy validation photo.

The three [simple baselines](../baselines/README.md) were refitted with the original code. Both logistic regressions selected C = 0.1. Pixel logistic regression scored 83.44% on the internal split in this run and 83.40% in the earlier run. The original ResNet18, field ResNet18 and [DINOv2 models](../../DETAIL_REVIEW.md) used existing checkpoints. We made no changes to model selection or thresholds based on external validation.

[Validation margins](validation_scores.csv) · [Validation metrics and discordant counts](validation.json)

## Final test

| Crop | Correct | Accuracy | Symptomatic detected | Apparently healthy recognized |
|---|---:|---:|---:|---:|
| Apple | 15/20 | 75.0% | 7/10 | 8/10 |
| Grape | 19/20 | 95.0% | 9/10 | 10/10 |
| Tomato | 15/20 | 75.0% | 5/10 | 10/10 |
| **All** | **49/60** | **81.7%** | **21/30** | **28/30** |

The descriptive 95% Wilson interval for accuracy is **70.1% to 89.4%**. Macro F1 is **0.814**. The classifier missed nine symptomatic photos, including five of the ten symptomatic tomato photos. It raised two false alarms. Each crop has only 20 examples.

At the original retake threshold the app would answer directly on **31/60 (51.7%)**, with **30/31 correct (96.8%)** in that subset. The remaining 29 would prompt a retake. These include eight misses and both false alarms under forced classification. One missed symptomatic photo would receive a direct negative answer. There are no second views in this study. The primary 49/60 figure includes all 60 first views.

[Test margins](test_scores.csv) · [Test metrics and validation digest](test.json)

## Reproduce and inspect

Run `python3 scripts/independent_eval.py verify` from the repository root. This uses only the Python standard library to recompute the two reports, verify the order of scoring and replay the split from the review notes. [Photo retrieval and integrity checks](../../data/README.md#independent-validation-and-test) are separate. Match each score to its manifest by `image_id`. Positive margins indicate symptoms. The three scikit-learn margins are probabilities minus 0.5. The remaining columns use the respective decision scores.

The original inference steps below require the exact local artifacts in the protocol. The baseline step uses the three saved joblib files from `scripts/train_baselines.py` and the original PyTorch checkpoints. The two Android steps use ONNX Runtime 1.23.2, Pillow and NumPy. The Android files matched the packaged APK by SHA-256. We used desktop CPU inference on upright, bilinearly resized 448 × 448 RGB photos with ImageNet normalization. Device decoding and camera capture can differ. The context model requests another view when the absolute score is below 1.8172212961878857.

```sh
python scripts/independent_baselines.py --device cuda
python3 scripts/independent_eval.py validation
python3 scripts/independent_eval.py test
```

These commands refuse to overwrite archived scores. The validation results were saved before the single final test. Use the saved results for verification. After inspecting the test outcomes, future model changes require a fresh evaluation sample for an independent claim.
