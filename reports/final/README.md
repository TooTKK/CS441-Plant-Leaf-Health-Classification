# LeafCheck | Plant leaf health classification

**CS 441 · Fall 2026 · Final technical report · December 13, 2026**

[One-page PDF](LeafCheck.pdf) · [Android screenshots](#leafcheck-on-android) · [Code](../../scripts/) · [Data and credits](../../data/README.md) · [Verify the results](#reproduction)

LeafCheck helps a gardener decide whether an apple, grape or tomato leaf deserves a closer look. The user can take a picture or choose one from the gallery. The app screens the whole photo, marks possible symptoms and requests a second angle when the evidence is weak. It runs offline.

**The deployed model correctly classified 49 of 60 independent test photos (81.67%).** It recognized 28 of 30 apparently healthy photos and detected symptoms in 21 of 30 symptomatic photos. The main limitation was missed symptoms, particularly on tomato foliage.

| Evaluation question | Evidence | Android context model |
|---|---|---:|
| How do the eight fixed approaches compare on new observations? | Shared external validation, 60 images | 44/60 · 73.33% |
| How does the app perform on simpler backgrounds? | [Supplementary comparison](#5-supplementary-comparison-on-60-simple-background-photos), 60 web photos | 54/60 · 90.00% |
| How well does the fixed model perform on the reserved sample? | **Independent final test, 60 different images** | **49/60 · 81.67%** |

Each row answers a separate question. The supplementary set excludes the earlier iNaturalist panel and contains one known training overlap. The final estimate uses only the last row. Every first view counts, including views for which the app would ask for another photo.

## 1. Task and evaluation unit

The input is one RGB photo of foliage from a supported crop. The output is a signed score. A positive score means **visible symptoms** (1). A score at or below zero means **apparently healthy in this view** (0). The app can defer the answer when the score is close to zero. The user supplies the crop context. The model does not identify the crop, diagnose a pathogen or recommend treatment.

The photograph is the evaluation unit. A photograph can contain multiple leaves. Leaf crops, patch locations, augmentations and a second camera angle never increase the number of independent cases. This matches the user's first decision about a submitted photo.

## 2. Training data and model selection

### Data used by each approach

The pixel methods use no pretraining. The three ResNet18 pipelines start from [ImageNet-1K weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). ImageNet-1K has [1,281,167 training images](https://huggingface.co/datasets/ILSVRC/imagenet-1k). The DINOv2 pipelines use Meta’s [ViT-B/14 weights trained by distillation on LVD-142M](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). These upstream corpora are separate from our project training counts.

All eight models share 60 external validation observations and the 60 supplementary web photos. Only the fixed Android model was scored on the separate 60-photo final test.

| Model | Fitting data | Internal selection data |
|---|---|---|
| Pixel KNN | 18,970 PlantVillage | 4,747 PlantVillage |
| Pixel logistic regression | 18,970 PlantVillage | 4,747 PlantVillage |
| Frozen ResNet18 features + logistic regression | 18,970 PlantVillage | 4,747 PlantVillage |
| Fine-tuned ResNet18 | 18,970 PlantVillage | 4,747 PlantVillage |
| Field-trained ResNet18 | The selected two epochs sampled 436 distinct PlantDoc photos and 570 distinct PlantVillage photos | 136 PlantDoc |
| Whole-frame DINOv2 | 4,005 photos from the four sources below | 136 PlantDoc + 62 iNaturalist |
| DINOv2 with peak correction | Same 4,005 photos, with additional location annotations on a subset | Same 198 photos, including 36 with localizable targets used to select the patch classifier |
| **DINOv2 with context pooling** | **Same 4,005 photos, original and augmented views, and the existing patch classifier** | **Same 198 photos under five image conditions** |

The first four methods used the original [PlantVillage training](../../metadata/train.csv) and [internal validation](../../metadata/val.csv) lists, grouped by leaf with seed 42. The training set contained 2,925 apparently healthy and 16,045 diseased images. Images from a single leaf stayed together.

### The 4,005 photos behind the Android model

| Source | Apparently healthy | Symptomatic | Fit total | Selection | Purpose |
|---|---:|---:|---:|---:|---|
| [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) | 300 | 300 | 600 | 0 | Controlled photographs, 100 different leaves per crop and class |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) | 117 | 465 | 582 | 136 | Natural scenes with multiple leaves and complex backgrounds |
| [PlantWild v2](https://tqwei05.github.io/PlantWild/) | 0 | 2,657 | 2,657 | 0 | Diverse symptom examples, including 813 auxiliary mildew photos from other hosts |
| [Earlier iNaturalist collection](../../metadata/photo_health_development.csv) | 105 | 61 | 166 | 62 | Individually reviewed observations in everyday settings |
| **Total** | **522** | **3,483** | **4,005** | **198** | **Used for development only** |

The 600 PlantVillage photos are a subset of the original training pool. They should not be added to the 18,970 when counting unique photographs. We kept 180 more PlantDoc photos for an internal audit. They did not enter fitting, selection or the new evaluations. Some auxiliary positive records cover other host plants to supply examples of visible symptom patterns.

We used the original PlantDoc **TRAIN** annotations, grouped related filenames and perceptual duplicates, and retained one photo per group. The resulting 898 images were divided into 582 fit, 136 selection and 180 audit cases. We filtered PlantWild against prior project images. Its selected examples all carry positive labels, which makes source identity a possible shortcut. We balanced the total training weight of the two classes and explicitly allocated weight by source.

[Field data preparation](../../scripts/prepare_field_development.py) · [DINOv2 data preparation](../../scripts/prepare_photo_health.py) · [Training weights](../../scripts/fit_photo_health.py)

## 3. How we trained the eight models

### Pixel and ImageNet baselines

1. **Pixel KNN** asks whether color and coarse spatial layout suffice. Resize the full RGB image to 32 × 32, divide by 255 and flatten to 3,072 values. Give each Euclidean neighbor one vote. We tried 3, 5 and 11 neighbors and selected 5.
2. **Pixel logistic regression** uses the same pixels. Estimate the mean and standard deviation of each feature on the training portion, then fit a class-balanced linear classifier with L-BFGS. We tried regularization settings C = 0.1, 1 and 10 and selected 0.1.
3. **Frozen ResNet18 + logistic regression** replaces the pixels with 512 features from the global average pool of an ImageNet-pretrained CNN. It uses normalized 192 × 192 images and the same logistic regression search. C = 0.1 won. Only the scaler and the classification head were fitted.

We selected these [three baselines](../../scripts/train_baselines.py) by macro F1 on the 4,747 internal validation images. Their respective accuracies were [90.77%, 83.40% and 98.31%](../baselines/validation.csv). None use DINOv2.

### Two fine-tuned CNNs

4. **PlantVillage ResNet18** starts with ImageNet weights and a two-output classifier. We updated the entire network for six epochs using weighted cross-entropy and AdamW. The batch size was 64, weight decay 0.01 and learning rate 0.0003 with cosine decay to 0.00001. Random resized crops and horizontal flips augmented training. The epoch-six checkpoint reached 99.89% on internal PlantVillage validation. [Training code](../../scripts/train_resnet18.py)
5. **Field-trained ResNet18** addresses the change from isolated leaves to cluttered photos. We compared the original model, a threshold adjustment and fine-tuning from either PlantVillage or ImageNet. The sampling pools held 582 PlantDoc and 18,970 PlantVillage entries. Each epoch sampled 150 PlantDoc and 50 PlantVillage views with replacement in each of six crop-by-label groups. Of the 900 PlantDoc draws, each had a 40% chance of using an annotated leaf crop. The other 300 draws came from PlantVillage. Training used flips, color jitter, batch size 32, label smoothing 0.05 and AdamW with weight decay 0.01. The backbone and classifier learning rates began at 0.0001 and 0.0006 and decayed on a cosine schedule. We chose epoch two of the eight-epoch ImageNet run by mean recall across the six groups on the 136 selection images (93.49%). Replaying the deterministic sampler for the first two epochs yields 1,006 distinct photos across 2,400 draws. [Training and selection code](../../scripts/research_field_transfer.py)

Both CNNs use 192 × 192 inputs. The evaluation always uses a whole frame. The large gap between controlled and field results shows why the internal PlantVillage score alone is a poor guide to phone performance.

### Three classifiers using a frozen visual transformer

[DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2/tree/3a3217b0c05b4c2e1dd861210e9afe3494f5fcb5) is a self-supervised image encoder. **Its weights stayed frozen throughout this project.** At 448 × 448 pixels, the encoder describes the image with a global token and a 32 × 32 grid of 768-dimensional patch vectors. We trained small classifiers on these features. A different classifier can therefore reuse the same encoder.

6. **Whole-frame DINOv2** combines the global token, spatial mean and standard deviation of patch features. We centered and scaled the feature blocks and fitted a weighted logistic regression with C = 3. We compared three source mixtures, three feature combinations and three decision thresholds on development data. The selected all-source classifier adds 0.5 to its raw decision score. [Feature extraction](../../scripts/extract_photo_features.py) · [Head fitting](../../scripts/fit_photo_health.py)
7. **DINOv2 with peak correction** adds a local question. Is there one particularly suspicious region? We marked [326 symptom points and 233 control points](../../metadata/spot_points.csv) on 77 symptomatic training photos and sampled 16 patches per apparently healthy training photo. A second logistic regression with C = 3 scores patches. We averaged each score with its 3 × 3 neighborhood mean. We compared feature depths using both image discrimination and whether the top location hit a [target box](../../metadata/spot_targets.csv). Block 11 hit 33 of 36 localizable selection cases. The selected image score was `whole + 0.5 × (peak − 1.95254)`. A single bright background patch can still influence the answer. [Location model](../../scripts/fit_spot_review.py) · [Selection results](../../SPOT_REVIEW.md)
8. **DINOv2 with context pooling** compares suspicious patches with other parts of the same scene. For smoothed patch scores `s`, the model takes a feature average weighted by `softmax(2s)` and a comparison average weighted by `softmax(−s)`. It concatenates the first average and the difference between the two averages with the whole-frame features. The second average can include background. The new logistic head uses C = 3 and a +0.5 offset. The chosen version applies no further peak correction. It is the classifier packaged in **LeafCheck**. [Features](../../scripts/detail_features.py) · [Head fitting](../../scripts/fit_detail_review.py)

The selected global and context heads give each class half the total fitting weight. Within the healthy class the shares are 42% PlantDoc, 18% PlantVillage and 40% iNaturalist. Within the symptomatic class the shares are 28% PlantDoc, 12% PlantVillage, 28% PlantWild target crops, 12% auxiliary mildew and 20% iNaturalist. This limits the influence of the largest source. It cannot remove all correlations between a source and its labels.

### Why we deployed the context model

Each context training photo supplied two views sharing its weight, the original and a mirror with brightness changes and optional JPEG compression. We evaluated robustness on the same 198 development photos. The selection objective gave half the weight to the clean condition and one eighth to each perturbation. The table shows simple correct counts under each condition.

| Fixed head | Original | Mirror | Brightness × 0.60 | Brightness × 1.35 | JPEG |
|---|---:|---:|---:|---:|---:|
| Peak correction | 190 | 190 | 189 | 189 | 188 |
| Context pooling | 192 | 192 | 192 | 191 | 191 |

The context model retained the location overlay and performed consistently across these changes. On the separate 180-photo PlantDoc development audit, peak scored 174/180 and context scored 175/180. These small differences motivated the engineering choice. They do not establish a general accuracy advantage. [Earlier experiments and limitations](../../DETAIL_REVIEW.md)

## 4. A shared validation set and a separate test

We wanted to measure performance on ordinary plant observations whose labels and splits were defined for this application. We collected individual pictures from the [iNaturalist observations API](https://api.inaturalist.org/v1/observations). The queries used only the host name, so both classes came from the same type of search. We used no ready-made machine learning health labels or benchmark partition for either new set.

| Stage | Apple | Grape | Tomato | Total |
|---|---:|---:|---:|---:|
| Eligible candidates, one per account | 827 | 362 | 798 | 1,987 |
| Photos visually screened | 192 | 192 | 798 | 1,182 |
| [Shared external validation](../../metadata/independent_validation.csv) | 10 + 10 | 10 + 10 | 10 + 10 | 60 |
| [Reserved final test](../../metadata/independent_test.csv) | 10 + 10 | 10 + 10 | 10 + 10 | 60 |

Each “10 + 10” cell contains ten apparently healthy and ten visibly symptomatic photos.

- **Eligibility.** We queried July through November across four date windows spanning 2016–2026. We required a Research Grade host observation supported by at least two current identifiers, a credited, licensed JPEG and a long side of at least 600 pixels. We excluded known earlier project accounts, observations and photos. We ranked the remaining observations by a seeded hash and sampled at most one observation per account across all crops. There are 120 distinct accounts in the two final lists.
- **Reference labels.** The community identification supports the host species. AI-assisted visual review assigned the symptom label before access to model outputs or split membership. Repeated spots, distinct lesions, patterned discoloration with lesions or mildew-like patches supported a positive. Interpretable leaves with no clear symptoms supported a negative. Ambiguous decline, isolated chewing damage, fruit symptoms alone and ordinary aging were insufficient. Each manifest records the evidence. There was no independent expert adjudication or laboratory confirmation.
- **Overlap screen.** We compared the [138 shortlisted photos](../../metadata/independent_shortlist.txt) to one another and 28,122 earlier fingerprints. We checked SHA-256, dHash distance ≤ 5 and pHash distance ≤ 6, including reflections. No shortlisted photo was flagged. We cannot rule out overlap with upstream pretraining, unrecognized duplicates or two people photographing the same plant.
- **Assignment.** Within each crop we took the first 20 accepted positives and matched a different control to each by broad framing. We shuffled those pairs with seed 4411213, allocating ten pairs per crop to each split. These matched cases are observations from different people. The two angles in the app demonstration serve a different purpose.
- **Order of evaluation.** We fixed the eight pipelines and the app threshold before scoring. We saved the shared validation comparison first. We kept the previously deployed model unchanged and scored only that export on the final test. The [protocol](../../metadata/independent_protocol.json), [split digests](../../metadata/independent_lock.json) and [sampling notes](../independent/README.md) document this sequence. These records are local reproducibility checks.

### Results on the same 60 validation photos

Accuracy counts one decision per photo. Macro F1 averages the F1 scores for the two labels. A false alarm flags an apparently healthy photo. A miss overlooks visible symptoms. The last column gives two-sided exact McNemar p-values for each paired comparison with the deployed model after Holm correction for seven comparisons.

| Model | Correct | Accuracy | Macro F1 | False alarms | Misses | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Pixel KNN | 30/60 | 50.00% | 0.4505 | 24 | 6 | 0.201 |
| Pixel logistic regression | 35/60 | 58.33% | 0.5832 | 13 | 12 | 0.544 |
| Frozen ResNet18 + logistic regression | 30/60 | 50.00% | 0.3333 | 30 | 0 | 0.201 |
| PlantVillage ResNet18 | 29/60 | 48.33% | 0.3258 | 30 | 1 | 0.166 |
| Field-trained ResNet18 | 42/60 | 70.00% | 0.6875 | 3 | 15 | 1.000 |
| Whole-frame DINOv2 | 43/60 | 71.67% | 0.7068 | 3 | 14 | 1.000 |
| DINOv2 with peak correction | 43/60 | 71.67% | 0.7068 | 3 | 14 | 1.000 |
| **Android context model** | **44/60** | **73.33%** | **0.7257** | **3** | **13** | Reference |

The frozen ResNet18 baseline predicted symptoms for every validation photo. The PlantVillage CNN did so for 59 of 60. Training a ResNet18 with field photos reduced false alarms from 30 to three, at the cost of more misses. The context model caught two more symptomatic cases in total than the field CNN and one more than either other DINOv2 head. **None of its seven comparisons reached the 0.05 significance level after correction.** The small sample limits precision. Models also differ in data, augmentation and features, so this comparison cannot isolate the effect of architecture.

[Photo-level validation scores](../independent/validation_scores.csv) · [Confusion counts, intervals and paired tests](../independent/validation.json)

## 5. Supplementary comparison on 60 simple-background photos

We selected the 60 photos marked `simple_background` in the [team release](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/tag/final-test-108-v1). The release also contains 48 earlier iNaturalist photos. We matched them by SHA-256 to the earlier project manifest and excluded them from every number in this section. They are separate from both new iNaturalist splits.

Each of apple, grape and tomato contributes ten apparently healthy and ten symptomatic images. Sources include university extension publications, plant protection references, teaching materials, published figures and Flickr. Multiple crops of a single figure can share a source. Of the 30 negative references, 24 are provisional visual assessments. The group examined these images in earlier experiments.

We used the three classical baselines' saved predictions and the previously computed scores from the two fine-tuned ResNets, the whole-frame and peak models and the Android export. The PlantVillage ResNet18 decisions agreed with the release on all 60 images. We applied the same binary decision rules as in external validation.

| Model | Correct | Accuracy | Macro F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|
| Pixel KNN | 36/60 | 60.00% | 0.5770 | 19 | 5 |
| Pixel logistic regression | 33/60 | 55.00% | 0.5499 | 14 | 13 |
| Frozen ResNet18 + logistic regression | 42/60 | 70.00% | 0.6770 | 17 | 1 |
| PlantVillage ResNet18 | 50/60 | 83.33% | 0.8303 | 9 | 1 |
| Field-trained ResNet18 | 53/60 | 88.33% | 0.8817 | 0 | 7 |
| Whole-frame DINOv2 | 53/60 | 88.33% | 0.8833 | 3 | 4 |
| DINOv2 with peak correction | 55/60 | 91.67% | 0.9161 | 0 | 5 |
| **Android context model** | 54/60 | 90.00% | 0.8996 | 1 | 5 |

**LeafCheck correctly classified 54/60 (90.00%).** It got 16/20 apple, 18/20 grape and 20/20 tomato photos right. It detected 25/30 symptomatic photos and correctly cleared 29/30 apparently healthy photos. Peak correction got one more photo right. Framing, sources and symptom mix all differ from the independent sample, so the difference in accuracy cannot be attributed to background alone.

**Known training overlap.** The supplementary tomato image `tomato_1_91eaedb951` is a resized copy of PlantDoc training file `Pest2371.jpg`. Excluding this correct prediction gives **53/59 (89.83%)**. Neither count contributes to the independent test result.

[60 photo-level predictions](supplementary_predictions.csv) · [Metrics by crop and after overlap exclusion](supplementary_metrics.csv) · [Verification script](../../scripts/evaluate_combined.py)

## LeafCheck on Android

**Device check.** These are unedited LeafCheck 1.1.1 screenshots from a Xiaomi 15 Pro running Android 16. The app targets ARM64 phones on Android 9 or later. It runs the exported DINOv2 context model locally using ONNX Runtime. The app has no Internet permission. The system camera or a chosen photo provider may retain its own copies.

### A real gallery retake

We transferred three credited photos from the [earlier paired collection](../../metadata/paired_photos.csv) to the phone. None of the three is bundled with the app. We selected the pair specifically to illustrate a retake and repeated the first step to leave the prompt on screen. These photos add no cases to the final test. Click any screenshot to see it at full size.

| 1 · First view | 2 · Request another angle | 3 · Second view |
|---|---|---|
| [<img src="screenshots/field-first.png" width="245" alt="LeafCheck asks for one more view and shows two numbered rings on the grape leaf">](screenshots/field-first.png) | [<img src="screenshots/field-pending.png" width="245" alt="Low confidence screen offers Retake and Gallery for a second angle">](screenshots/field-pending.png) | [<img src="screenshots/field-second.png" width="245" alt="The second view gives Possible disease and marks three areas for inspection">](screenshots/field-second.png) |
| The first grape photo gave **One more view**. The rings show two places to examine. | **Retake** opens the camera. For a saved second angle, tap **Done**, then **Gallery**. | A different view from the same observation gave **Possible disease**. Both photos remain available for comparison. |

| Home screen | Inspect a ring | A separate negative example |
|---|---|---|
| [<img src="screenshots/home.png" width="245" alt="LeafCheck home screen with Take photo and Gallery">](screenshots/home.png) | [<img src="screenshots/field-zoom.png" width="245" alt="The first marked area on the second grape view enlarged for inspection">](screenshots/field-zoom.png) | [<img src="screenshots/field-healthy.png" width="245" alt="A tomato plant from the gallery returns No obvious symptoms with no location marked">](screenshots/field-healthy.png) |
| Use natural light and keep an in-focus leaf across about half the frame. | Tap a number to enlarge a region. **Full photo** and **Hide rings** restore an unobstructed view. | A separate tomato photo gave **No obvious symptoms**. The app showed no ring. |

**Replaying the example.** On the test phone, the folder `Download/LeafCheck441` contains `LeafCheck-01.jpg`, `LeafCheck-02.jpg` and `LeafCheck-03.jpg`. On another device save [photo 01](https://inaturalist-open-data.s3.amazonaws.com/photos/716160619/large.jpg) and [photo 02](https://inaturalist-open-data.s3.amazonaws.com/photos/716160397/large.jpg) under distinct names. Open **Gallery** and select 01. At the retake prompt, follow the gallery path above and select 02. Tap **New check** before choosing [photo 03](https://inaturalist-open-data.s3.amazonaws.com/photos/570629815/large.jpg). The two saved grape views come from the same observation. They do not establish that the photographer captured the very same blade twice.

**Photo credits.** Alex Press photographed the [two grape views](https://www.inaturalist.org/observations/390913826), and Dávid Horváth photographed the [tomato shoot](https://www.inaturalist.org/photos/570629815). The home screen also includes an [apple leaf by cigazze](https://www.inaturalist.org/photos/391700427) and [tomato leaves by Eugene Popov](https://www.inaturalist.org/photos/546419635). These images use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [home grape image by Patrick Le Mao](https://www.inaturalist.org/photos/415745484) uses [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The app scales or crops the photos for display and overlays its own location estimates.

### How the results page works

- **Local inference.** The Android code orients and resizes the photo, normalizes the RGB channels and runs a 448 × 448 input through the exported network. It returns a signed margin and a 32 × 32 score map. The app opens an interactive local HTML report inside a WebView.
- **Yellow rings.** The display can highlight up to three separated locations with strong patch evidence. A ring marks an approximate center. Its size does not measure lesion area. Tapping a ring enlarges the region 2.6×. Confident negative results suppress the overlay. The final test measures image classification only.
- **Retake policy.** We fixed the threshold at the 20th percentile of absolute margins on clean selection photos, about 1.8172. A smaller absolute margin prompts one more photo of the same leaf from a different angle. The app checks for near duplicates. A clear second view resolves the decision. If both are weak, the two scores must agree in sign and the absolute sum must reach 1.5 times the threshold. Otherwise the result stays uncertain.
- **Earlier paired study.** Of 147 historical observations with two views, 114 received an immediate answer, 22 more were resolved by a clear second view and two more by agreement. Nine stayed uncertain. All 138 resolved cases matched their reference labels in that retrospective sample. The 93.9% figure is coverage. Those cases were already examined and the reference could use either view. We have no independent two-view accuracy estimate.
- **Export consistency.** On the original 48 photos, identical input tensors produced the same labels, retake flags and marker locations in desktop conversion checks. With different decoding and resizing, two marker locations changed and all labels and retake flags still matched. The gallery walkthrough checks the real device interface. The quantitative test below used the exported network on desktop CPU.

[Android build guide](../../android/README.md) · [Inference code](../../android/app/src/main/java/edu/illinois/cs441/leafcheck/LeafEngine.java) · [Results page](../../scripts/leaf_results.html) · [Paired study](../../DETAIL_REVIEW.md)

## 6. Final test of the locked Android model

The ONNX model and settings matched the packaged app by SHA-256. We ran the exported model with ONNX Runtime 1.23.2 on desktop CPU and resized upright RGB photos to 448 × 448 using bilinear interpolation and ImageNet normalization. The independent test contained one photo from each of 60 observations. We counted the sign of the score for every case, including all retake prompts.

| Crop | True healthy | False alarm | Missed symptoms | True symptomatic | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 8 | 2 | 3 | 7 | 15/20 | 75.00% |
| Grape | 10 | 0 | 1 | 9 | 19/20 | 95.00% |
| Tomato | 10 | 0 | 5 | 5 | 15/20 | 75.00% |
| **All** | **28** | **2** | **9** | **21** | **49/60** | **81.67%** |

**First-view accuracy was 81.67% (49/60), with a descriptive 95% Wilson interval of 70.08% to 89.44%.** Macro F1 was 0.8141. Among 30 apparently healthy cases, 28 were correctly recognized (93.33%). Among 30 symptomatic cases, 21 were detected (70.00%). Of 23 positive predictions, 21 matched a symptomatic reference (91.30% precision). These rates describe this balanced sample. They will change with the mix of users, symptoms and crops.

### What the user would see

| First-view behavior | Cases | Correct by score sign | Incorrect by score sign |
|---|---:|---:|---:|
| App would give a direct answer | 31 | 30 | 1 |
| App would request another view | 29 | 19 | 10 |
| All first views | 60 | 49 | 11 |

The app would answer directly on 51.67% of the test set. Accuracy within that subset was 30/31 (96.77%). The remaining 29 included eight misses and both false alarms. A retake can direct attention to uncertain cases, but it costs the user another picture and cannot catch every mistake. There were no second views in this test. Reporting 96.77% as the overall accuracy would omit nearly half the sample.

### What the errors tell us

| Test observation | Visual evidence and reference | Margin | App behavior |
|---|---|---:|---|
| [T722 · tomato](https://www.inaturalist.org/observations/28689617) | Pale and brown lesions along a lower branch in a wide shot | −0.517 | Miss by sign, would ask for a retake |
| [T260 · tomato](https://www.inaturalist.org/observations/18399468) | Multiple small pale spots on close leaflets | −2.417 | Direct negative answer despite a positive reference |
| [A034 · apple](https://www.inaturalist.org/observations/9317907) | Dark, intact leaves around a large apple | +0.057 | False alarm by sign, would ask for a retake |

The model missed five of ten symptomatic tomato photos. Across crops it detected 15/17 symptomatic close views and 6/13 symptomatic wide views. Validation showed a similar difference, 11/16 versus 6/14. Framing was recorded before prediction, but this analysis is exploratory. Different plants and symptom severity could explain part of the difference. T260 shows that moving closer alone cannot guarantee a reliable answer.

The sample is small, deliberately balanced and selected for visible evidence. Research Grade host identification cannot validate the symptom labels. A stronger follow-up would collect prospective phone photos from new users, retain a second view for every prompt and have independent reviewers label the pictures without seeing predictions. The most useful next measurement would be how many symptomatic cases remain missed after a second view, together with how many users needed to take it.

[Test scores](../independent/test_scores.csv) · [Full test metrics](../independent/test.json) · [Photo evidence](../../metadata/independent_test.csv)

## Reproduction

From the [repository root](../../), these commands verify the split, check earlier project identifiers, reconstruct the validation and test metrics and recalculate the eight models on the 60 simple-background photos. The script verifies the stored 60-photo subset against the archived release scores, checks the exclusion of the earlier panel and recomputes the 59-photo sensitivity analysis. They use Python 3.9 or newer and the standard library. They run offline without weights or photos.

```sh
python3 scripts/independent_data.py --prior
python3 scripts/independent_eval.py verify
python3 scripts/evaluate_combined.py verify
```

To inspect the new photos, fetch the exact JPEGs from the credited sources and check their digests. The optional last step creates a local review page, an empty second-opinion form and a ZIP under `runs/independent/`. Run the packaging step once in a fresh output directory.

```sh
python3 scripts/independent_data.py --download
python3 scripts/independent_data.py --images
python3 scripts/package_independent.py
```

The [data guide](../../data/README.md) covers source licenses and the earlier restricted Drive archives. The new 120 photos have their own retrieval commands above. Full inference needs the matching saved models and runtime versions in the [evaluation notes](../independent/README.md). The public-source links may change. The verification scripts reject a changed file.

For the supplementary comparison, extract the [original team archive](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/releases/tag/final-test-108-v1) so that `manifest.csv` is in `runs/collaborator_108/release/`. The SHA-256 digest of the downloaded ZIP was `699eaa9e9d95271e40518b5751797964f6a3ae3757ca4a64ee8288b399dea922`. With matching local models and a fresh output directory, these steps reconstruct the additional predictions. The original results used CUDA for the four PyTorch models and CPU for the Android export.

```sh
python scripts/evaluate_combined.py field --device cuda
python3 scripts/evaluate_combined.py android
python3 scripts/evaluate_combined.py merge
python3 scripts/evaluate_combined.py report
```

## Contributions and acknowledgements

The following roles refer to the repository history.

- **Nicola Lin** contributed the [initial data manifests](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/commit/29dc8e8), dataset access documentation and [three classical baselines and evaluation results](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/commit/9d3c1d5).
- **JXDYHB** contributed the [original ResNet18 experiment](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/commit/b324532), [field and DINOv2 evaluations and Android app](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/commit/1e40a9d) and [data sharing instructions](https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification/commit/5198155).

The project used AI assistance for code, photo collection, visual screening, labeling, statistical analysis, device checks and drafting this technical report. The labels measure visible evidence and remain subject to review. We thank the photographers and community identifiers listed in the source manifests, the PlantVillage, PlantDoc and PlantWild maintainers, and the developers of [torchvision](https://github.com/pytorch/vision), [scikit-learn](https://github.com/scikit-learn/scikit-learn), [DINOv2](https://github.com/facebookresearch/dinov2) and [ONNX Runtime](https://github.com/microsoft/onnxruntime).

**Final result.** On the reserved 60-photo test, the deployed model correctly classified **49/60 (81.67%)** and found **21/30 symptomatic cases (70.00%)**. The most important remaining failure is a missed symptom when the app gives a direct negative answer.
