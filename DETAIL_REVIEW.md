# Leaf photo screening and model comparison

The app accepts one photograph of apple, grape or tomato foliage. A gardener can use it to check for visible symptoms and inspect a highlighted location. A second view can help resolve an ambiguous first photo. The output cannot confirm the health of the whole plant or identify a pathogen. Crop identification and arbitrary camera inputs are outside the intended use.

## Run the saved models

The local verification archive includes four checkpoint files covering five prediction rules, the v1 photos, their attribution manifest, code and saved scores. From the extracted root, install the requirements in a compatible Python environment. The experiment used PyTorch 2.4.1, torchvision 0.20.0 and Pillow 10. The following commands use the CPU.

```sh
python -m pip install -r requirements.txt
python scripts/compare_leaf_models.py
python scripts/compare_leaf_models.py --from-scores runs/detail_review/comparison/all_scores.csv --output runs/recomputed
python scripts/leaf_camera.py --model-dir runs/detail_review --joint-retake --port 8443
```

Open http://127.0.0.1:8443/ locally. The separate camera kit uses `python leaf_camera.py --joint-retake --port 8443` from its own root. The previous spot model still uses `--model-dir runs/spot_review --fusion`.

## Analysis units and labels

The [v1 manifest](metadata/final_evaluation.csv) contains 48 community observation photos, one per account. Each crop has eight apparently healthy and eight visibly symptomatic photos. The [sampling notes](data/final_evaluation/README.md) cover community evidence, licensing, visual screening and duplicate checks. Project-defined labels used AI-assisted visual review. Reviewers had access to observation and host evidence. No laboratory testing was performed. The v1 labels were fixed before the original ResNet evaluation. Results on these photos were known before developing later models.

The 332 earlier cases include the 48. The extra 36 university article photos remain a separate cross-check. Their framing differs by class. The 368 total is a descriptive reanalysis of previously examined cases. One first view contributes per case, including cases flagged for retakes. Labels for paired observations may rely on either view. Contributors, sites and scenes can recur. The paired tests assume independent cases, so treat the comparisons on the pooled collection as exploratory. Never count extra views or transforms as independent cases. PlantVillage, PlantDoc and PlantWild are for development only.

| Fixed pipeline | v1 of 48 | Prior 332, including v1 | Separate 36 | Retrospective 368 |
|---|---:|---:|---:|---:|
| ResNet18 trained on PlantVillage | 24 | 162 | 18 | 180 |
| Field-trained ResNet18 | 42 | 244 | 28 | 272 |
| Whole-frame DINOv2 | 48 | 308 | 32 | 340 |
| DINOv2 with peak correction | 47 | 318 | 33 | 351 |
| DINOv2 with context pooling | 47 | 318 | 36 | 354 |

The [comparison code](scripts/compare_leaf_models.py) computes correct counts, macro F1, false alarms, missed symptoms, Wilson intervals and two-sided exact McNemar tests. Holm correction covers all ten pairs within each column. The columns overlap. The tests do not correct for prior inspection or exploratory model development. Training sources also differ across pipelines, so improved accuracy cannot be attributed solely to the architecture.

On v1, context corrected 23 original ResNet errors and lost none (Holm p = 0.00000215). Context and peak each corrected one error by the other (p = 1). Whole-frame DINOv2 had one more correct answer than context (p = 1). Across 368 cases context corrected eight peak errors and lost five (Holm p = 0.581). The net gain was confined to the 36-photo article check. A reliable advantage over peak remains unproven.

| First photo, all 368 | Peak | Context |
|---|---:|---:|
| Apple group | 117/122 | 114/122 |
| Grape group | 127/132 | 131/132 |
| Tomato | 107/114 | 109/114 |
| Missed visible symptoms | 11 | 7 |
| False alarms | 6 | 7 |
| Direct answers | 231 | 255 |
| Errors among direct answers | 0 | 0 |

The 147 two-view cases comprise 52 newly paired observations and 95 revisited observations. They are a subset of the earlier cases. The original policy resolved 120. Context resolved 114 on the first view and 22 more from a clear second view. For another two, both scores had the same sign and their absolute sum reached 1.5 times the review threshold. The app can accept such agreement when enabled. Both extra resolutions were apparently healthy cases. The other nine remained unresolved. All 138 direct answers matched the reference in this sample. This is 93.9% coverage. The agreement rule is a heuristic with limited evidence. Two views may show different leaves. A perceptual hash helps reject near-identical retakes.

## Training and reproducibility

Frozen DINOv2 ViT-B/14 provides 1,024 patch descriptors per 448-pixel square. The [prior location probe](SPOT_REVIEW.md) scores each patch. The new head pools features with softmax weights on twice the smoothed score, then compares them with features pooled using the negative score. It combines the weighted features and their contrast with the class token, patch mean and patch standard deviation. Lower-scoring regions can include background. The selected head adds no extra peak term.

The [feature extractor](scripts/detail_features.py) uses each of 4,005 fit photos once and adds one mirrored view with deterministic brightness changes and optional JPEG compression. The two views share the same training weight. [Training](scripts/fit_detail_review.py) uses the earlier class and source weighting, centered block scaling, logistic regression with C = 3 and a global offset of +0.5. The 198 selection images and four perturbations per image were scored with the original source-balanced objective. Clean performance received half the weight. We also explored removing or halving the prior peak correction on development data. The 20th percentile of absolute margins on clean selection photos set the retake threshold.

| Selection condition, same 198 photos | Peak | Context |
|---|---:|---:|
| Original | 190 | 192 |
| Mirrored | 190 | 192 |
| Brightness times 0.60 | 189 | 192 |
| Brightness times 1.35 | 189 | 191 |
| Compressed | 188 | 191 |

A separate 180-image PlantDoc development audit scored 174/180 and 175/180. No audit images enter the 368. With full local development sources and prior models restored, extract and train in a fresh output directory at `runs/detail_review` using `python scripts/detail_features.py --device cuda`, then `python scripts/fit_detail_review.py`. The latter refuses to replace a frozen run. To recheck the saved runs with the complete local photo collection, run `python scripts/evaluate_detail_review.py --device cuda` and `python scripts/compare_leaf_models.py --all-cases --device cuda`. The local verification archive supports full inference for v1 and statistical recalculation from saved scores for the other panels. Additional original photographs and training sources are separate.

DINOv2 uses Meta's [official implementation](https://github.com/facebookresearch/dinov2/tree/3a3217b0c05b4c2e1dd861210e9afe3494f5fcb5) and pretrained weights. Torchvision provides the ResNet18 implementation and ImageNet initialization. See the [project notes](README.md) for data references. Preserve photo credits and licenses. This technical archive contains no student contribution statements, final report, presentation or video.
