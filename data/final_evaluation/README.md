# CS441 plant leaf health final evaluation, version 1

This set evaluates whether a binary image classifier can recognize visible infectious disease on apple, grape and tomato foliage in observer-taken photographs. It contains 48 full-frame images from 48 original iNaturalist observations and 48 distinct observer accounts. The manifest was frozen on November 29, 2026, before scoring the project model on these images.

| Crop | Apparently healthy (0) | Visibly diseased (1) | Disease types in the eight positive photos |
| --- | ---: | ---: | --- |
| Apple (*Malus domestica*) | 8 | 8 | Cedar-apple rust × 3, apple scab × 3, powdery mildew × 2 |
| Grape (*Vitis vinifera*) | 8 | 8 | Black rot × 1, downy mildew × 3, powdery mildew × 4 |
| Tomato (*Solanum lycopersicum*) | 8 | 8 | Early blight × 1, late blight × 1, leaf mold × 1, Septoria leaf spot × 2, powdery mildew × 3 |

## Provenance and selection

- The source material consists of individual citizen-science observations posted between 2022 and 2026. Each manifest row links the observation, the photo, the downloadable image and its public API record. Collection used the public observations API to search for the plants and associated pathogens. iNaturalist describes its observations as contributions to biodiversity science and conservation. [About iNaturalist](https://www.inaturalist.org/pages/about)
- This project defined the binary question, the six equally sized crop-by-label groups, the inclusion criteria and the labels for the selected photographs. Both labels came from the same observation platform. No Kaggle data, benchmark releases, competition manifests or preassigned machine-learning splits were used to build this set.
- Selection used the source record and visual inspection of candidate images, including larger versions of shortlisted photos. Review favored identifiable foliage across different backgrounds and shooting distances. Scenes with only fruit, stems or microscopy, unclear host identity, or ambiguous focal-leaf symptoms were excluded. The review was AI-assisted. The project classifier's outputs played no part in selection or labeling.
- All 48 observations had Research Grade status at collection and at least two distinct current identifiers supporting the recorded species. For a plant observation the community identification supports the crop. For a pathogen observation it supports the pathogen. The health label was assigned separately to the individual photograph. [iNaturalist data quality assessment](https://help.inaturalist.org/en/support/solutions/articles/151000169936)

## How to read the labels

**0, apparently healthy.** The observation identifies the target crop and the focal leaves show no clear infectious disease symptoms at the available resolution. A small tear, isolated chewing hole, reflected light or dead vegetation in the background can occur. Infection without visible signs cannot be assessed from a photograph.

**1, diseased.** The observation identifies a pathogen, a host field or the observer's notes identify the target crop, and disease signs or symptoms are visible on the selected leaf. The manifest records the host evidence and the visible cue separately. These are field identifications with AI-assisted review. No additional laboratory testing or independent plant-pathologist review was performed for this collection.

The binary task includes diseases beyond the named training categories. Twelve diseased images show a disease type listed for that crop in the repository's training manifest (apple 6, grape 1, tomato 5). Twelve show a disease type absent from that crop's training labels (apple 2, grape 7, tomato 3). See `subtype_in_training` and `training_disease_type` for the mapping. Public contributions, licensing, leaf visibility and the balanced design all affect the sample. The overall score describes these 48 photos. An error changes overall accuracy by 2.08 percentage points and accuracy within an eight-photo cell by 12.5 points.

## Independence checks

- Selected one photo per observation and per observer account. Each selected crop, observation date and coarse public location combination was unique. The 54 previous test observations with numeric iNaturalist IDs were checked separately. None of their observation IDs, photo IDs or observer accounts recur here.
- Checked all 48 files against each other and against all 18,970 training, 4,747 validation and 107 previous test images. Compared SHA-256 over actual file bytes and 64-bit dHash and pHash over EXIF-oriented images, including horizontal reflections. No identical file or candidate within Hamming distance 5 for dHash or 6 for pHash was found. A wider comparison to prior files at 10 for dHash or 12 for pHash returned seven pairs. Side-by-side review showed different pictures in all seven.
- The CSV fixes both sample membership and labels, and includes a SHA-256 digest for every downloaded file. Its SHA-256 is `e6bd03fc46053554068ef5cda64d37158db4eac90f9cae6d75d06cca2fbc9146`. Keep this version held out from model selection and threshold tuning.

## Files and photo permissions

Extract the archive at the repository root to preserve the relative paths. The split name for the existing `Leaves` loader is `final_evaluation`. The loader reads `relative_path`, `label` and `species` from the manifest. Each filename also contains the original photo ID. [Image labels, evidence, credits and licenses](../../metadata/final_evaluation.csv)

The 48 JPEGs preserve the bytes of iNaturalist's standard large renditions. Each file has its individual credit and license in the manifest. They comprise 28 CC BY 4.0, 4 CC BY-SA 4.0, 12 CC BY-NC 4.0 and 4 CC0 1.0 photographs. The 12 NC photos carry a noncommercial condition. Keep the manifest with the images when sharing them. [iNaturalist photo licensing](https://help.inaturalist.org/en/support/solutions/articles/151000173511-how-do-licenses-work-on-inaturalist-should-i-change-my-licenses-)

## Short methods paragraph for the course report

We designed a project-specific evaluation of visible foliar disease in apple, grape and tomato. We assembled 48 photos directly from individual iNaturalist observations, with eight apparently healthy and eight diseased examples per crop and one image per observer. AI-assisted review checked the focal leaves in each photo. Disease labels required visible foliar symptoms, a community-identified pathogen and source documentation of the host. Apparently healthy labels required a community-identified crop and no clear visible disease on the focal leaves. The images were screened against all prior project splits for duplicate and near-duplicate photos and were held out from model selection.
