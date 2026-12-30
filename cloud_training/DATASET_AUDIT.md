# Dataset audit and proposed cloud split

The local source is `archive.zip`, processed into `data/processed/helmet_detection`. The baseline training copy is `runs/helmet_demo_bv7emcxe/data`. The baseline run configuration records YOLO11n, five CPU epochs, 320 px, batch 8, and seed 42. The local archive's `BikesHelmets` filenames and image count match [Bike Helmets Detection by brendan45774](https://www.kaggle.com/datasets/brendan45774/bike-helmets-detection), whose listing credits MakeML. Use that provenance for this experiment. The `andrewmvd/helmet-detection` URL in the brief was not used to build this split.

## Verified counts

| Dataset | Split | Images | Label files | Objects | With Helmet | Without Helmet |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cleaned source | Train | 532 | 532 | 1,008 | 664 | 344 |
| Cleaned source | Validation | 152 | 152 | 301 | 216 | 85 |
| Cleaned source | Test | 77 | 77 | 142 | 82 | 60 |
| CPU baseline | Train | 375 | 375 | 726 | 482 | 244 |
| CPU baseline | Validation | 112 | 112 | 211 | 145 | 66 |
| CPU baseline | Test | 48 | 48 | 80 | 54 | 26 |
| Proposed cloud v1 | Train | 373 | 373 | 715 | 479 | 236 |
| Proposed cloud v1 | Validation | 81 | 81 | 151 | 101 | 50 |
| Proposed cloud v1 | Test | 81 | 81 | 151 | 101 | 50 |

In the cleaned source and CPU baseline, every image had a matching readable label file and every label had an image. There were zero unreadable images, empty labels, invalid boxes, and out-of-bounds boxes using a `1e-6` tolerance for six-decimal rounding. Both YAML files map `0 = With Helmet` and `1 = Without Helmet`. The baseline images and labels are byte-for-byte copies of the corresponding retained cleaned source files.

## Duplicate and leakage findings

| Check | Cleaned source | CPU baseline |
| --- | --- | --- |
| Byte-identical groups | 90 total, 44 across splits, 46 within one split | 0 |
| Identical decoded RGB groups | 91 total, 45 across splits, 46 within one split | 0 |
| Candidate near-duplicate pairs | 41 total, 19 across splits, 22 within one split | 8 total, 3 across splits, 5 within one split |

All 91 exact decoded-pixel groups contain differing label tuples. This can include coordinate or object-selection differences and does not establish that every group has a class conflict. The proposed dataset follows the baseline exclusion policy for those groups, retaining 535 images and excluding 226 files from the new copy. The source files remain available for future annotation adjudication.

The near-duplicate screen uses grayscale pHash and dHash, including horizontally mirrored comparisons. A candidate must be within Hamming distances 10 and 12 in the same orientation. The strong tier uses 6 and 8. All 41 pairs fell in the strong tier. The eight CPU baseline pairs had distance zero on both perceptual hashes, despite differences in decoded pixels. Matching hashes are candidates for review and do not establish identical annotations or a shared capture event.

Cross-split CPU baseline pairs to review first:

- `train/BikesHelmets558.png` and `val/BikesHelmets8.png`
- `train/BikesHelmets693.png` and `val/BikesHelmets648.png`
- `val/BikesHelmets344.png` and `test/BikesHelmets514.png`

The complete candidate list is in `audit.json`. A human should verify related scenes and annotation consistency. Crops, occlusions, different camera angles, and less similar frames can escape this screen. Add confirmed links using `--related` and regenerate into a new version if review discovers missing groups.

## Split decision

The proposed split uses seed 42 and targets 70/15/15 while balancing image and per-class object counts. Detected relationships are grouped before partitioning, including links through images excluded as exact duplicates. The 535 retained images fall into 527 groups, with a maximum of two retained images in a group. No flagged pair crosses the proposed splits.

Treat v1 as a proposal until manual review is complete. Once approved, freeze `manifest.json` and use the same split and image size for both experiments. The new test split is held out for these new runs, but 47 of its 81 images were in the old demo model's training split. It is therefore unsuitable as an unseen comparison for the existing demo checkpoint. Initialize the new models from official pretrained YOLO11 weights.

## Pre-authorization review

The [contact sheet](review/flagged-pairs.png) shows all eight retained pairs, their original and proposed splits, and their label counts. All pairs visually share the same scene and stay in the same assigned group. Three pairs are in validation and five are in test. Five pairs differ in class counts: 11/97, 18/233, 415/530, 558/8, and 693/648. Inspect their boxes and agree whether to reconcile the labels or use one representative per scene before freezing the evaluation sets. Repeated scenes in one split can give those scenes extra weight even with no cross-split leakage.

A second screen compared all 142,845 unordered pairs of retained images. It used cosine correlation of per-channel mean-centered 40×40 RGB descriptors, comparing full images with full, mirrored, and 5%/10% center-cropped views in both directions. No additional pair passed 0.86. This global image check can still miss shared scenes with substantial reframing or viewpoint change. The [machine-readable review](review/review.json) records the threshold and results.

The source and cloud files were verified against the 761-row assignment manifest. Of the 764 original images, the original cleanup excluded three XMLs with zero objects (35, 459, 735), and the cloud preparation excluded 226 files from 91 exact decoded-pixel groups with differing annotations. The cloud split retains 535 images and 1,017 objects (681 With Helmet, 336 Without Helmet).
