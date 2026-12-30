# YOLO11n baseline validation analysis

**Experiment** `yolo11n_cloud_v2_baseline_20261221_r01`  
**Dataset** Frozen Cloud v2 validation split, 76 images and 139 labeled objects  
**Outcome** 87 epochs completed. Early stopping triggered after 20 epochs without a better score. The best checkpoint came from epoch 67.

YOLO11n is suitable as the project baseline and as a demonstration candidate. Its validation recall, small-object misses, and crowded-scene errors justify a controlled YOLO11s comparison before choosing the final model. Validation results alone cannot establish reliability for unattended use.

## Integrity and experiment configuration

| Artifact | Verified SHA-256 |
| --- | --- |
| `best.pt` | `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242` |
| `last.pt` | `780bf451763a57c98eb0b154c638d2e4639088bdcf4c934e81fccd6612f491dd` |
| Experiment export ZIP | `d4604d7ec24baea958b329358982ce55d443291e8e94f102af129c06ba162843` |
| Frozen dataset manifest | `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99` |
| `results.csv` | `cdfcb150d6ae49d47e6f3c6b2c275822f8a24f11c7f3ecbfeffeb6a977687381` |
| `args.yaml` | `490fcc3a0c333838fb9a44cbb2056734cf438b38317d404c944c3b50b2d6c28e` |

The ZIP passed its archive integrity check. Its checkpoints, CSV, and argument file matched the local files and experiment metadata. The archived validation metrics matched the local metrics file byte for byte. Its `checkpoint_sha256` equals both the recorded and actual `best.pt` hash. The archived training and validation dataset YAMLs contain train and validation paths. All 76 validation image and label pairs also matched their checksums in the frozen manifest.

`args.yaml` records fresh official YOLO11n initialization, AdamW, 640 px input, up to 100 epochs, patience 20, initial LR 0.001, final LR factor 0.01, weight decay 0.0005, seed 42, two workers, deterministic mode, and AMP requested. AutoBatch was requested with `batch: -1`. Completion metadata records effective batch **54** and **AMP active** on Tesla T4 GPU 0. Training augmentation included HSV changes, rotation up to 8°, translation, scaling, horizontal flips, and mosaic. The separate validation used batch 4 on the same GPU model.

Sources within the experiment folder are [experiment metadata](../../../models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/experiment.json), [training arguments](../../../models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/args.yaml), [epoch results](../../../models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/results.csv), and [separate validation metrics](../../../models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/validation-metrics.json).

## Class-wise validation metrics

These are the saved Kaggle results from the separate evaluation of `best.pt`. All metrics are percentages. The overall row uses the evaluator's class averages.

| Class | Labeled objects | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| With Helmet | 91 | 76.63% | 72.08% | 80.72% | 49.04% |
| Without Helmet | 48 | 73.55% | 70.83% | 76.86% | 42.52% |
| Overall | 139 | 75.09% | 71.46% | 78.79% | 45.78% |

**Without Helmet** is weaker by **3.09 percentage points** in precision, **1.25 points** in recall, and **6.52 points** in AP50–95. The class has 48 validation objects, so a small number of detections can move its results appreciably. The AP50-to-AP50–95 decrease is 31.69 points for With Helmet and 34.34 points for Without Helmet. This indicates sensitivity to stricter localization criteria alongside the class and confidence errors seen in the image audit.

## Curves and confusion matrices

- The saved [precision–recall curve](BoxPR_curve.svg) reports 78.8% overall mAP50 and shows the lower AP50 for Without Helmet.
- The saved [F1 curve](BoxF1_curve.svg) marks peak average F1 of **73.5% at confidence 0.584**. This is an observed validation operating point.
- The [confusion matrix](confusion_matrix.svg) and [column-normalized matrix](confusion_matrix_normalized.svg) are from the separate Kaggle validation. Columns are true labels and rows are predicted labels. The evaluator uses candidate confidence 0.001 and match IoU 0.50. The many unmatched background-column candidates reflect this low-confidence diagnostic operating point. There is no true-negative background count in this detection matrix.

| Predicted ↓ / true → | With Helmet | Without Helmet | Background |
| --- | ---: | ---: | ---: |
| With Helmet | 80 (88%) | 2 (4%) | 442 (64%) |
| Without Helmet | 8 (9%) | 42 (87%) | 251 (36%) |
| Background | 3 (3%) | 4 (8%) | 0 |

At that operating point, 8 labeled With Helmet objects were classified as Without Helmet and 2 errors went in the other direction. Background-column counts and diagonal proportions answer a different question from the precision and recall in the metrics table.

## Image-level prediction audit

The verified `best.pt` was run locally against all 76 validation images with Ultralytics 8.4.250 and PyTorch 2.7.1+cpu. Predictions used 640 px square letterboxing, FP32 CPU inference, class-aware NMS at IoU 0.70, and an initial candidate confidence of 0.05. The diagnostic operating point is 0.584. At that point predictions were matched in confidence order to their highest-IoU unclaimed label at IoU ≥ 0.50. High-overlap wrong labels were counted separately. Unmatched same-class pairs with IoU from 0.20 to under 0.50 were flagged as poor localization. This audit provides reproducible examples and its own counts. Kaggle's aggregate metrics above came from its separate GPU evaluator.

At confidence 0.584, **96** objects matched correctly. There were **37** misses without an assigned detection, **5** class swaps, **1** localization error, and **25** unmatched predictions. Counting each class swap and the localization error as both a false negative and a false positive yields **43 label-based false negatives** and **31 label-based false positives**. Some unmatched predictions land on real helmeted people that have no matching annotation, so the false-positive count reflects the frozen labels.

| Validation subset | Correct / labeled | Matched recall |
| --- | ---: | ---: |
| All | 96 / 139 | 69.1% |
| Small, square root of box area <32 px after letterbox scaling | 7 / 18 | 38.9% |
| Other sizes | 89 / 121 | 73.6% |
| Crowded, at least four labels per image | 22 / 37 | 59.5% |
| Other scenes | 74 / 102 | 72.5% |

Size and crowd subsets overlap. There were six crowded images, and scene density is defined by recorded label count. Of the 37 unassigned misses at 0.584, 29 had a same-class candidate below the threshold with IoU ≥ 0.50 and eight had none at the 0.05 candidate floor.

| Confidence | Correct | Label-based false positives | Label-based false negatives | Micro precision | Micro recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.250 | 111 | 77 | 28 | 59.0% | 79.9% |
| 0.400 | 106 | 55 | 33 | 65.8% | 76.3% |
| 0.584 | 96 | 31 | 43 | 75.6% | 69.1% |
| 0.700 | 87 | 21 | 52 | 80.6% | 62.6% |

### Representative validation errors

| File | Visual finding and box evidence |
| --- | --- |
| `BikesHelmets662.png` | **False positive for the person-wearing task.** A helmet resting on the motorcycle was reported as With Helmet with confidence 0.869 and zero IoU with the lone person label. The nearby Without Helmet person was detected correctly. |
| `BikesHelmets236.png` | **Likely label omissions.** With Helmet detections at 0.872 and 0.841 cover two clearly helmeted cyclists behind the annotated lead cyclist. Both are unmatched by the frozen labels. |
| `BikesHelmets595.png` | **Likely label omission.** The 0.831 With Helmet box covers the helmeted passenger behind the labeled driver. Maximum IoU with the frozen label is 0.049. |
| `BikesHelmets411.png` | **False negatives in low light.** Both helmet labels were missed at 0.584. The nearer rider has a same-class candidate at 0.377 confidence and 0.839 IoU. The distant helmet, 16.8 px by the size proxy, has no same-class match at the 0.05 candidate floor. |
| `BikesHelmets438.png` | **Poor localization.** A Without Helmet prediction at 0.869 is tighter around the person's face than the reference box and reaches IoU 0.495. A separate With Helmet detection lands on an unworn helmet on the motorcycle. |
| `BikesHelmets513.png` | **Wrong helmet status.** A person wearing a headscarf is labeled Without Helmet and predicted With Helmet at 0.620 confidence and 0.798 IoU. |
| `BikesHelmets424.png` | **Ambiguous reference.** The unmatched With Helmet label covers a head wrapped in cloth. A helmet is difficult to establish from the image. Counted as a miss against the frozen label. |
| `BikesHelmets293.png` | **Small-object misses.** All three labeled objects are below the 32 px size cutoff and missed at 0.584. Two have lower-confidence, same-class candidates with IoUs 0.866 and 0.919. |
| `BikesHelmets351.png` | **Crowded-scene misses.** Five of nine labels matched. All four missed With Helmet labels had same-class candidates between 0.079 and 0.497 confidence, with IoUs between 0.752 and 0.934. |
| `BikesHelmets303.png` | **Crowded-scene misses and class confusion.** Four of eight labels matched. There were three misses and one Without Helmet label predicted as With Helmet at 0.603 confidence and 0.678 IoU. |

[Side-by-side annotated contact sheet](validation_error_examples.png) · [Machine-readable audit of all 76 images](validation_prediction_audit.json)

## Training and validation loss

| Epoch | Train box | Val box | Train classification | Val classification | Train DFL | Val DFL | Val mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.31061 | 2.12491 | 6.28252 | 7.39852 | 1.85000 | 1.70153 | 0.00146 |
| 20 | 1.25538 | 1.40367 | 0.88567 | 1.42078 | 1.19843 | 1.29466 | 0.33925 |
| 40 | 0.99876 | 1.50813 | 0.62163 | 1.10505 | 1.07171 | 1.35246 | 0.41164 |
| 67 | 0.83736 | 1.40678 | 0.50560 | 0.93266 | 0.99591 | 1.35792 | 0.45759 |
| 87 | 0.71241 | 1.43700 | 0.41292 | 1.03554 | 0.93470 | 1.37012 | 0.44538 |

Training losses continued to improve between epochs 67 and 87 while all three validation losses increased. Validation box loss reached its minimum at epoch 9 and validation DFL at epoch 31. Validation mAP50 peaked at epoch 68 (0.79892), while mAP50–95 peaked at epoch 67 (0.45759) and drove the checkpoint choice. The late train–validation divergence is consistent with diminishing generalization gains and supports reporting `best.pt`. Training-time augmentation and the different evaluation data also affect the loss gap. [Training curves](training_results.svg)

## Recorded inference timing

The Kaggle validation recorded **8.449 ms/image** for model inference, **0.363 ms/image** for preprocessing, and **1.312 ms/image** for postprocessing, around **10.124 ms/image** for those three stages combined. The evaluator also recorded **0.002 ms/image** in its loss timing field. Conditions were Tesla T4 GPU 0, batch 4, 640 px, and Ultralytics 8.4.250. These are batched validation timings. Laptop webcam latency and end-to-end throughput were outside this analysis.

## Recommendations

1. Use validated YOLO11n as the baseline and demo candidate. Compare YOLO11s on the same frozen validation split under separate authorization. Track AP50–95, Without Helmet recall, small/crowded matched recall, and matched-hardware latency. The current run provides a measured reference point for each of these.
2. Choose an operating threshold against the application's tolerance for missed cases. The validation audit gained 15 correct detections at 0.250 versus 0.584, with 46 additional label-based false positives. Inspect both classes at any candidate threshold, especially the miss cost for Without Helmet.
3. Record apparent annotation omissions and ambiguities for a separate review. The unlabeled cyclists and passenger, and the cloth-covered head labeled With Helmet, show how reference coverage can change measured errors. Keep the frozen dataset intact for comparisons.
4. Include unworn helmets, head coverings, low light, and distant riders in future validation reviews. If the application will run live on a laptop, measure end-to-end latency there. The T4 timing establishes the baseline only for the recorded setup.

No model training, held-out test evaluation, model-selection write, or changes to the frozen dataset or checkpoint files were performed during this analysis.

## Reproduce the image audit

From the project root in PowerShell using the existing demo environment.

```powershell
.\.venv-demo\Scripts\python.exe docs/validation/yolo11n_cloud_v2_baseline/audit_predictions.py
.\.venv-demo\Scripts\python.exe docs/validation/yolo11n_cloud_v2_baseline/render_examples.py
```
