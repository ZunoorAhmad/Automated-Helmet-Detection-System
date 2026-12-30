# Final model selection and held-out test

**Project** Automated Helmet Detection System Using Deep Learning  
**Selected checkpoint** YOLO11n baseline, epoch 67  
**Evaluation date** 27 December 2026  
**Test coverage** 75 frozen Cloud v2 images and 137 labeled objects

## Final selection

YOLO11n was selected using the 76-image validation split. It had higher AP across IoU thresholds, higher recall for Without Helmet, and lower measured inference latency. YOLO11s had higher overall precision and matched more small objects and more objects in crowded scenes at the shared diagnostic threshold. The crowded subset consisted of six validation images. Different early AMP update histories and separate Kaggle sessions limit conclusions about the architecture alone.

| Validation measure | YOLO11n | YOLO11s |
| --- | ---: | ---: |
| Overall precision | 75.09% | 77.23% |
| Overall recall | 71.46% | 69.05% |
| mAP50 | 78.79% | 72.86% |
| mAP50–95 | 45.78% | 42.97% |
| Without Helmet recall | 70.83% | 66.67% |
| Without Helmet AP50–95 | 42.52% | 37.38% |
| Small-object matches at confidence 0.584 | 7/18 | 8/18 |
| Crowded-scene matches at confidence 0.584 | 22/37 | 28/37 |
| Inference on Tesla T4 at batch 4 | 8.45 ms/image | 11.46 ms/image |

The selection was saved at **17:40:55 UTC** and verified by readback before opening test files. The successful Kaggle run reverified the frozen records and baseline export, checked the manifest and all image and label file hashes, and confirmed that the actual inference loader contained exactly the 75 manifest test images. Test inference began at **17:57:29 UTC** and finished at **17:57:33 UTC**. The train and validation paths in the experiment evidence excluded test. The manifest check found no known related-image group crossing splits. YOLO11n was the sole model scored on the held-out split. No thresholds, labels, weights, or deployment settings changed.

[Model-selection record](model_selection.json) · [Freeze receipt](selection_freeze.json) · [Evaluator gate](evaluator_selection.json) · [YOLO11n validation report](../yolo11n_cloud_v2_baseline/VALIDATION_ANALYSIS.md) · [YOLO11s comparison report](../yolo11s_cloud_v2_controlled/VALIDATION_ANALYSIS.md) · [Test preflight](held_out_test/preflight.json) · [Run start record](held_out_test/run-start.json)

## Held-out results

| Class | Labeled objects | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 137 | 79.21% | 75.55% | 74.24% | 43.31% |
| With Helmet | 93 | 86.56% | 80.65% | 82.95% | 50.08% |
| Without Helmet | 44 | 71.85% | 70.45% | 65.53% | 36.54% |

Overall precision and recall are Ultralytics class means at its reported operating point. AP integrates the precision–recall curve. Without Helmet AP50–95 was **13.54 percentage points** below With Helmet and **5.98 points** below its own validation result. Overall mAP50 and mAP50–95 fell **4.55** and **2.47 points** from validation. With Helmet AP50–95 rose **1.04 points**. These comparisons describe different samples of the same frozen dataset. The Without Helmet test estimate is based on 44 labels, and the test images alone provide limited evidence about deployment performance.

The run used Tesla T4 GPU 0, Ultralytics 8.4.250, PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13.16, 640 px, rectangular batching, batch 4, FP32 and zero workers. The unchanged validator used class-aware NMS at IoU 0.70, candidate confidence 0.001, and up to 300 candidates per image. No test-time augmentation was used. Measured times per image were **0.33 ms preprocessing**, **9.99 ms inference**, and **2.18 ms postprocessing**.

[Exact metrics and runtime](held_out_test/metrics.json) · [Precision–recall curve](held_out_test/plots/BoxPR_curve.svg) · [F1 curve](held_out_test/plots/BoxF1_curve.svg) · [Execution log](held_out_test/execution.log)

### Confusion matrix

The official matrix uses candidate confidence **0.001** and a match IoU of **0.50**. Rows are predictions and columns are reference labels. Parentheses show column-normalized values. The background column counts unmatched predictions, including weak candidates admitted by the diagnostic confidence floor. Object detection supplies no true-negative background count.

| Predicted ↓ / true → | With Helmet | Without Helmet | Background |
| --- | ---: | ---: | ---: |
| With Helmet | 84 (90.3%) | 4 (9.1%) | 416 (59.8%) |
| Without Helmet | 5 (5.4%) | 40 (90.9%) | 280 (40.2%) |
| Background | 4 (4.3%) | 0 (0.0%) | 0 |

[Confusion matrix SVG](held_out_test/plots/confusion_matrix.svg) · [Normalized matrix SVG](held_out_test/plots/confusion_matrix_normalized.svg) · [Counts and normalized values](held_out_test/confusion_matrix.json)

### Fixed-threshold errors

This audit reused the saved predictions from the metrics pass and applied the **pre-frozen confidence of 0.584** and **match IoU of 0.50**. There were **106 correct matches**, **27 missed labels without an assigned detection**, **4 class swaps**, and **20 unmatched predictions**. This yields **31 label-based false negatives** and **24 label-based false positives**. The audit found zero assigned same-class localization errors in the IoU range 0.20 to under 0.50. Small objects are labels with a scaled square root of box area under 32 px. Crowded images have at least four labels.

| Subset | Correct / labeled | Match rate |
| --- | ---: | ---: |
| All | 106/137 | 77.37% |
| With Helmet | 75/93 | 80.65% |
| Without Helmet | 31/44 | 70.45% |
| Small objects | 1/6 | 16.67% |
| Crowded scenes, six images | 21/28 | 75.00% |

| Image | Observed error |
| --- | --- |
| `BikesHelmets586.png` | A With Helmet prediction at 0.901 covers a helmeted motorcycle passenger with no overlapping label. The image suggests a label omission. |
| `BikesHelmets756.png` | The model missed the helmet label on a cyclist posed sideways. No same-class candidate reached IoU 0.50 at the saved candidate floor. |
| `BikesHelmets78.png` | A Without Helmet prediction at 0.886 and IoU 0.850 disagrees with the With Helmet label. The person appears bare-headed and is holding a helmet, suggesting a class-label error. |
| `BikesHelmets235.png` | Two helmet labels were missed. The smaller distant cyclist's box measures 20.0 px by the audit size proxy. |
| `BikesHelmets557.png` | Four of five labels matched in a crowded scene. The missed Without Helmet label had a 0.434 confidence candidate at IoU 0.733. |
| `BikesHelmets692.png` | A With Helmet prediction at 0.900 covers a helmeted cyclist without a corresponding label. The image suggests a label omission. |
| `BikesHelmets721.png` | The helmet label on a motorcyclist was missed at the fixed setting. A candidate reached IoU 0.833 at confidence 0.392. |

The error counts use the frozen labels and include disagreements that may reflect annotation errors. The visual observations were recorded after scoring. The measures above use the original annotations throughout.

[Visual contact sheet](held_out_test/error_examples.png) · [Representative errors JSON](held_out_test/representative_errors.json) · [Full fixed-threshold audit](held_out_test/error_audit.json) · [Same-pass predictions](held_out_test/test_predictions.json)

## Reproducibility and execution record

| Artifact | Verified SHA-256 |
| --- | --- |
| Selected `best.pt` | `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242` |
| Frozen dataset manifest | `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99` |
| Frozen model-selection record | `65caaad77ffd0e1b48a937711aa8f491fa24c589307cb96e6137c294d1ed4769` |
| Downloaded Kaggle output ZIP | `ecb2ffdd831779291d82128025cf0ee10912dd8f2f12e325cccd9fb8780d57e8` |

Kaggle's batch submission produced no worker status or output. The scoring run completed in private interactive session **389086915**. An initial interactive setup passed the integrity checks and stopped when the logging code queried an obsolete Ultralytics field. It stopped before model warm-up or test scoring. The corrected code records the runtime precision after Ultralytics sets its defaults, and the resulting pass scored each test image once. Its outputs were retrieved and verified locally. Kaggle's read-only dataset mount prevented a label-cache write.

The local notebook reproduces the corrected interactive cell. The private Kaggle notebook link identifies the session's parent. The local ZIP is the verified output of the completed interactive run. The error analysis uses the saved predictions and can be run independently of model inference by executing `analyze_test_errors.py` with the project Python environment in a fresh reproduction folder containing the scoring artifacts.

[Checkpoint](../../../models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt) · [Dataset manifest](../../../data/processed/helmet_detection_cloud_v2/manifest.json) · [Reproducibility metadata](reproducibility.json) · [Local scoring notebook](Kaggle_Final_Test.ipynb) · [Scoring source](run_final_test.py) · [Error analysis source](analyze_test_errors.py) · [Pre-scoring setup log](pre-scoring_attempt.log) · [Verified Kaggle output ZIP](held_out_test_export.zip) · [Private Kaggle notebook](https://www.kaggle.com/code/zunoorahmad19/helmet-yolo11n-cloud-v2-final-test-20261227)
