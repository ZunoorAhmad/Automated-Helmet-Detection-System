# Held-out model comparison

**Completed.** ZIP and nested archive/payload checksums verified; all required checkpoints and metadata recovered. Test-only evaluation on75 images/137 objects (93 With Helmet,44 Without Helmet). No retraining, tuning or production changes.

## Common evaluation protocol

Protocol was saved and SHA-256 frozen before any model inference: `PROTOCOL.json`, hash `762f9e4f4b39f3868c2b785e4f46ecf91f2bfa4fbd46861f39fa5df8f51acd7c`. Same CPU process (AMD Ryzen7 5825U), Ultralytics8.4.250, Python3.10.11, torch2.7.1+cpu; batch1,640px,FP32,confidence0.001 for AP,NMS IoU0.7,max_det300. Only split=test was scored. Empty train/val staging directories satisfy framework YAML fields but contain no images; all model inputs come from copied test files. Framework cache writes stay in this new comparison directory.

P/R in the first tables are Ultralytics curve-summary values at its common max-mean-F1 point per model, not a newly chosen deployment threshold. AP uses the fixed protocol. A separate predeclared confidence0.25/IoU-match0.50 audit follows. Production confidence0.25/NMS0.45 remains untouched.

## Overall held-out results

| Model | Precision | Recall | mAP50 | mAP50-95 | Macro F1 | CPU median ms | CPU p95 ms | Pipeline FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolov8n | 75.01% | 84.24% | 76.65% | 43.13% | 78.80% | 50.93 | 73.68 | 17.83 |
| yolov8s | 71.71% | 82.18% | 78.29% | 44.70% | 76.38% | 118.19 | 235.94 | 7.27 |
| yolo11n | 78.30% | 75.38% | 74.14% | 43.23% | 76.76% | 52.75 | 118.55 | 15.56 |

## Per-class held-out results

| Model | Class | Precision | Recall | AP50 | AP50-95 | F1 |
|---|---|---:|---:|---:|---:|---:|
| yolov8n | With Helmet | 87.71% | 84.40% | 84.60% | 46.84% | 86.02% |
| yolov8n | Without Helmet | 62.31% | 84.09% | 68.71% | 39.42% | 71.58% |
| yolov8s | With Helmet | 83.49% | 87.10% | 86.82% | 50.80% | 85.25% |
| yolov8s | Without Helmet | 59.93% | 77.27% | 69.75% | 38.60% | 67.51% |
| yolo11n | With Helmet | 87.83% | 80.65% | 82.99% | 50.03% | 84.08% |
| yolo11n | Without Helmet | 68.78% | 70.11% | 65.30% | 36.44% | 69.44% |

## Predeclared fixed confidence audit

Confidence0.25,NMS0.7 as in the AP inference pass; filter saved predictions, then greedy class-independent IoU>=0.50 matching. No thresholds were adjusted after results. Wrong-class matches count as both FP for predicted class and FN for true class. Coordinates in saved YOLO predictions are rounded by the framework. These diagnostic P/R definitions differ from the curve summaries above.

| Model | Macro precision | Macro recall | Without Helmet precision | Without Helmet recall | Wrong With Helmet on Without Helmet |
|---|---:|---:|---:|---:|---:|
| yolov8n | 63.59% | 88.40% | 47.56% | 88.64% | 3 / 44 |
| yolov8s | 66.74% | 83.86% | 51.47% | 79.55% | 6 / 44 |
| yolo11n | 63.01% | 80.57% | 53.12% | 77.27% | 5 / 44 |

## Confusion matrices

Rows predicted, columns true; order With Helmet,Without Helmet,background. Matrices below use fixed confidence0.25 and IoU-match0.50. Background row means missed labels; background column means unmatched predictions. Low-confidence validator matrices are separately saved as SVGs and in comparison.json; their much higher FP counts must not be confused with application-confidence counts.

### yolov8n

| Predicted / True | With Helmet | Without Helmet | Background |
|---|---:|---:|---:|
| With Helmet | 82 | 3 | 18 |
| Without Helmet | 2 | 39 | 41 |
| Background | 9 | 2 | 0 |

[Validator matrix](evaluations/yolov8n/confusion_matrix.svg) / [Normalized validator matrix](evaluations/yolov8n/confusion_matrix_normalized.svg)

### yolov8s

| Predicted / True | With Helmet | Without Helmet | Background |
|---|---:|---:|---:|
| With Helmet | 82 | 6 | 12 |
| Without Helmet | 2 | 35 | 31 |
| Background | 9 | 3 | 0 |

[Validator matrix](evaluations/yolov8s/confusion_matrix.svg) / [Normalized validator matrix](evaluations/yolov8s/confusion_matrix_normalized.svg)

### yolo11n

| Predicted / True | With Helmet | Without Helmet | Background |
|---|---:|---:|---:|
| With Helmet | 78 | 5 | 24 |
| Without Helmet | 2 | 34 | 28 |
| Background | 13 | 5 | 0 |

[Validator matrix](evaluations/yolo11n/confusion_matrix.svg) / [Normalized validator matrix](evaluations/yolo11n/confusion_matrix_normalized.svg)

## Interpretation and integration candidate

YOLOv8s is the candidate under the predeclared primary mAP50-95 criterion:44.70%, compared with43.23% YOLO11n and43.13% YOLOv8n. It also has the highest overall AP50. It is not strongest on every measure:YOLOv8n has higher curve-summary Without Helmet recall84.09% versus77.27%, higher Without Helmet AP50-95 39.42% versus38.60%, and lower CPU median latency50.93ms versus118.19ms. At fixed confidence0.25, its Without Helmet recall is88.64% versus79.55%; both have false positives and annotation-dependent errors.

For the university requirement, only the two YOLOv8 candidates satisfy the requested architecture; YOLO11 is an historical comparator. No existing model-selection record or production checkpoint was changed. INTEGRATION_CANDIDATE.json nominates YOLOv8s for a separately approved integration phase, not automatic deployment. Live indoor accuracy was not tested here; outdoor dataset AP cannot establish reliable webcam wearing detection.

Because the requested held-out comparison is being used to identify a model, it becomes selection evidence. It is not an independent final generalization estimate after that choice; the same test split was already used historically for YOLO11. Do not tune weights/thresholds or claim a new unbiased final test from these data. Future webcam evaluation requires independent sessions.

## Timing limits

Each model received5 warmups and30 measured batch1 predictions on identical sorted test images; model order rotated across frames. Timing covers preprocessing,predict and postprocess from decoded PIL frames, excluding decode/network/UI. FPS is1000/mean latency, not1000/median and not webcam/display FPS. Latency measurements are a short local CPU sample, not hardware-independent speed claims. All use the same runtime; the historical Kaggle/GPU YOLO11 scores/timings remain in their original report. The new YOLO11 numbers differ slightly from its historical official scores because this is a separately recorded common CPU/FP32/batch1 protocol; historical figures are not overwritten.

## Recovery, hashes and preservation

Source archive:`submission/YOLOv8_COMPLETE_20261229T213751Z_6846b928.zip`, verified SHA-256 `d0947e7645e79fbbcc1cc9dbd1d52784b6cb84fd9add96c88a5c3031d997dfdb`. Recovered checkpoint,CSV,args,logs and metadata are under recovered/yolov8n and recovered/yolov8s. Existing canonical checkpoints remain in models/experiments; all candidate paths/hashes are recorded in PROTOCOL.json.

| Model | Best checkpoint SHA-256 |
|---|---|
| yolov8n | `d3f4b718daaa9623b48ca71abc47b355e2bc06bc2ab9a376391fd0cb652e66d6` |
| yolov8s | `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd` |
| yolo11n | `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242` |

Protection verification: 1126 original files unchanged, including frozen dataset, original YOLO11 final-evaluation records and application/shared/frontend source. Protocol hash unchanged. Original canonical YOLOv8 best checkpoint hashes also match recovered bytes.

Non-blocking warning: Ultralytics deprecates half=False in favor of quantize; the common FP32 setting was retained for every model. No inference or comparison failed, and no package installation was needed. Nine focused evaluator tests passed before test inference.

## Files and reproduction

- comparison.json: full metrics,per-class results,numeric matrices,timing,preservation status.
- PROTOCOL.json / PROTOCOL.sha256: settings fixed before inference.
- test_inputs.json: exact75-image manifest subset.
- evaluations/<model>/: raw predictions,curves,confusion matrices.
- INTEGRATION_CANDIDATE.json: candidate path/checksum and pending integration checks.
- recovered/: exact extracted training artifacts and historical validation comparison.

The performed command used scripts/evaluate_held_out_comparison.py --authorize-held-out --output docs/validation/yolov8/held_out_comparison_20261230_030252. Source SHA-256 is frozen in PROTOCOL.json. Do not rerun to tune or replace the recorded results.
