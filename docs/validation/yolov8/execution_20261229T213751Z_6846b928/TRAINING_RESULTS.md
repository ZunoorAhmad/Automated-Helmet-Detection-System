# Actual YOLOv8 cloud training results

Kaggle reports COMPLETE. Real YOLOv8n then YOLOv8s training, validation comparison and export all finished. No held-out test evaluation or production integration occurred.

Notebook: https://www.kaggle.com/code/zunoorahmad19/helmet-yolov8n-and-yolov8s-cloud-v2-training

Ultralytics8.4.250 installed in Kaggle. Existing torch2.11.0+cu130,torchvision0.26.0+cu130,torchaudio2.11.0+cu130 retained. CUDA13.0 and actual CUDA NMS smoke passed. Two Tesla T4s were available; both experiments ran sequentially on GPU0, batch8, AMP active. Existing configurations and frozen Cloud v2 were preserved. Both stopped by patience10, not an execution failure.

## Best-checkpoint validation results

76 original validation images,139 objects. These are not held-out test scores. Validation:640,batch1,conf0.001,NMS IoU0.7,max_det300. F1 is macro mean of class harmonic P/R at the validator operating point.

| Model | Completed epochs | Best epoch | Precision | Recall | mAP50 | mAP50-95 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolov8n | 35 / 50 | 25 | 70.14% | 72.17% | 75.01% | 44.35% | 70.87% |
| yolov8s | 40 / 50 | 30 | 71.54% | 76.09% | 75.97% | 45.08% | 73.75% |

| Model | Class | Precision | Recall | AP50 | AP50-95 | F1 |
|---|---|---:|---:|---:|---:|---:|
| yolov8n | With Helmet | 78.10% | 71.43% | 79.90% | 49.43% | 74.61% |
| yolov8n | Without Helmet | 62.19% | 72.92% | 70.13% | 39.28% | 67.13% |
| yolov8s | With Helmet | 76.29% | 81.34% | 82.26% | 51.85% | 78.74% |
| yolov8s | Without Helmet | 66.80% | 70.83% | 69.68% | 38.30% | 68.76% |

## Artifacts and verification

Final ZIP: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\submission\YOLOv8_COMPLETE_20261229T213751Z_6846b928.zip`.
Size: 62564693 bytes. SHA-256: `d0947e7645e79fbbcc1cc9dbd1d52784b6cb84fd9add96c88a5c3031d997dfdb`.
Sidecar: same path plus .sha256. Outer/nested ZIP CRC, archive SHA-256 and every exported payload hash passed after local download.

Checkpoint and run locations:

- yolov8n: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\models\experiments\yolov8n_cloud_v2_20261229T213751Z_6846b928`. Best: `training/weights/best.pt`, SHA-256 `d3f4b718daaa9623b48ca71abc47b355e2bc06bc2ab9a376391fd0cb652e66d6`. Last: `training/weights/last.pt`, SHA-256 `6411a19ceb8e70cbce0df7c87dc87b0037759c7ad782ceca1f5b9a87e0299295`.

- yolov8s: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\models\experiments\yolov8s_cloud_v2_20261229T213751Z_6846b928`. Best: `training/weights/best.pt`, SHA-256 `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`. Last: `training/weights/last.pt`, SHA-256 `1eeada0efc43904a3fcefc033eec0630b74912dc1082be55e1c34a6524ea45a6`.

Comparison artifacts: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\docs\validation\yolov8\yolov8_comparison_20261229T213751Z_6846b928`. Includes comparison.json/COMPARISON.md, per-class results, raw validation predictions, confusion and normalized matrices, PR/F1/P/R curves. Both run folders include results.csv, args.yaml, results.svg, logs, weights, source/environment and data provenance hashes. Full executed notebook and installation compatibility report are in this execution evidence directory.

## Warnings and scope

No notebook error outputs. Non-blocking Ray get_trial_id-outside-Trainer warning occurred. Optional faster-coco-eval was missing and automatic installation was disabled. The optional COCO/LVIS extra evaluation therefore did not run; reported P/R/AP/F1 are the completed internal Ultralytics DetMetrics.box validation results. No claim is made for unavailable extra COCO size-specific scores. The requested per-class metrics, matrices, curves and comparisons were generated. No configuration changes or retraining were used to address these non-blocking notices.

These experiments do not establish improved webcam accuracy. No final model was selected or deployed. Frozen YOLO11 checkpoint and original manifest hashes still match their expected values; existing official evaluation records remain untouched. EXECUTION_SUMMARY.json records final losses, checkpoint hashes and preservation checks. The installation report is an earlier pre-training snapshot; its training_started=false does not describe the completed experiment status.
