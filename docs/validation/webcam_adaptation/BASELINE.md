# Verified pre-adaptation baseline

30 December 2026. Source: inspected local implementation and existing reports; no new training or held-out evaluation.

## Production and runtime

Ultralytics YOLO11n two-class detect checkpoint:
`models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt`.
Verified SHA-256: `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242`.
Loaded checkpoint names directly:0 With Helmet,1 Without Helmet. Source metadata and training config identify YOLO11n; checkpoint task/names checked at load. Shared `src/helmet_detection.py` predicts at640/conf0.25/IoU0.45/device CPU, retains one model, and verifies default checkpoint bytes. FastAPI loads it in backend/main.py lifespan; desktop scripts/run_helmet_demo.py uses the same service. HELMET_WEIGHTS or desktop --weights can override a path but have not been changed.

Local environment measured now: Python3.10.11, torch2.7.1+cpu, Ultralytics8.4.250, OpenCV5.1.0.95; CUDA unavailable, zero CUDA devices; Windows reports AMD Radeon (TM) Graphics. No local NVIDIA GPU can be used by the installed runtime. This does not establish cloud GPU availability. No dependency installations performed.

The physical camera read-only check succeeded at640x480 and released the camera, saving zero images. Full human-operated manual-save workflow remains to be exercised by the student; tests exercise real PNG encode/decode and mocked key/camera paths. Collector is src/webcam_collection.py with scripts/capture_webcam_adaptation.py; it reuses the existing src.webcam.open_default_camera helper. The inference-oriented WebcamSession itself annotates images and is deliberately not used to produce raw collection data.

## Existing data and training

Raw archive.zip contains the earlier Pascal VOC dataset (764 images/1451 objects per project evidence). Dataset modules under src/dataset convert to YOLO normalized labels, repair verified /1000 corrupt coordinates and exclude3 empty annotations. The old cleaned/prototype datasets remain separate and retain their documented historical duplicate limitations. No originals were changed.

Final frozen Cloud v2 has524 images/991 objects (663 WH/328 NH), with373 train,76 validation,75 held-out test. Manifest verified SHA-256: b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99. Current inspection verified every TRAIN and VALIDATION image/label checksum at its final split path: train373 images,479 WH/236 NH objects; val76 images,91 WH/48 NH. Held-out counts are provenance metadata; no held-out scoring occurred. Manifest rows with split=null represent excluded candidates, not extra dataset images. New adaptation data must use its own manifest.

Original training config cloud_training/config.yaml:640,max100epochs,patience20,AutoBatch,AdamW lr0.001/lrf0.01,weight_decay0.0005,seed42,AMP/deterministic,2workers, moderate HSV/rotation/scale/translation,flip and mosaic. Existing cloud_training/train.py and Kaggle_Training.ipynb use official-initialization/recovery guards and frozen split validation. evaluate.py gates final-test use. Their current checks must not be relaxed for adaptation.

YOLO11n baseline experiment:87 epochs,best67; selected after YOLO11s comparison. Official validation values from saved VALIDATION_ANALYSIS.md (not newly recomputed):

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| With Helmet |76.63%|72.08%|80.72%|49.04%|
| Without Helmet |73.55%|70.83%|76.86%|42.52%|
| Overall |75.09%|71.46%|78.79%|45.78%|

These are original-validation results, not webcam metrics. Existing model-selection and official held-out records under docs/validation/final_model are preserved and are not reused as new adaptation selection results. YOLO11s artifacts are preserved under models/experiments/yolo11s_cloud_v2_controlled_20261227_r01.

## Webcam failures and temporal layer

frontend/src/temporal.js associates boxes independently of class by overlap, retains up to5 confidence/recency-weighted observations, requires at least3 consistent observations, marks conflicts Uncertain, resets stale/missing tracks and cannot fix repeated wrong predictions. LivePage.jsx defaults640,JPEG85,180ms and uses it only for webcam display. Shared inference, image-upload mode and raw confidences remain unchanged.

Latest documented physical sequences ran5.42-5.47FPS. A worn helmet produced a correct stable result after~411ms. Held-helmet conflicting detections were Uncertain. Bare-head sequences still produced stable wrong With Helmet classifications; re-entry also produced a stable error. Earlier raw-mode80ms interval measured~11FPS; different scenes/settings prevent interpreting this as a speed/accuracy comparison. Same captured frame matched direct inference and image/frame APIs. See docs/application_verification/live_optimization/EMERGENCY_LIVE_FIX_REPORT.md and its retained evidence. These are qualitative development examples, not an independent annotated webcam validation benchmark.

No reviewed adaptation images or annotations exist yet; no webcam validation precision/recall/AP or reliable bare-head FP/helmet FN rates can be reported. The newly prepared manifest explicitly records training_ready=false. Collection targets are plans, not collected counts. Existing diagnostic images are development evidence; do not quietly promote them into unseen validation.

## Readiness

NOT READY for fine-tuning: collect and review data, freeze session-separated split, verify an actual GPU/recovery destination and implement/review a separate gated adapter. No production behavior changed. See DATA_COLLECTION_GUIDE.md, EXPERIMENT_PLAN.md and configs/webcam_adaptation_v1.yaml. Final preservation/test results are in VERIFICATION.json.

Final checks:87 Python tests passed (79 existing +8 new);16 focused camera/capture tests passed. 6385 protected files, including raw archive, processed datasets, model/evaluation artifacts and production camera/inference/UI source, matched their pre-task SHA-256 values. Checkpoint hash still matches. No existing project files were modified.
