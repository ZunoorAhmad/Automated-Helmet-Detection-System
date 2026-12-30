# Final submission guide

## Project and purpose

**Automated Helmet Detection System Using Deep Learning** predicts two visible head categories: **0 = With Helmet**, **1 = Without Helmet**. Manual observation of helmet wearing is repetitive and can miss events. The project demonstrates automatic localization and classification in uploaded images and laptop-camera frames. It is an academic prototype supporting visual review; it does not certify safety compliance, identify people, or automatically enforce rules.

The objectives are to prepare reproducible annotations and splits, demonstrate required preprocessing, train and compare two YOLOv8 sizes, report measured results, and integrate the selected checkpoint into browser and desktop interfaces. Classification errors remain visible and documented.

## Scope and technology

| Component | Actual implementation |
|---|---|
| Browser interface | React 19 / Vite 7; image upload, live camera, session History, Model info |
| API | FastAPI / Uvicorn; Pillow decoding and validated image/frame uploads |
| Inference | Python, Ultralytics 8.4.250, PyTorch; shared `src/helmet_detection.py` |
| Desktop | Tkinter, Pillow, OpenCV camera acquisition; `scripts/run_helmet_demo.py` |
| Preparation | Pascal VOC parsing, YOLO conversion, validation and prototype preprocessing modules |
| Training | Separate Kaggle YOLOv8n and YOLOv8s experiments; Tesla T4 GPU 0 |
| Storage | Files and in-memory session history; no implemented database |

There is no video-file upload pipeline, identity recognition, persistent user/account system, alert system, or verified fastening/certification check. Webcam frames are processed continuously; this does not imply video-file support. Image history is tab memory (maximum 30), lost on reload. Live counts are current detections/repeated observations, not counts of unique people.

## Dataset source and provenance

The recorded source is [Kaggle Bike Helmets Detection](https://www.kaggle.com/datasets/brendan45774/bike-helmets-detection), with MakeML attribution recorded in project metadata. This is the project's recorded source, not a newly verified download receipt. Preserve source attribution and check redistribution terms before distributing full data. Raw `archive.zip` remains immutable.

Raw data: 764 PNG images, 764 Pascal VOC XML files, 1,451 annotated objects. Seventeen severely corrupted coordinate sets were repaired in the derived preparation using the previously verified division-by-1000 rule. Three genuinely empty annotations were excluded, producing 761 cleaned images. No repairs are performed by this documentation phase.

The earlier prototype has its own preparation/split/augmentation history. It must not be confused with the smaller dataset used to train the final models. Historical duplicate-content leakage in the older processed split remains documented. Cloud v2 is the separate conservative, reviewed, frozen training baseline: ambiguous duplicate variants were excluded; reviewed related-scene groups were kept within one split. This is not a claim that every possible semantic near-duplicate or annotation error has been eliminated.

Frozen manifest: `data/processed/helmet_detection_cloud_v2/manifest.json`.
SHA-256: `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99`.

| Split | Images | With Helmet objects | Without Helmet objects | Objects |
|---|---:|---:|---:|---:|
| Train | 373 | 479 | 236 | 715 |
| Validation | 76 | 91 | 48 | 139 |
| Test | 75 | 93 | 44 | 137 |
| Total | 524 | 663 | 328 | 991 |

This class imbalance can favor helmet-wearing examples; per-class recall and precision matter. These are object counts, not counts of unique people or sessions.

## Annotation and preprocessing

`src/dataset/voc.py`, `validation.py`, `conversion.py` and `preparation.py` validate image/XML relationships and convert VOC pixel boxes to YOLO text. Each non-empty label row is `class_id x_center y_center width height`, with the four geometry values normalized by image width/height to [0,1]. Class order is preserved. For example, x_center = (xmin+xmax)/(2*image_width). This is **coordinate normalization**, separate from pixel normalization.

`src/dataset/prototype_preprocessing.py` demonstrates 640x640 aspect-preserving letterbox resizing: scale the image, pad the remaining area, and transform boxes consistently. Saved PNGs remain 8-bit images. `normalize_pixels` performs float32 pixel / 255.0 in memory; normalized float arrays are not claimed to be saved as PNGs. Illustrative augmentation includes horizontal flip, rotation, brightness changes and scaling with transformed boxes. Augmentation is for training, not validation/test. The final Ultralytics training applies its separately recorded online recipe below; offline prototype images are not the 524-image cloud dataset.

The final notebook contains actual image/annotation inspection and original-versus-letterbox/augmentation outputs. Preprocessing displays annotations; that display is not model detection.

## YOLOv8 and the controlled comparison

YOLO is a single-stage object detector: it predicts object locations and classes in one detection network. YOLOv8 uses a feature-extraction backbone, a neck combining information at multiple scales, and detection heads that estimate boxes and classes. It uses an anchor-free, decoupled detection head. This project uses Ultralytics implementations rather than designing a new neural architecture.

YOLOv8n is the smaller nano variant; YOLOv8s has greater capacity and CPU cost. Comparing both with the same frozen split and recipe tests the accuracy/speed tradeoff. Transfer learning starts from official generic `yolov8n.pt` and `yolov8s.pt`, then learns the two helmet classes. Neither experiment starts from the older helmet demo weights. YOLO11 remains a preserved historical baseline; YOLOv8 fulfills the project's later university implementation decision. A version number alone is not evidence of better accuracy.

## Actual training methodology and settings

Training and early stopping use only train and validation inputs; test inference is separate. Both models ran sequentially on Tesla T4 GPU 0, even though the Kaggle environment exposed two T4 GPUs. Recorded environment: Python 3.13.16, PyTorch 2.11.0+cu130, CUDA build 13.0, Ultralytics 8.4.250. Local CPU inference uses a different runtime and is not claimed bit-identical across hardware.

| Setting | Value |
|---|---|
| Input size / maximum epochs / patience | 640 / 50 / 10 |
| Batch / optimizer | 8 / AdamW |
| Initial LR / final LR factor / weight decay | 0.001 / 0.01 / 0.0005 |
| Seed / deterministic request / workers | 42 / True / 2 |
| Mixed precision / device | AMP enabled / GPU 0 |
| HSV h,s,v | 0.01, 0.25, 0.20 |
| Rotation / translation / scale | 5 degrees / 0.05 / 0.20 |
| Horizontal / vertical flip probability | 0.5 / 0 |
| Mosaic / close mosaic / mixup | 0.3 / final 10 epochs / 0 |
| Saving / plots / validation | Enabled |

YOLOv8n completed **35 epochs**, best at **epoch 25**. YOLOv8s completed **40 epochs**, best at **epoch 30**. Both stopped before the maximum through early stopping. Checkpoints, CSV curves, console logs, args and experiment metadata are preserved. Fixed seeds and deterministic settings aid reproducibility; they do not guarantee identical results across all CUDA/library/hardware combinations.

Original training evidence is at `models/experiments/yolov8{n,s}_cloud_v2_20261229T213751Z_6846b928/`. The actual executed GPU notebook is `docs/validation/yolov8/execution_20261229T213751Z_6846b928/Kaggle_YOLOv8_EXECUTED.ipynb` (view only; do not rerun enabled training during the viva).

## Validation results: 76 images, 139 objects

| Model | Precision | Recall | mAP50 | mAP50-95 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| yolov8n | 70.14% | 72.17% | 75.01% | 44.35% | 70.87% |
| yolov8s | 71.54% | 76.09% | 75.97% | 45.08% | 73.75% |


| Model / class | Precision | Recall | AP50 | AP50-95 | F1 |
|---|---:|---:|---:|---:|---:|
| yolov8n / With Helmet | 78.10% | 71.43% | 79.90% | 49.43% | 74.61% |
| yolov8n / Without Helmet | 62.19% | 72.92% | 70.13% | 39.28% | 67.13% |
| yolov8s / With Helmet | 76.29% | 81.34% | 82.26% | 51.85% | 78.74% |
| yolov8s / Without Helmet | 66.80% | 70.83% | 69.68% | 38.30% | 68.76% |


YOLOv8s leads the overall validation summaries, including AP50 and AP50-95, but not every class metric: Without Helmet recall is 70.83% for s versus 72.92% for n, and its class AP50-95 is also lower. Report both benefits and tradeoffs. Validation summaries are from the saved Kaggle comparison, not a new run.

Source: [validation comparison](../validation/yolov8/yolov8_comparison_20261229T213751Z_6846b928/COMPARISON.md).

## Common held-out comparison: 75 images, 137 objects

| Model | Precision | Recall | mAP50 | mAP50-95 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| yolov8n | 75.01% | 84.24% | 76.65% | 43.13% | 78.80% |
| yolov8s | 71.71% | 82.18% | 78.29% | 44.70% | 76.38% |
| yolo11n | 78.30% | 75.38% | 74.14% | 43.23% | 76.76% |


| Model / class | Precision | Recall | AP50 | AP50-95 | F1 |
|---|---:|---:|---:|---:|---:|
| yolov8n / With Helmet | 87.71% | 84.40% | 84.60% | 46.84% | 86.02% |
| yolov8n / Without Helmet | 62.31% | 84.09% | 68.71% | 39.42% | 71.58% |
| yolov8s / With Helmet | 83.49% | 87.10% | 86.82% | 50.80% | 85.25% |
| yolov8s / Without Helmet | 59.93% | 77.27% | 69.75% | 38.60% | 67.51% |
| yolo11n / With Helmet | 87.83% | 80.65% | 82.99% | 50.03% | 84.08% |
| yolo11n / Without Helmet | 68.78% | 70.11% | 65.30% | 36.44% | 69.44% |


Source: [held-out comparison and protocol](../validation/yolov8/held_out_comparison_20261230_030252/COMPARISON.md). The older official YOLO11 report remains separate and unchanged; use the common comparison above when comparing all three under the same conditions.

Protocol: CPU FP32, image size 640, batch 1, AP candidate confidence 0.001, NMS IoU 0.7, max_det 300, no test-time augmentation or threshold tuning. P/R are standard validator curve summaries, not precision/recall measured at the application's confidence 0.25. AP integrates the precision-recall curve. mAP50 matches boxes at IoU 0.5; mAP50-95 averages AP across IoU 0.50 to 0.95 in 0.05 steps and is stricter about localization. Reported macro F1 is the mean of class F1 values, not the harmonic mean of already averaged P/R.

YOLOv8s has the highest overall common-test AP50 (78.29%) and AP50-95 (44.70%), consistent with the validation AP preference. YOLOv8n is faster and has higher Without Helmet recall (84.09% versus 77.27%) and higher macro F1. YOLO11n has the highest overall precision in this comparison. Therefore, s is an AP-based project choice, not an across-the-board winner or a guarantee of safer live behavior.

The authorized multi-model test comparison informed the final choice. Its estimates are consequently not a fresh independent assessment after selection; a future unbiased claim needs a new independent dataset. No further tuning, evaluation or changed historical metrics is performed in this phase.

## Confusion matrix and errors

Rows are predicted class; columns are true class; the final row/column is background. At the separately recorded audit point confidence 0.25, NMS IoU 0.7, matching IoU 0.5 with class-independent matching, YOLOv8s has:

| Predicted / true | With Helmet | Without Helmet | Background |
|---|---:|---:|---:|
| With Helmet | 82 | 6 | 12 |
| Without Helmet | 2 | 35 | 31 |
| Background | 9 | 3 | 0 |

Six bare-head ground-truth objects were assigned With Helmet; two helmet objects were assigned Without Helmet. The background row represents missed objects; the background column represents unmatched predictions. Thus wrong-class predictions and misses must both be considered when computing a class's FN. Background/background is not a meaningful true-negative count in object detection. This audit is distinct from the saved confidence-0.001 standard matrices and the application's NMS IoU 0.45; never equate their counts.

Saved PR/F1/P/R curves and raw/normalized matrices are in each comparison folder. Normalization helps compare relative errors across imbalanced classes, while raw counts show sample size. Small heads, crowded/occluded scenes, unusual indoor backgrounds, held helmets and poor lighting remain error risks. File-level annotation validation does not establish that every annotation or semantic wearing label is correct.

## Application architecture and inference flow

`src/model_config.py` records registered paths and hashes; the default is YOLOv8s. `src/helmet_detection.py` validates task/class names and loads a configured model once per detector. FastAPI retains one detector for its lifespan. The desktop retains its detector across image/camera modes. Separate running processes hold separate instances; there is no claim of one model object shared across processes.

Images: React submits multipart image data -> FastAPI validates size/type/decode -> Pillow EXIF correction and RGB -> shared detector -> Ultralytics letterbox/normalization -> original-pixel detections and annotation -> JSON with counts, confidence, dimensions, xyxy boxes, annotated JPEG and processing time -> React display. OpenCV webcam frames are converted BGR to RGB before inference. Direct, image API and frame API predictions matched on an identical validation PNG.

Browser camera: getUserMedia -> latest decoded frame -> aspect-preserving 640px capture / JPEG quality 85 -> one awaited `/api/detect/frame` request -> render response -> schedule next frame. Default interval is 180ms; it is not a guaranteed FPS. No overlapping requests; backend lock returns 429 instead of queueing predictions. Stop/navigation aborts outstanding work and stops media tracks. Desktop uses one camera worker and latest-frame delivery, keeping Tk responsive. Original-frame geometry is respected when displaying boxes.

Optional temporal stabilization is off by default. When enabled, class-independent overlap matching and a short history can abstain as Uncertain; it cannot turn a consistently wrong classification into a correct one. Uncertain is a display state, not a training class, and is not counted as a confirmed wearing status.

Endpoints: GET `/api/health`, GET `/api/model/info`, POST `/api/detect/image`, POST `/api/detect/frame`. Browser images accept JPEG/PNG/WebP up to 8MiB / 12MP; invalid/oversized/unsupported/busy/inference errors have explicit responses. The desktop also accepts BMP. No database is needed for this file-based prototype.

## Measured performance and verification

Local machine: AMD Ryzen 7 5825U; Python 3.10.11, torch 2.7.1+cpu; CUDA unavailable. Prior integration evidence records 121 Python tests passed, 10 browser/tracking tests passed, production build passed. This documentation-only phase does not claim a new test execution.

| Measurement | Recorded result / scope |
|---|---|
| Browser physical camera | 5.24 and 5.33 completed responses/sec; 41 frames, 2 sessions |
| Browser HTTP median | 120.60 and 125.10ms |
| Browser capture-to-response median | 129.55 and 135.90ms; excludes sensor age/final render |
| Desktop physical camera | 8.11 delivered frames/sec; 21 frames |
| Desktop predict median | 101.89ms |
| Warm prediction on validation PNG | 82.09ms median, 12 samples after warmup |
| First detector construction | 2455.19ms including lazy import/hash; excludes interpreter startup |

Common-test CPU pipeline timing (30 samples, 5 warmups, image decode excluded): n median 50.93ms / mean 56.10ms / 17.83 FPS; s median 118.19ms / mean 137.61ms / 7.27 FPS; 11n median 52.75ms / mean 64.26ms / 15.56 FPS. These are different scenes/protocols from the physical camera measurements and must not be presented as browser speed. Camera nominal 30FPS is not inference FPS. No 30FPS or accuracy improvement is claimed.

Real camera acquisition/inference/rendering/release worked. Physical new-model bare-head, worn/held helmet, multi-person, entry/exit and controlled lighting classifications were not staged. The saved dim hooded-head browser image has zero detections: an observed miss, not an empty-scene pass. Mock permission/disconnection tests do not prove a physical unplug or manual permission interaction worked.

See [final application verification](../FINAL_YOLOV8_VERIFICATION.md) and the [new scenario checklist](DEMO_TEST_PLAN.md). All new checklist scenarios remain NOT RUN until actually performed.

## Installation, launch and model identity

Use the full project source and genuine selected checkpoint. The separate `submission/final_fyp/` folder is evidence/documentation and omits full data, dependencies and weights. On the working laptop use the existing environment without reinstalling before the viva. New-machine setup and exact Windows launch/cleanup steps are in [the runbook](DEMONSTRATION_RUNBOOK.md).

Selected file: `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt`.
SHA-256: `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`.

From the source root:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Separate terminal:

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. Stop the browser camera before desktop use:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

Do not overwrite checkpoints. Configuration precedence is explicit desktop --weights, then HELMET_WEIGHTS, then HELMET_MODEL (default yolov8s). Registered yolov8n/yolo11n rollback files are preserved. Restart the appropriate process after changing configuration. Leave model and confidence settings fixed for the documented demonstration.

## Notebook and submission boundaries

[Final notebook](../../notebooks/Helmet_Detection_Final.ipynb) has seven genuine locally executed demonstration cells, displayed plots and saved-result reading. Its new-training branch is guarded off; YOLOv8n/s training evidence is from the original executed Kaggle notebook and experiment logs. Two Markdown additions map workflow and summarize conclusions; code, execution counts and genuine outputs are preserved. A Jupyter-capable host with the full project is needed to interactively rerun it. The copied notebook in the evidence folder is for reading existing outputs, not a self-contained training package.

Use this guide as factual report material and [viva preparation](VIVA_PREPARATION.md) to explain it. A formal university report following the supplied VU report template, a template-based final presentation, personal/supervisor details, and a current runnable application source/checkpoint package still require assembly/confirmation for the complete official submission. Older prototype/YOLO11 source ZIPs must not be presented as the newly integrated source. This task does not certify or replace those deliverables and does not invent missing student information.

## Limitations and future work

The small conservative dataset is imbalanced and differs from a close indoor laptop camera. A confidently wrong bare-head prediction can persist; smoothing does not fix model generalization. Standalone helmets and fastening are not reliably distinguished. Dim frames already show a miss. Crowded and small-object performance and actual multi-person camera accuracy need controlled testing. CPU rates are modest, session history is not persistent, and physical disconnect/permission scenarios need manual verification.

With more time: collect consented varied webcam sessions, manually review head annotations and hard negatives, split by session/person/scene before training, retain original validation as a regression check, and use a new independent evaluation set after model selection. Any fine-tuning must be a separate reproducible experiment with unchanged production artifacts. Consider more representative small/occluded heads and controlled hardware acceleration only after measured comparisons. Do not force classes or tune thresholds against the existing held-out results.
