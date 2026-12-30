# Final YOLOv8 application verification

30 December 2026. **YOLOv8s integration is complete. Live capture/inference works; reliable wearing classification in the required physical scenarios remains PARTIAL/NOT VERIFIED.** No retraining or threshold tuning occurred. No historical metrics, original checkpoints or frozen datasets changed.

## Integrated model and architecture

Default checkpoint: `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt`.
SHA-256: `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`.
Source training archive verified SHA-256: `d0947e7645e79fbbcc1cc9dbd1d52784b6cb84fd9add96c88a5c3031d997dfdb`. The installed checkpoint bytes equal its archived best.pt; metadata remains in the original experiment and archive.

`src/model_config.py` centralizes YOLOv8s,YOLOv8n,YOLO11n paths/hashes,actual training metadata and separately labeled common held-out comparison summaries. `src/helmet_detection.py` loads a configured checkpoint once per detector, verifies registered/default hashes and checks detection task/names. FastAPI loads one instance during lifespan; desktop lazily retains its instance. Both reuse the same Pillow RGB -> Ultralytics640 letterbox/normalization -> CPU prediction -> original-pixel box pipeline. Class0 With Helmet,class1 Without Helmet. Confidence0.25/NMS IoU0.45 remain unchanged. No standalone-helmet rejection heuristic, forced classification or altered confidence is introduced.

Backend model/health metadata and React dashboard/model page now report the actual selected architecture,training and evaluation. Model paths remain configurable:explicit desktop --weights > HELMET_WEIGHTS > HELMET_MODEL (yolov8s default; yolov8n/yolo11n rollback). Restart the runner after changing environment. Registered rollback checkpoints are hash-protected too; custom paths must pass task/class validation and are labeled custom in metadata. Missing/invalid/corrupt weights fail meaningfully before inference.

## Live handling

Browser captures latest available decoded frame, preserves aspect ratio,640px,JPEG85,180ms default; awaits encoding/API/render before scheduling the next capture. Maximum observed outstanding request:1. The backend serializes predictions with a lock and returns429 instead of building an inference queue. Stop/navigation aborts requests and stops media tracks. Desktop uses one camera worker and a latest-frame slot; Tk UI stays responsive under blocked inference in tests and releases camera on stop/close. Measured inference ms is now exposed in desktop status. Camera driver internal buffering is not independently measured.

Temporal stabilization is preserved as **opt-in**, default off, because previous evidence showed stable incorrect classifications. Optional mode matches class-independently,abstains on conflict,clears missing/stale tracks,retains raw labels/confidence and never counts Uncertain as a confirmed class. It does not verify helmet wearing. Uncertain is a display state, not a third model class.

## Actual verification

-121 Python tests passed in12.21s; two existing FastAPI/Starlette deprecation warnings.
-10 Playwright/browser/temporal tests passed in10.7s; frontend production build passed.
-Tests cover default checkpoint/hash,class mapping,real selected-model image/frame API,malformed/unsupported/empty/oversized inputs,busy/inference-error recovery,model reuse,model rollback/hash guards,temporal matching/conflicts/expiry,UI loading/error/empty/history/model pages,camera permission/disconnect/mock sessions/cleanup.
-Actual visible Tkinter window:21 physical-camera frames; same detector before/during/after camera; camera released and image detection again returned4 With Helmet/1 Without Helmet on validation example BikesHelmets303.png. This is a functional example, not a new accuracy metric.
-First headed Chrome hardware attempt was interrupted with `Target page, context or browser has been closed`. No cause is inferred. Isolated **headless Chrome with real camera** then passed41 frames across2 sessions,track cleanup,image-mode return,model page and zero page errors. Context granted camera permission; manual end-user permission interaction remains NOT VERIFIED. Browser screenshots document actual rendering.
-Direct model,image API and frame API gave exactly identical predictions on the same validation PNG. Pillow RGB pixels matched OpenCV BGR->RGB exactly. This verifies these software paths; it does not prove correct classification for all lighting/poses.
-No reviewed webcam adaptation captures/annotations/splits exist (manifest training_ready=false); no adaptation was attempted.

User was unavailable for staging. Bare-head,worn-helmet,held-helmet,multiple-person,empty-scene and entering/leaving accuracy scenarios with the new model are **NOT VERIFIED**. The unstaged browser screenshot shows a very dim hooded person and zero detections; the visible head was missed. This is retained evidence of a limitation, not an empty-scene success. Physical frames establish acquisition/inference/rendering/cleanup, not positive live accuracy. Multiple objects/classes and coordinates are verified through the real image/frame APIs and synthetic tracking tests, not a physical multi-person webcam scene.

## Measured CPU performance

AMD Ryzen7 5825U,torch2.7.1+cpu,CUDA unavailable. Short observations, no30FPS claim.

| Measurement | Actual result |
|---|---:|
| Browser session1 completed response rate | 5.24 FPS |
| Browser session2 completed response rate | 5.33 FPS |
| Browser HTTP median (two sessions) | 120.60 / 125.10 ms |
| Browser backend processing median | 111.55 / 117.20 ms |
| Browser canvas capture -> response median | 129.55 / 135.90 ms |
| Desktop observed frame delivery rate | 8.11 FPS |
| Desktop shared predict median | 101.89 ms |
| Warm shared predict median on validation PNG,12 samples | 82.09 ms |
| First detector construction incl hash/lazy Ultralytics import | 2455.19 ms |

Browser rates split at the observed session gap>500ms and discard first3 responses each; HTTP instrumentation clones/parses a response, adding some overhead. Browser screenshot's rolling display read5.4FPS. Capture-to-response excludes sensor age and final rendering; it is not true end-to-end latency. Desktop rate discards first3 recorded frames. Functional PNG timing uses a different scene from the original118.19ms held-out CPU benchmark; it does not replace it. No scores or timing were fabricated.

## Dataset, training and evaluation evidence

Recorded source:Kaggle Bike Helmets Detection,MakeML attribution (see README/model metadata). Raw764 images,1451 objects; verified cleaning17 /1000 repairs and3 empty exclusions ->761 images. Prototype1293 images with532 training augmentations; original resized PNGs remain8-bit,normalize_pixels isfloat32 pixel/255. Cloud v2 is separate:373train/76val/75test,524images,991objects (663WH/328NH). Known old processed-dataset duplicate leakage remains in its historical data; Cloud v2 uses the previously reviewed separate frozen split. No splits or labels were changed here. Head-only semantic quality/standalone-helmet exclusion is not certified by file validation.

Both YOLOv8 runs used official generic pretrained initialization,640,max50,patience10,batch8,AdamW lr0.001,lrf0.01,weight_decay0.0005,seed42,deterministic requested,2workers,AMP on Tesla T4 GPU0. Actual augmentation:HSV0.01/0.25/0.20,degrees5,translate0.05,scale0.20,fliplr0.5,flipud0,mosaic0.3,close_mosaic10,mixup0. YOLOv8n35epochs/best25;YOLOv8s40epochs/best30. Logs,checkpoints,curves and metadata are preserved. Cloud torch2.11.0+cu130 differs from local CPU runtime and is not claimed identical.

| Split / model | Precision | Recall | AP50 | AP50-95 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Validation76 / YOLOv8n |70.14%|72.17%|75.01%|44.35%|70.87%|
| Validation76 / YOLOv8s |71.54%|76.09%|75.97%|45.08%|73.75%|
| Common held-out75 / YOLOv8n |75.01%|84.24%|76.65%|43.13%|78.80%|
| Common held-out75 / YOLOv8s |71.71%|82.18%|78.29%|44.70%|76.38%|
| Common held-out75 / YOLO11n |78.30%|75.38%|74.14%|43.23%|76.76%|

These P/R are curve-summary statistics,not deployed thresholds. Per-class scores,standard/fixed-confidence confusion matrices and protocol details are in the immutable held_out_comparison_20261230_030252 report. YOLOv8s leads overall AP,while YOLOv8n offers higher Without Helmet recall and lower CPU latency. No claim of uniform superiority or corrected indoor errors. Test comparison informed selection,so a future unbiased generalization claim needs independent data. Original official YOLO11 metrics remain separately preserved.

## Complete notebook

[Helmet_Detection_Final.ipynb](../notebooks/Helmet_Detection_Final.ipynb) contains7 actually executed local Python demonstration cells:dataset/annotation inspection,visualization,640letterbox,float32 normalization,flip/rotation/brightness/scale,verified selected-model initialization,training command guarded off plus actual saved training evidence,validation/test comparison reading,confusion matrices and saved checkpoint hashes. PNG cell outputs and stdout were captured from real execution without installing Jupyter dependencies. Interactive rerun requires a Jupyter-capable host with project dependencies; it was not run via a newly installed Jupyter server here. The **original executed Kaggle notebook** with real GPU training outputs remains unchanged at docs/validation/yolov8/execution_20261229T213751Z_6846b928/Kaggle_YOLOv8_EXECUTED.ipynb. Nothing is labeled as newly trained/evaluated when the cell only reads historical evidence. The existing safe Kaggle reproduction notebook is preserved.

## Run on Windows

From project root,Python3.10 with Tcl/Tk and Node20.19+ (20.x) or22.12+ (Node24 tested). Existing environment needs no installation. New machine setup:

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
npm.cmd --prefix frontend ci
```

Terminal1:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Terminal2:

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. API docs:http://127.0.0.1:8001/docs. Desktop:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

Rollback before restarting either runner:clear HELMET_WEIGHTS if set and use `$env:HELMET_MODEL='yolov8n'` or `'yolo11n'`. Default is yolov8s. Do not overwrite checkpoints. Browser width/JPEG changes affect capture,not model imgsz640. Stop one application camera before opening another. Improve scene lighting/exposure and show the full head; these capture recommendations do not establish accuracy gains.

## Exact changes and preservation

Modified application/test/instruction files:
- `src/helmet_detection.py`
- `src/webcam.py`
- `backend/main.py`
- `frontend/src/App.jsx`
- `frontend/src/LivePage.jsx`
- `frontend/tests/web.spec.js`
- `tests/test_web_backend.py`
- `scripts/run_helmet_demo.py`
- `README.md`
- `RUN_GUIDE.md`
- `docs/FINAL_PROJECT_STATUS.md` (historical copy preserved as docs/final_implementation/20261230_032330/FINAL_PROJECT_STATUS_BEFORE.md).

New implementation/deliverable files:
- `src/model_config.py`
- `tests/test_model_integration.py`
- `notebooks/Helmet_Detection_Final.ipynb`
- `docs/FINAL_YOLOV8_VERIFICATION.md`
- `docs/UNIVERSITY_REQUIREMENTS.md`

Evidence,backup,screenshots and JSON measurements are under `docs/final_implementation/20261230_032330`. Before-edit source backup is application_before.zip. All 2106 protected checkpoint/dataset/historical-evaluation files matched after implementation. No packages installed,no model retrained,no source-label edits,no old evaluation edits,no Git commit/push. Existing historical submission ZIPs were not replaced; they do not contain this final integration.

## Remaining incomplete requirements

Reliable live wearing/holding/standalone-helmet/multiple-person discrimination and physical enter/leave scenarios are not certified. User-staged checks were unavailable; dim-head miss is explicitly documented. Adaptation workspace contains no reviewed training examples and no valid split; retraining is forbidden in this phase. Further accuracy improvements require separately reviewed data/work,not rules that force classes or hide errors. Camera hardware/controls and mocked failure handling work,while actual unplug/permission-interaction scenarios remain unverified. Notebook contents/training evidence are complete; no new notebook hosting dependencies installed. Earlier source ZIPs require a separately versioned package before submission. Optional alert is not implemented. No database is required by this file-based detector.
