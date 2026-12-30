# Zunoor FYP - Automated Helmet Detection System

This repository contains a dataset preparation pipeline, a desktop demo, and a local web application for the Final Year Project:

**Automated Helmet Detection System Using Deep Learning**


## Clone onto a second laptop

Follow [the second-laptop setup guide](docs/CLONE_SETUP.md). The selected YOLOv8s checkpoint, two registered rollback checkpoints, frontend lockfile, application source, tests and one validation demo image are included in Git. No model training or full dataset is required to run image/webcam detection. Environments and generated dependency folders are installed locally after cloning.

## Current final model and notebook

The default production model is **YOLOv8s**, selected by student decision after the recorded common test comparison. Its checkpoint SHA-256 is `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`. Known application model paths are centralized in `src/model_config.py` and verified at load. CPU inference uses640px, confidence0.25 and NMS IoU0.45; original checkpoints/datasets/results are immutable.

Browser and Tkinter share `src/helmet_detection.py`. Browser live mode defaults640/JPEG85/180ms with temporal stabilization **off**. It remains opt-in with raw predictions/confidence and uncertainty visible; it cannot establish that a helmet is worn or correct a persistent model error. Uncertain observations never count as confirmed classes.

From project root, choose a rollback **before restarting** FastAPI or desktop:

```powershell
Remove-Item Env:HELMET_WEIGHTS -ErrorAction SilentlyContinue
$env:HELMET_MODEL = 'yolov8s'  # or 'yolov8n' / 'yolo11n'
```

An explicit desktop `--weights` takes precedence over HELMET_WEIGHTS, then HELMET_MODEL. Leave overrides unset for the YOLOv8s default. Registered rollback weights are hash-checked as well. Unknown model IDs fail clearly; custom checkpoints require the same detection task/class mapping and display custom metadata.

Read `notebooks/Helmet_Detection_Final.ipynb` for executed dataset/annotation,640x640 letterbox,float32 pixel/255.0,flip/rotation/brightness/scaling demonstrations and actual saved training/validation/test evidence. It does not retrain or rerun held-out evaluation by default. Original executed Kaggle training evidence is preserved at `docs/validation/yolov8/execution_20261229T213751Z_6846b928/Kaggle_YOLOv8_EXECUTED.ipynb`. For cloud reproduction use the existing `yolov8_training/Kaggle_YOLOv8.ipynb` with its saved safe switches; never Run All on the historical executed training copy without checking its enabled training flags.

[Final verification](docs/FINAL_YOLOV8_VERIFICATION.md) and [university requirements](docs/UNIVERSITY_REQUIREMENTS.md) distinguish implemented functionality from unverified live accuracy. Held-out AP50/AP50-95:78.29%/44.70%; those scores are not webcam accuracy. Original validation76 and held-out75 results are separately labeled in preserved reports. Live small-object,indoor,held-helmet and crowded-scene failures remain possible. Standalone helmets are outside the required head-detection scope; reliable exclusion is not certified. No alert or database is implemented; image history is tab memory.

Existing earlier submission ZIPs are historical and have not been silently replaced by this integration. Run the current source tree and include the current model registry/checkpoint when preparing a new submission.

## Web application on Windows

The React/Vite frontend sends images and browser webcam frames to FastAPI. A single model instance runs on the CPU using `src/helmet_detection.py` and the trained `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt` checkpoint. History stays in the current browser tab and clears on reload. Up to 30 recent image results can be inspected, and session counters include all successful image and webcam results, including repeat detections across frames.

### Setup

Use Python 3.10 with the existing `.venv-demo` environment and Node.js **20.19+ in the 20.x series or 22.12+** (Node 24 tested). If the Python environment is missing, follow the desktop setup below to install the CPU PyTorch pair. From the repository root:

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements.txt
npm.cmd --prefix frontend ci
```

Keep the selected checkpoint at `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt`. The three registered best checkpoints are explicitly included in Git; other weights are ignored. See [final project status](docs/FINAL_PROJECT_STATUS.md) for its checksum, final results and verification.

### Launch

**Terminal 1** · FastAPI

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

**Terminal 2** · React/Vite

```powershell
$env:HELMET_API_TARGET = 'http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

- Dashboard: [http://localhost:5173](http://localhost:5173)
- Backend: [http://127.0.0.1:8001](http://127.0.0.1:8001)
- API documentation: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)
- Health: [http://127.0.0.1:8001/api/health](http://127.0.0.1:8001/api/health)

Vite defaults to port 8000; the launch command above explicitly forwards `/api` to port 8001. To change the upstream URL, set `$env:HELMET_API_TARGET` before starting Vite. For direct API requests from a different frontend origin, set `$env:HELMET_ALLOWED_ORIGINS` to a comma-separated list before starting FastAPI. The defaults allow `localhost:5173` and `127.0.0.1:5173`.

### Use

- **Image detection** · Drop or browse for a JPEG, PNG, or WebP image (up to 8 MiB and 12 megapixels), then select **Detect Helmets**. The app shows the annotated image, class counts, and confidence for each prediction. Try `data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png` when available.
- **Live detection** · Select **Start Camera** and grant browser permission. Detection runs on successive JPEG frames with one request in flight. The page shows measured processing FPS, current counts, and the annotated feed. Use **Stop Camera** to release the webcam. Leaving the page also stops the camera and cancels outstanding requests.
- **History** · Select a result to inspect it or clear the image history. Dashboard counts are cumulative for the tab session.
- **Model info** · Check the class mapping, checkpoint, dataset provenance, and verified training configuration.

The browser owns the webcam. Localhost can use it over HTTP. Access over a remote address requires a secure HTTPS frontend and an API connection the browser can reach without mixed-content errors.

### API and troubleshooting

The API exposes `GET /api/health`, `GET /api/model/info`, `POST /api/detect/image`, and `POST /api/detect/frame`. Both POST routes accept a multipart `file` and return counts, confidences, original-pixel `[xmin, ymin, xmax, ymax]` boxes, input dimensions, a compressed annotated preview, and backend processing time.

- **API offline** · Check the backend terminal, confirm the checkpoint exists, and verify the HTTP health endpoint.
- **Camera denied or busy** · Allow camera access for localhost in browser settings, check Windows camera privacy settings, and close other apps using the camera.
- **Slow webcam processing** · Increase the frame interval or reduce the frame width and JPEG quality. The live processing counter measures completed browser requests, including transfer and inference time.
- **Detector busy** · The backend allows one inference at a time. Stop another active camera tab or retry.

### Tests and build

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\.venv-demo\Scripts\python.exe -m pytest tests -q
npm.cmd --prefix frontend run build
```

With both servers running, use installed Chrome for the browser tests:

```powershell
$env:HELMET_TEST_BROWSER = 'chrome'
npm.cmd --prefix frontend test
```

Without installed Chrome, run `npx.cmd playwright install chromium` from `frontend\` and leave `HELMET_TEST_BROWSER` unset. The image integration tests use the validation sample named above. Webcam tests supply browser frames from a mock media device and send them through the live backend.

## Image and webcam detection demo on Windows

From the project root, set up the demo environment with Python 3.10 and Tkinter:

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-detection.txt -r requirements-dev.txt
```

With `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt` available, launch the desktop app:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

Select **Open image**, choose a PNG, JPEG, WebP or BMP file, then select **Detect helmets**. The result shows model predictions, confidence labels, and counts for `With Helmet` and `Without Helmet`. Select another image to repeat the demo. Confidence and IoU defaults are 0.25 and 0.45.

A validation sample with both classes is `data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png`.

Select **Start Camera** to open the default webcam and run the same detector on its frames. The right pane shows predictions and the status line shows detections by class and measured processing FPS. Select **Stop Camera** to release the webcam and return to image mode. Closing the app also stops the camera. If it cannot open, check Windows camera privacy settings for desktop apps and close other apps using the device.

Set confidence and IoU before starting the camera. The default minimum interval between frames is 100 ms. To change it, pass `--camera-interval-ms 150` (or another nonnegative value) to the launcher. Actual processing speed depends on the camera and CPU.

### Historical CPU baseline

The existing `data/processed/helmet_detection` images and labels are the input. If they are absent, prepare them from the original `archive.zip` using the dataset command below. Download the [official YOLO11n initialization checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) to `models/yolo11n.pt`, then run:

```powershell
.\.venv-demo\Scripts\python.exe scripts\train_helmet_demo.py --epochs 5 --imgsz 320 --batch 8
```

The script stages a separate dataset under `runs/helmet_demo_*`, checks the class mapping and YOLO labels, and omits every image in an exact decoded-pixel duplicate group. Remaining images keep their original split. Training uses the train split and checkpoint selection uses validation. The best checkpoint is copied to `models/helmet_demo.pt` if that path is free. Use `--weights` on the launch command to choose a different run's checkpoint.

Exact cross-split duplicates remain in the original prepared dataset, and this training filter does not check near-duplicates. This short baseline is for functional demonstration. No test-set performance is reported.

The raw dataset archive is kept immutable at the project root as `archive.zip`. The preparation pipeline reads that archive, repairs only the verified `/1000` annotation corruption, excludes the three known unreliable empty annotations, and writes a cleaned YOLO-format dataset under `data/processed/helmet_detection/`.

## Dataset Preparation

```powershell
python scripts/prepare_dataset.py
```

The generated YOLO dataset uses:

```yaml
names:
  0: With Helmet
  1: Without Helmet
```

Images keep their original resolution during conversion. YOLO labels use normalized `class_id x_center y_center width height` format.

## Visualization

```powershell
python scripts/visualize_dataset.py --split train --samples 12
```

Visualization outputs are written to `data/processed/helmet_detection/visualizations/`.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

Do not commit `archive.zip`, generated datasets, model weights, training runs, or temporary audit/extraction artifacts.
