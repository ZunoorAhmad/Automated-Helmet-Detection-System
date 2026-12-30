# Clone and present on a second Windows laptop

The Git repository includes everything needed for the existing image/webcam application: FastAPI backend, React/Vite frontend and package lock, shared inference, Tkinter runner, dependency files, tests, the selected YOLOv8s best checkpoint and the two registered rollback checkpoints. No retraining or full dataset is needed. Model inference runs on CPU; an NVIDIA GPU is optional and not required by these instructions.

## 1. Install prerequisites

- Git for Windows.
- 64-bit Python 3.10 with the Python launcher and Tcl/Tk (tested runtime: 3.10.11).
- Node.js 22.12+ (Node24 was tested), or Node20.19+ in the20.x series.
- Chrome or another supported browser and a working camera. Internet is needed initially for Git clone and dependency downloads; the running local app does not require Kaggle.

Verify:

```powershell
git --version
py -3.10 --version
node --version
npm.cmd --version
```

## 2. Clone

Copy the actual repository URL from its GitHub Code button. Replace `<repository-url>` below; it is a placeholder, not an executable URL.

```powershell
git clone <repository-url> Zunoor-FYP-Helmet-Detection-System
Set-Location .\Zunoor-FYP-Helmet-Detection-System
```

If the repository is private, authenticate using your own GitHub account with access. Do not put a token in the URL or commit credentials. The checkout can live on any drive; application paths resolve relative to the source, not the original development directory. Files are ordinary Git blobs, so Git LFS is not required for this repository's checkpoints.

## 3. Verify the selected model

```powershell
Get-FileHash models\experiments\yolov8s_cloud_v2_20261229T213751Z_6846b928\training\weights\best.pt -Algorithm SHA256
```

Expected SHA-256: `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`.

Registered rollback checkpoints are also included, at their original source-relative locations. No last.pt or recovery ZIP is needed for presentation. Never overwrite a checkpoint or bypass its hash guard. The preserved older demo checkpoint is local research material and is not the current runtime default.

## 4. Create a local environment

Run from the cloned project root:

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
npm.cmd --prefix frontend ci
```

Use this CPU PyTorch pair first; do not copy the old laptop's virtual environment or node_modules. Activation is unnecessary because commands use the explicit Python path. The frontend lockfile pins its dependency tree. Python runtime dependencies are installed from the existing requirements; other than the stated PyTorch pair/Ultralytics pin they are version ranges, not a full transitive lock.

Optional checks:

```powershell
.\.venv-demo\Scripts\python.exe -c "import torch, tkinter, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

CUDA=False is expected with the CPU wheel and does not block the demo.

## 5. Start the browser application

Terminal1, project root:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Wait for startup complete. Terminal2, same project root:

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. API health: http://127.0.0.1:8001/api/health. API docs: http://127.0.0.1:8001/docs. Health should report loaded YOLOv8s. The explicit API target matters because Vite's default upstream is8000.

For image detection, upload `data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png`, the one included validation sample, or your own image. This sample has both classes; it is a functional demonstration, not independent accuracy evidence. For live detection click Start Camera and grant permission. Stop Camera releases it; close camera consumers such as Windows Camera/Teams/Zoom before use. Counts are detections, not unique people.

## 6. Start the desktop application

Stop the browser camera first. In another terminal:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

Use Open Image > Detect Helmets, or Start Camera > Stop Camera. The backend may remain running; it does not own the browser/desktop camera. Closing Tkinter releases its camera. Shut down your backend/Vite terminals with Ctrl+C when finished.

## 7. Tests and build

```powershell
.\.venv-demo\Scripts\python.exe -m pytest tests -q
npm.cmd --prefix frontend run build
```

With the two servers running and Chrome installed:

```powershell
$env:HELMET_TEST_BROWSER='chrome'
npm.cmd --prefix frontend test
```

Alternatively install the test browser from the frontend directory using `npx.cmd playwright install chromium`, then leave HELMET_TEST_BROWSER unset. These are mocked browser-camera tests, not a physical wearing-accuracy certification. A cloud-training serialization test deliberately skips without the optional original official `models/yolo11n.pt`, which is not required for application use. Tk tests may skip if the machine has no graphical display; investigate unexpected failures rather than weakening tests.

## 8. Included research evidence and deliberately excluded data

The repository includes final status/verification, submission/viva/runbook documents, training configurations/notebooks, comparison results, frozen manifest and experiment metadata/curves. Historical absolute paths inside saved logs/metadata are provenance, not launch commands. The checkpoint registry and actual application paths are source-relative.

The Git checkout contains only ONE validation image and its label, plus frozen cloud v2 manifest/YAML/audit metadata. It is **not** the complete524-image dataset. There are no training or held-out test images in the checkout. Running training/full dataset verification or all notebook data cells requires obtaining the original frozen data separately, retaining its manifest checksum. There is no reason to rerun training or held-out evaluation for a viva. The final notebook's already saved outputs are viewable; full interactive rerun also references excluded last.pt files and full training images. The archived executed Kaggle notebook has historical training switches enabled: view only, never casually Run All.

Dataset attribution for the included sample: project-recorded [Kaggle Bike Helmets Detection](https://www.kaggle.com/datasets/brendan45774/bike-helmets-detection), MakeML attribution. No additional dataset license or unrestricted redistribution permission is asserted here. The sample is byte-identical to the existing validation source; it is not modified or relabeled.

Local raw archives, generated submission folders/ZIPs, full datasets, webcam adaptation captures, personal-camera screenshots, caches, environments, node_modules and redundant checkpoints stay local. Ignoring them does not delete them. See [final demonstration runbook](submission/DEMONSTRATION_RUNBOOK.md), [physical scenario checklist](submission/DEMO_TEST_PLAN.md), and [viva preparation](submission/VIVA_PREPARATION.md).

## Reliability boundaries

Previous laptop measurements were browser5.24-5.33FPS and desktop8.11FPS; the second laptop can differ. A high confidence is not proof of correct helmet wearing. Bare-head false positives, worn-helmet misses, held-helmet confusion and dim/crowded scenes remain possible. The final-model staged physical scenarios are still unverified. Keep weights, class mapping, confidence and NMS settings unchanged; do not represent mocked tests or saved screenshots as fresh physical accuracy tests.
