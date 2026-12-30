# Automated Helmet Detection System — Run Guide

The Windows desktop app supports detection in saved images and on the default laptop webcam. Both modes use the trained two-class YOLOv8s checkpoint at `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt`.

For a fresh clone, follow [the second-laptop setup guide](docs/CLONE_SETUP.md) first.

## 1. Launch the app

Open PowerShell and run:

```powershell
# Open PowerShell in the project root.
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

The **Automated Helmet Detection** window opens on your desktop. If the demo environment is missing, follow the one-time setup below.

## 2. Detect helmets in an image

1. Click **Open Image** and select a PNG, JPEG, WebP, or BMP file. The original image appears on the left.
2. Click **Detect Helmets**. The right panel shows predicted bounding boxes, class labels, and confidence scores.
3. Read the status line for the total and the **With Helmet** and **Without Helmet** counts. Select another file with **Open Image** to repeat.

For a viva demo, try `data\processed\helmet_detection_cloud_v2\images\val\BikesHelmets303.png` if the processed dataset is available. You can also use your own image.

## 3. Run real-time webcam detection

1. Set **Confidence** and **IoU** before starting. Their defaults are **0.25** and **0.45**.
2. Click **Start Camera** and wait for the first frame. The left panel shows the camera feed and the right panel shows detections for that frame.
3. Watch the per-class counts and measured processing FPS in the status line. Final YOLOv8s desktop verification measured8.11FPS across the observed camera samples. Your frame rate will depend on the computer and camera.
4. Click **Stop Camera** and wait for the device to release. **Open Image** and **Detect Helmets** become available again, with **Detect Helmets** enabled when an image is loaded. Closing the app also releases the camera.

The default minimum interval between camera frames is 100 ms. To reduce CPU load by processing frames less often, start the app with a larger interval:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py --camera-interval-ms 150
```

## 4. One-time setup on a new Windows machine

Install **64-bit Python 3.10** with Tcl/Tk support and the Python launcher. Open PowerShell in the project folder, then run:

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-detection.txt
```

Copy the selected `best.pt` into `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/` if supplied separately. The selected checkpoint and two registered rollback checkpoints are included in Git. A normal clone includes them; verify the checksum before running. The app can use the existing checkpoint directly with any supported image or the webcam. OpenCV and Ultralytics are installed by `requirements-detection.txt`.

## 5. Troubleshooting

| Symptom | What to check |
| --- | --- |
| PowerShell cannot find `.venv-demo\Scripts\python.exe` | Open PowerShell in the project folder and complete the one-time setup. |
| Trained weights are missing or rejected | Check that `models\experiments\yolov8s_cloud_v2_20261229T213751Z_6846b928\training\weights\best.pt` is the project's trained checkpoint. The app expects class 0 **With Helmet** and class 1 **Without Helmet**. |
| The camera is unavailable, busy, or denied | Close Teams, Zoom, the Windows Camera app, and other camera users. In **Settings → Privacy & security → Camera**, enable camera access for desktop apps. Then retry **Start Camera**. |
| The camera feed stops | Check the connection or privacy shutter. Select **Start Camera** again after the app releases the camera. |
| Nothing is detected | Try a clearer image or better lighting. Check the confidence threshold. In camera mode, stop the camera before adjusting it, then start again. |

Optional automated checks:

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-demo\Scripts\python.exe -m pytest tests -q
```

The automated webcam tests use mocked camera input. For hardware verification, start and stop the webcam in the desktop app.

The selected model uses 640 px CPU inference. Both entry points accept `HELMET_WEIGHTS`; the desktop `--weights` option takes precedence. Relative model paths resolve from the project root. See [final project status](docs/FINAL_PROJECT_STATUS.md) for web launch commands and measured results.

## Web launch and rollback

In two PowerShell terminals from project root:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

```powershell
$env:HELMET_API_TARGET = 'http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. Browser camera controls start/stop capture; switching pages releases it. Allow browser/Windows camera permissions. Close other camera apps. Image mode accepts JPEG/PNG/WebP. Frame width640,JPEG85,interval180ms; temporal stabilization is opt-in and may repeat model errors. Do not claim that confidence establishes correctness.

Before restarting a runner, clear HELMET_WEIGHTS if set and select HELMET_MODEL='yolov8s','yolov8n' or 'yolo11n'. All three registered checkpoints are preserved and hash-checked. Existing YOLOv8s default needs no override. See README.md for Windows setup and docs/FINAL_YOLOV8_VERIFICATION.md for actual timings/tests and unavailable staged accuracy checks.
