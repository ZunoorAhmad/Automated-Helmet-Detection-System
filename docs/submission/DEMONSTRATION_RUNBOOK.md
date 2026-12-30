# Final demonstration runbook

Use the current project source at `D:\Projects\Zunoor-FYP-Helmet-Detection-System`. This evidence folder alone does not contain a runnable source checkout,environment,full dataset or weights. Keep the laptop powered,allow time for startup,and use diffuse light facing the subject. The default model is YOLOv8s; no retraining or evaluation is needed for the demo.

## Before the examiner arrives

Open PowerShell in the project root. Check existing listeners and health before launching duplicate servers:

```powershell
Get-NetTCPConnection -State Listen -LocalPort 8001,5173 -ErrorAction SilentlyContinue
Invoke-RestMethod http://127.0.0.1:8001/api/health
```

Health should identify `Ultralytics YOLOv8s` and model_loaded=true. If the project servers already run correctly,open the application directly. If another program owns a port,do not kill it blindly. Stop only a known project instance in its own terminal with Ctrl+C,or consistently configure alternative ports. The known development machine has an unrelated service on8000;these instructions use8001.

Verify default weights if needed (read-only):

```powershell
Get-FileHash models\experiments\yolov8s_cloud_v2_20261229T213751Z_6846b928\training\weights\best.pt -Algorithm SHA256
```

Expected735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd. Do not change thresholds for the examiner. If a previous override selected another model,clear HELMET_WEIGHTS and select HELMET_MODEL='yolov8s' before restarting the relevant project runner;do not overwrite any checkpoint.

## 1. Start FastAPI (Terminal1)

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Wait for application startup complete. A missing/hash-mismatched checkpoint must be resolved using the genuine saved file,never bypassed. API documentation:http://127.0.0.1:8001/docs.

## 2. Start React/Vite (Terminal2)

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

## 3. Open the application

Open http://127.0.0.1:5173. Show Model online,then Model info:YOLOv8s,40actual training epochs,640px,batch8,seed42. Mention that best checkpoint was epoch30. Explain that displayed held-out metrics are recorded dataset results,not webcam accuracy.

## 4. Start the browser camera

Close Windows Camera,Teams/Zoom,other camera applications and other camera tabs. In Live detection click Start Camera and allow browser/Windows camera permission. Use localhost or HTTPS. Defaults640px,JPEG85,180ms;stabilization is off and remains optional. Verify the current feed updates,counts/confidence appear when detections exist,and Stop Camera works.

If busy/denied:Stop Camera in every project tab,close other camera consumers,check browser site permissions and Windows Settings > Privacy & security > Camera (including desktop-app access),then retry. Windows privacy recent activity can help identify recent consumers but is not proof of the current owner. The app reports unavailable/busy/denied errors;it does not enumerate another app's camera handles. Do not start the desktop camera until the browser track is released. Camera indicator off is a useful check where available;successful reopening is stronger functional evidence.

## 5. Demonstrate With Helmet

Use scenarioA from DEMO_TEST_PLAN.md. Show an actual worn helmet,head box,label and raw confidence. Speak accurately:the model predicts visible wearing status;it cannot certify fastening or safety compliance. If missed/wrong,record it and explain the limitation.

## 6. Demonstrate Without Helmet

Use scenarioB with an uncovered visible head. Show class1. Do not call a confident With Helmet output correct. Perform the held-helmet and multiple-person scenarios only with their actual results recorded. Do not substitute recorded screenshots for a live pass.

## 7. Explain boxes,confidence and FPS

Boxes are in original image pixels and displayed with preserved aspect ratio. Confidence is a model score,not a guarantee of correctness. Browser FPS measures completed processing updates,not the camera's nominal30FPS. Prior observed browser rate5.24-5.33FPS is a short hardware check,not a guaranteed rate or accuracy claim. Optional stabilization can abstain on conflicts but may repeat persistent errors;never present it as an accuracy fix.

## 8. Demonstrate image upload and evidence

Click Stop Camera before switching. Open Image detection,choose JPEG/PNG/WebP and click Detect Helmets. A reproducible known multi-head validation example in the source project is `data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png`;it is not unseen test evidence. Prior output was4 With Helmet/1 Without Helmet. Actual current predictions may vary;do not hardcode or assert a screenshot is a fresh result. Show History and Model info. Explain invalid uploads receive useful errors.

Open the final notebook for preprocessing/annotation/augmentation and preserved real training results. It does not retrain by default. The archived executed Kaggle notebook contains enabled historical training flags:VIEW IT ONLY;do not Run All. Never run held-out evaluation during the viva to tune settings.

## 9. Run the desktop application

First click Stop Camera in the browser and wait for release. The backend may stay running;it does not own the webcam. In Terminal3:

```powershell
.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py
```

Show Open Image > Detect Helmets,then Start Camera > Stop Camera. Both paths reuse the same detector code and selected checkpoint. Desktop status shows counts,measured FPS and inference ms. Prior observed rate8.11FPS is hardware evidence,not a promise. Do not run two camera consumers simultaneously.

## 10. Stop cleanly

Stop Camera before closing either UI. Close the Tkinter window and ensure its device is released. Close/reload camera browser tabs. Stop FastAPI with Ctrl+C in Terminal1 and Vite with Ctrl+C in Terminal2. Do not use broad process-kill commands. Save any completed scenario sheet and evidence before ending the session.

## Fresh-machine installation (only when needed)

Use64-bit Python3.10 with Tcl/Tk and Node20.19+ (20.x) or22.12+;Node24 was tested. The existing environment already works;do not reinstall immediately before the viva.

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
npm.cmd --prefix frontend ci
```

CPU inference needs no NVIDIA GPU. Keep the genuine selected checkpoint at its recorded location. See the project README for configuration and rollback;do not use old historical source ZIPs as if they contain the current integration.
