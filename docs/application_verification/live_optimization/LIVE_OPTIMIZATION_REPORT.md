# Live detection performance and reliability audit

Date: 2026-12-28. Local Windows CPU; physical laptop camera; headed Chrome.

## Decision

Preserve the working production implementation and its defaults. The existing UI can roughly double update throughput using **640 px, JPEG 70, interval 80 ms**. This is an optional performance setting, not an accuracy fix. Accuracy remains unreliable on the staged indoor scenes. Use image detection as the primary viva demonstration, disclose limitations, and retain live mode as an experimental demonstration. The same webcam image fails when uploaded as a still image; image upload does not correct model generalization errors.

No application source, class mapping, checkpoint, confidence (0.25), NMS IoU (0.45), training code, frozen dataset or official metrics changed. No training or held-out evaluation occurred. No commit was made.

## Backup and preservation

Backup before diagnostics: `application_before.zip`; original file hashes: `preservation_before.json`. Final verification: `preservation_after.json`, 1204 files checked, 0 changed. Backup includes app backend, shared top-level source, desktop entry point and frontend source/configuration; frozen model/data/evaluation hashes are independently checked.

Selected checkpoint: `models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt`.
SHA-256: `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242`.
Frozen manifest SHA-256: `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99`.

## Measurements

Production-route confirmation (unchanged Vite proxy and FastAPI port 8001):

| Settings | Completed response FPS | Median capture-to-render proxy |
|---|---:|---:|
| 640 / JPEG 75 / 180 ms | 5.49 | 112.85 ms |
| 640 / JPEG 70 / 80 ms | 11.00 | 114.90 ms |

These short checks retained 10 measured frames per setting after five warmup frames. Throughput improved; latency did not improve consistently. More frequent sampling reduces the interval between updates, not the model error rate.

Detailed diagnostic instance (same production inference functions; timing wrappers only; port 8002, direct browser HTTP bypasses Vite): 35 frames/configuration, discard first five. Sequential runs, not randomized; changing pose, camera mode negotiation and CPU warmup confound per-setting comparisons. Repeated baseline exposes this variability. FPS is measured from completed responses, not camera's advertised 30 FPS.

| Width | JPEG quality | Interval ms | FPS | Median capture-to-render proxy ms | Median predict ms |
|---:|---:|---:|---:|---:|---:|
| 640 | 75 | 180 | 5.37 | 106.75 | 68.27 |
| 480 | 70 | 180 | 5.56 | 87.4 | 50.4 |
| 416 | 60 | 180 | 5.52 | 83.7 | 45.81 |
| 640 | 70 | 80 | 11.34 | 95.75 | 53.85 |
| 480 | 65 | 80 | 11.52 | 94 | 55.11 |
| 416 | 65 | 80 | 11.76 | 83.85 | 43.54 |
| 640 | 75 | 180 | 5.46 | 86.5 | 53.01 |

The last row repeats the baseline. Initial baseline latency was 106.75 ms and repeated baseline 86.5 ms, versus 95.75 ms for 640/70/80. Thus do not claim a reliable latency reduction. Reducing width preserves aspect ratio, but the detector still uses `imgsz=640`; smaller uploads are upscaled for inference and can lose useful head detail. 416 px produced a missed detection in the initial no-helmet scene and offers no validated accuracy benefit.

Stage breakdown, diagnostic initial baseline versus 640/70/80 (median ms):

| Stage | Initial baseline | Faster interval |
|---|---:|---:|
| Canvas capture | 0.4 | 0.3 |
| JPEG encoding | 9.25 | 11.05 |
| HTTP including server and JSON | 85.15 | 68.15 |
| HTTP overhead excluding service time | 6.55 | 6.7 |
| Server decoding | 2.99 | 2.4 |
| Shared predict call | 68.27 | 53.85 |
| Box annotation | 3.8 | 3.44 |
| Response encoding and residual | 1.51 | 1.47 |
| Response to image load / next animation frame | 12.2 | 16.4 |

Timing limitations: canvas capture measures drawing the current decoded video frame, not sensor exposure or camera-driver latency. JPEG timing includes browser scheduling. HTTP overhead includes localhost transport, CORS, request parsing, thread dispatch and JSON handling; pure wire latency was not isolated. Render timing measures image load to the next animation-frame callback, not physical screen presentation. Predict includes Ultralytics preprocessing, inference and postprocessing. Medians are computed independently and need not add up. Last frame can lack a rendering callback if the session stops immediately.

## Scheduling, freshness and resources

`frontend/src/LivePage.jsx` awaits JPEG encoding and the entire fetch/JSON result, then schedules the next capture. It draws the current video frame each cycle; no request queue is maintained. Every diagnostic and scene session observed at most one outstanding fetch. The monitor counts through response headers; source inspection confirms JSON is awaited before scheduling the next capture. `backend/detection.py` uses a non-blocking service lock (429 when busy), one loaded detector, no inference backlog. Stop/unmount aborts the request and releases tracks; an already running CPU prediction can finish after browser cancellation, but its result is discarded by session identity.

Empty-scene timestamp verification: both 15-frame sessions had 15 unique strictly increasing video timestamps. No sampled repeated/stale camera frames were observed. Absolute sensor-to-display frame age was not measured.

## Staged accuracy checks

The following are qualitative representative saved-frame results, not official evaluation metrics. Compare files in `endpoint_comparison.json`; confidence and box coordinates are retained exactly. All 17 saved JPEGs gave identical class IDs, names, confidence and boxes through direct checkpoint inference, `/api/detect/frame` and `/api/detect/image`.

| Scene | Observed results | Evidence |
|---|---|---|
| Indoor hood, no helmet | Wrong With Helmet 75.06% at original setting; 77.19% at 640/70/80. Other configurations also wrong or missed. | `camera_config_0.jpg`, `camera_config_3.jpg` |
| Fully uncovered bare head | Wrong With Helmet 51.75%; visible hair and no helmet. | `bare_head/camera_config_1.jpg` |
| Bare-head setup transition | Hood still present and hand moving; wrong With Helmet 37.53%. Not a matched uncovered-head baseline. | `bare_head/camera_config_0.jpg` |
| Helmet worn | With Helmet 26.70% at original settings; no detection in saved faster-setting frame. Helmet visibly on head; strap fit cannot be verified. | `helmet_worn/camera_config_0.jpg`, `camera_config_1.jpg` |
| Helmet held in hand | Both labels on bare head: WH 53.65%, NH 48.48%; faster frame WH 61.14%, NH 45.56%, plus spurious NH 40.32% near hand. Does not reliably distinguish wearing from holding. | `helmet_in_hand/camera_config_0.jpg`, `camera_config_1.jpg` |
| Room without visible heads or helmet | No detections in both saved frames. A shoulder remains at the left edge, so this is not an entirely person-free image. | `empty_scene/camera_config_0.jpg`, `camera_config_1.jpg` |
| Indoor lighting | Tested above; visible grain and overhead glare, particularly helmet visor. | Staged scene files |
| Outdoor/daylight | Not tested; user confirmed unavailable. | No fabricated result |

The production-route repeat found the bare head as Without Helmet 59.22% and 66.48% in different poses. This variability does not negate the documented false positives. No reliable accuracy improvement can be attributed to resolution, JPEG quality or interval changes from this small, sequential live sample. Cross-class boxes are compatible with class-aware NMS; no mapping swap is demonstrated.

## Camera and image quality

Camera reported 640x480 at 30 FPS for the initial capture, continuous exposure and continuous white balance. Focus controls were not exposed in browser capabilities, so autofocus correctness cannot be confirmed. Available images show identifiable heads but visible noise, motion blur in the setup transition and visor glare. No exposure/focus settings were changed. For the viva, use stable diffuse light facing the subject, avoid bright lights behind/above the helmet, clean the camera lens, keep the full head within frame and pause movement. These are capture recommendations, not verified model-accuracy improvements. Outdoor reliability remains unverified.

## Regression checks and changes

- Canonical Python suite: 79 passed, two dependency deprecation warnings, 11.78 s.
- Existing Playwright suite: 6 passed, 9.3 s, including image upload, frame API, error states and camera cleanup. Automated camera test uses mocked camera; the saved scenes here use physical hardware.
- Initial unrestricted pytest collection failed on duplicate module names inside old submission packages. Correct command targets `tests/`; no tests deleted or weakened.
- No production implementation edits. Added local diagnostic scripts, JSON timings/parity results, backup, hashes, captured images/screenshots and this report under this directory only. Captures contain personal imagery; keep local unless intentionally included in submission.

## How to use the optional faster setting

Open Live detection, stop camera, set Frame width **640**, JPEG quality **70**, Frame interval **80**, then Start Camera. Stop Camera safely ends capture. Return to Image detection for the primary demonstration. To restore original settings: **640 / 75 / 180**. Model confidence and NMS remain unchanged.

Normal project launch from root (separate PowerShell terminals):

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open `http://127.0.0.1:5173`. Existing local port 8000 belongs to another application.

Reproduce tests:

```powershell
.\.venv-demo\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider
$env:HELMET_TEST_BROWSER='chrome'
npm.cmd --prefix frontend test
```

Diagnostic reproduction only (do not confuse with production server): set `$env:PYTHONPATH=(Get-Location).Path`, run `.venv-demo/Scripts/python.exe -B docs/application_verification/live_optimization/benchmark_backend.py`, then `node docs/application_verification/live_optimization/measure_browser.cjs`. Requires camera permission and a staged scene; rerunning overwrites diagnostic captures/timings. `measure_production.cjs <new-session-name>` tests the normal proxy; `capture_scene.cjs <new-scene-name>` uses the diagnostic server. `compare_frames.py` compares saved frames using the production API on 8001 and direct shared inference. No extra dependencies installed.

## Remaining limitations and recommended action

The inference pipeline produces the same errors independently of browser rendering. Evidence supports model generalization limitations on indoor laptop-camera appearances, not a class-mapping fix. More FPS cannot resolve them. Preserve the final evaluated checkpoint and official results. After the viva, separately consider a documented dataset-expansion/retraining experiment with realistic negative examples, held-helmet examples, indoor lighting and untouched future evaluation data; no such experiment is performed here. Do not raise confidence to conceal the issue. Do not claim live accuracy or real-time reliability beyond the measured throughput and observed failures.
