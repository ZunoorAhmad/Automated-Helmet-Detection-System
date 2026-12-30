# Final submission readiness audit

Date: 28 December 2026. Scope: code freeze, application verification and clean application submission. **Application package ready with documented limitations.** This is not a certification that separate university report/presentation requirements are complete.

## Preservation

Backup: `submission/freeze_backups/20261228_231335/implementation_before.zip`.
Git status saved before changes in that directory. Existing modified .gitignore/README and extensive untracked application/research work were preserved. No commit or push. No application source edits were required. No retraining, threshold changes, official evaluation reruns, weight edits or dataset edits occurred.

Verified 1211 pre-existing protected files under models, Cloud v2, validation records and historical submission package: zero changed. Historical `submission/Helmet_Detection_FYP/Final_Application/` and `Final_Application.zip` remain untouched and are excluded from the new ZIP. All new source copies preserve original bytes.

## Final structure

```text
Helmet_Detection_FYP/
  README.md
  Application/
    README.md, RUN_GUIDE.md
    SUBMISSION_MANIFEST.txt, SHA256SUMS.json
    requirements*.txt, constraints-tested.txt
    TESTED_PYTHON_ENVIRONMENT.json
    DATABASE_NOT_APPLICABLE.txt
    backend/                 FastAPI and dependency declarations
    frontend/                React/Vite source, package-lock, browser tests
    src/                     shared inference, webcam, dataset modules
    scripts/                 desktop runner and dataset-preparation scripts
    tests/                   all existing 79 Python test definitions
    tools/adjudication/      non-GUI loader/storage test dependencies only
    cloud_training/          minimal existing research source/config/notebook for tests
    models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt
    data/processed/helmet_detection_cloud_v2/
      manifest.json, audit.json, README_SUBSET.md
      images/val/BikesHelmets303.png
      labels/val/BikesHelmets303.txt
    docs/                    final status, evaluation reports/plots, live limitations
```

Only one model checkpoint and one validation fixture are included. Manifest and dataset audit copies document the full frozen dataset, but the packaged data directory is a marked subset, not a trainable/evaluable dataset. Raw archive, full generated datasets, demo/YOLO11s/initialization checkpoints, training/recovery ZIPs, private camera captures, GUI adjudication application/decisions, logs, caches, virtual environments and node_modules are excluded. Existing research artifacts remain in the original project.

## Model identity and CPU runtime

Selected YOLO11n: `models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt`.
SHA-256: `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242`.
Frozen manifest SHA-256: `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99`.

Class 0 With Helmet; class 1 Without Helmet. CPU inference, imgsz640, confidence0.25, IoU0.45. Shared pipeline retained for image and webcam. Model loaded once by FastAPI lifespan and guarded against overlapping inference. Verified torch2.7.1+cpu, CUDA unavailable. Packaged module and checkpoint resolve inside Application, not original development source. Tkinter window created and closed successfully from the package; desktop physical inference was previously verified and was not repeated in this final audit.

## Test results

| Check | Development project | Packaged source |
|---|---|---|
| Python existing full suite | 79 passed | 78 passed, 1 existing optional skip |
| Existing browser suite | 6 passed | 6 passed |
| Vite production build | Passed | Passed |
| FastAPI startup | Existing working service | Fresh process from Application on port8003 |
| Physical camera | Earlier same-day verification | 10 actual frames; live track then ended after Stop |
| Image after physical camera | Previously verified | 5 With Helmet, 1 Without Helmet, zero page errors |
| CPU without CUDA | Verified | Verified torch2.7.1+cpu / CUDA false |

The skipped test is `test_real_ultralytics_loads_recovery_fixture_in_fresh_process`: it explicitly skips when unused official initialization weights `models/yolo11n.pt` are absent. The selected final checkpoint and real inference test are present and pass. No test changed, weakened or deleted. The full research source passes all 79 tests.

Browser coverage: real upload/frame requests, both classes, annotations, history/clear, model metadata, loading/empty/error states, invalid upload, camera permission denial, stop/navigation and late-stream cleanup. Python tests cover malformed, unsupported, oversized and empty payloads, confidence/box validation, single service construction, busy/errors, dataset and research support. Two existing dependency deprecation warnings remain. No training is executed by these tests (training callbacks use mocks; recovery serialization uses temporary fixtures).

Clean-package test method: Python tests and FastAPI ran directly with Application as cwd, using the existing external Python environment. Frontend source was copied byte-for-byte to an isolated `.tmp/final_submission_frontend` verification workspace, followed by a fresh offline `npm ci --ignore-scripts` from the packaged lockfile, successful build and unchanged browser tests against the package backend. The single packaged image fixture was provided at the same relative path in that temporary workspace. No original frontend node_modules was reused. Physical camera smoke used the same packaged frontend/backend. Dependencies are excluded from distribution.

**Not independently verified:** fresh Python installation from internet on a second machine; clean-machine OS camera permissions; fresh online npm installation; university template compliance. Offline npm install/build did succeed; Python installed versions and constraints are recorded. Browser tests used installed Chrome. Included setup commands are checked against actual requirements, imports and entry points.

## Setup and execution

Extract ZIP; open PowerShell in `Helmet_Detection_FYP/Application`.

```powershell
py -3.10 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.\.venv-demo\Scripts\python.exe -m pip install -r backend\requirements-dev.txt -c constraints-tested.txt
npm.cmd --prefix frontend ci
```

Terminal 1:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Terminal 2:

```powershell
$env:HELMET_API_TARGET='http://127.0.0.1:8001'
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. Desktop alternative: `.\.venv-demo\Scripts\python.exe scripts\run_helmet_demo.py`.

Tests: `.\.venv-demo\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider`; set `$env:HELMET_TEST_BROWSER='chrome'`, then `npm.cmd --prefix frontend test`; build with `npm.cmd --prefix frontend run build`.

Leave HELMET_WEIGHTS unset to use the selected model. Vite upstream explicitly selects8001; CORS defaults allow localhost/127.0.0.1:5173. No secrets required. Python3.10 and Node20.19+ (20.x) or22.12+ are documented. Port8000 belongs to an unrelated local app, so instructions avoid it. Historical reports retain original evidence paths; these are not runtime dependencies. Package README supersedes old development setup instructions.

## Clean audit and exclusions

Allowlisted application/source scan found no Windows drive paths in .py/.js/.jsx and no credential patterns (private key headers, common API token shapes or nonempty secret assignment patterns). This is a heuristic scan, not a guarantee about Git history or all possible secret formats. No Git metadata is packaged. Node dependencies are locked by package-lock. Python requirements/constraints contain no local file or credential URLs. Relative requirements references resolve. Package includes one checkpoint only. No source code was cosmetically changed.

Original .gitignore already excludes virtual environments, model/data outputs, node_modules, caches, environment files and scratch directories; duplicate ignore entries are harmless and were left untouched. Existing submission/research folders are retained locally. Use the ZIP for submission rather than uploading the development root. Generated audit artifacts and ZIP have not been committed.

## Known limitations and student actions

Live indoor accuracy is unreliable. Same-day staged tests found a bare head labeled With Helmet51.75%, a worn helmet missed, and conflicting predictions for a helmet held beside a bare head. Image upload of identical webcam frames matches those errors. Outdoor lighting was unavailable. Higher throughput does not imply accuracy improvement. Default live settings remain640/JPEG75/180ms. Existing optional640/70/80 setting measured11.00FPS versus5.49FPS on this laptop, with approximately115ms capture-to-render timing and no consistent latency improvement.

Use image detection as the primary viva demonstration and explain small-object/crowded-scene/lighting/domain-shift limitations. The local API is not a production authentication/multi-user service. Browser history is ephemeral, live counts repeat objects, there is no database and no video-file upload. No performance or accuracy results were fabricated or modified.

Final university-format DOCX report and PPTX presentation are separate deliverables and must still be checked by the student against official templates. This code package includes Markdown status and actual model evaluation reports, not fabricated final formatted documents. Check dataset/model/dependency redistribution terms before any public release; no public publication occurred here.

## Archive

Location: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\Helmet_Detection_FYP_Submission.zip`.
The exact final ZIP byte size, SHA-256 and verification results are recorded in the workspace audit's final Archive verification section and sibling `Helmet_Detection_FYP_Submission.zip.sha256`. This packaged audit is the pre-archive copy to avoid a self-referential archive checksum.

## Archive verification

ZIP size: **8,003,825 bytes (7.63 MiB)**. Entries: 95. ZIP opens; all CRC checks and packaged per-file SHA-256 checks pass. Checkpoint hash matches. Archive SHA-256: `011d7e03df755507efc81fb2bbc9ad767a46cf6f588423d77e93d6192e19d5f4`.
