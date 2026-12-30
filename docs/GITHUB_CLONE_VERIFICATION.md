# GitHub clone preparation verification

30 December 2026. Prepared the repository for the current YOLOv8s browser/desktop presentation. No training, held-out inference, checkpoint changes or production behavior changes were made.

## Included

- Backend, frontend, shared detector, desktop/camera modules and all existing Python/browser tests.
- Dependency requirements, frontend package-lock.json, Vite/Playwright configuration.
- Three unique registered best checkpoints: current YOLOv8s, YOLOv8n rollback and YOLO11n rollback. Last/recovery/generic checkpoint duplicates are excluded.
- Frozen cloud v2 manifest/YAML/audit metadata, one validation PNG and its original label, for the existing image/API/browser tests. Full training/test data are excluded.
- Preparation/training scripts, configurations and notebooks; training metadata/CSV/curves; validation and held-out reports; submission/viva/runbook documentation.

The source dataset and personal webcam captures stay local. Full generated submission folders are not duplicated into Git. The second-laptop instructions are in [CLONE_SETUP.md](CLONE_SETUP.md).

## Verification actually performed

Created an isolated folder from the staged Git tree using git archive, so ignored working-directory files were absent. This is a Git snapshot verification, not an already completed remote GitHub clone or a physical second-laptop test.

- Python: **120 passed, 1 skipped, 2 warnings in13.08s**. The skipped cloud serialization test explicitly requires optional original generic `models/yolo11n.pt`; the three registered application checkpoints are present and their real loading/class tests pass. Two pre-existing FastAPI/Starlette deprecation warnings remain. No tests were weakened.
- Frontend: installed its locked dependencies in the isolated copy with npm ci --offline; production build passed (Vite7.3.8).
- Browser/tracking: **10 passed in11.0s** with isolated backend/frontend instances on ports8766/5174. Real image upload, API error handling, history, model info and mocked browser camera/frame requests were exercised. Temporary verification servers were stopped afterward; existing application servers were left alone.
- Health in isolated backend: status=ok, model_loaded=true, model=Ultralytics YOLOv8s, classes0 With Helmet and1 Without Helmet.
- Copied manifest, sample PNG/label, training configuration files and all registered checkpoint bytes matched their originals. Added .gitattributes disables text conversion for immutable hashes/evidence and makes normal source line endings predictable.
- All2156 files protected by the previous preservation snapshot remained unchanged in the source directory.
- Staged candidates were checked for excluded data/environments and common credential patterns; no hits were found. This is a bounded pattern check, not a formal comprehensive secret audit.

The isolated copy reused this laptop's existing Python environment; a fresh Python dependency installation on another laptop has not been independently performed. Frontend dependencies were independently installed in the isolated copy from local npm cache. A non-blocking npm esbuild postinstall-policy warning appeared; the subsequent actual production build passed. Network credential authentication and remote push status must be reported separately; this document does not assert a push succeeded.

## Model identity

Selected file: `models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt`.
SHA-256: `735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd`.

Frozen manifest SHA-256: `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99`.

Ordinary Git binary blobs contain these checkpoints; no Git LFS fetch is needed. Environments/node_modules must be installed after cloning. The full dataset and last.pt checkpoints must be supplied separately for full notebook reruns/training verification; presentation does not require them.

## Remaining limits

The final model still has documented live classification limitations. This verification used mocked browser camera input, not staged bare/worn/held-helmet scenarios or a physical camera on the second laptop. Keep model scores and errors visible. Do not rerun held-out evaluation or training for setup. Formal university report/presentation assembly is separate from Git cloning.
