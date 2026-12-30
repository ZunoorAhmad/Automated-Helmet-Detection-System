# University requirement mapping: YOLOv8 head/helmet detection

Basis: student's formal university decision supplied30 December2026. The exact required architecture is YOLOv8; YOLO11 does not satisfy that requirement. **Full university compliance is NOT complete.** This document maps prepared code to requirements; it does not claim a trained/evaluated/deployed YOLOv8 application.

| Requirement | Evidence | Current status |
|---|---|---|
| YOLOv8 detection architecture | Official pinned yolov8n.pt/yolov8s.pt, checksums, actual architecture load checks; configs and independent launcher | Initialization and pipeline prepared; no helmet-trained YOLOv8 |
| Head With Helmet=0 / Without Helmet=1 | Frozen class mapping verified; staged labels preserved; trained checkpoint mapping guard in evaluator | Structural mapping verified; semantic label audit incomplete |
| Standalone helmets out of scope | Explicit task/annotation scope in plan; existing false-positive report includes helmet resting on motorcycle in BikesHelmets662 | Intended scope recorded; existing data/model behavior not certified to follow it |
| Transfer learning,640,AdamW,50epochs,seed42 | Equivalent configs with official generic initialization; GPU-only launch gate | Implemented and preflight tested; actual training not performed |
| Original train/validation isolation | Frozen manifest/file validation and copied train/val-only runtime YAML | Passed local structural/checksum checks; test integrity only, no scoring |
| Immutable data and previous experiments | New directories, read-only checks, staging to avoid framework caches, output collision refusal | Verified with preservation inventory; original YOLO11 scripts/application unchanged |
| Honest metrics and controlled n/s comparison | Validation-only comparison evaluator, per-class P/R/AP/F1/confusion/timing export | Implemented/tests pass; no real YOLOv8 helmet metrics available |
| Reproducibility and artifacts | Configuration,source/environment/hash inventory,logs,checkpoints,recovery/export | Safeguards tested with synthetic fixtures; real GPU execution/recovery not verified |
| GPU-backed execution | environment/preflight and notebook version/GPU gates | Local CPU-only; current cloud availability unverified |
| Notebook demonstration | Kaggle_YOLOv8.ipynb visualization/preflight/training/validation/comparison/export cells | Prepared with execution switches disabled; not run in Kaggle |
| Final YOLOv8 application | Existing FastAPI/React/Tkinter still use frozen YOLO11n | NOT implemented/integrated by this task; later trained-model review/integration required |

No labels were changed to force semantic compliance. Existing YOLO11 metrics must not be renamed YOLOv8 results. The new official pretrained files are generic COCO initialization, not finished helmet models. Neither weights nor a new architecture alone establish accurate live wearing classification. A future YOLOv8 model must be trained, validated and reviewed before deployment, and original held-out test/model-selection records remain untouched.

Primary architecture reference: [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/). Current local reports: DATASET_VERIFICATION.md, PREFLIGHT_YOLOV8N.json and PREFLIGHT_YOLOV8S.json. Final tests/preservation are recorded separately in VERIFICATION.json.
