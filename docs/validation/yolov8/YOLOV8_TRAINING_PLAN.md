# YOLOv8 head/helmet training and comparison plan

Status: pipeline preparation complete pending final test verification; **no training started**. Production remains the frozen YOLO11n application. Actual university architecture compliance is not complete.

## Inspected implementation and dependency decision

Existing cloud_training/train.py validates official YOLO11 checkpoints, architecture/config and frozen splits; its evaluate.py enforces frozen model selection for held-out scoring. These utilities cannot be redirected to YOLOv8 without weakening explicit protections. They were left untouched. Dataset preparation/cleaning stays unchanged. New common/train/compare modules implement independent read-only verification, copied data staging and YOLOv8 provenance checks.

The existing runtime is Python3.10.11, torch2.7.1+cpu, Ultralytics8.4.250. Both official YOLOv8n and YOLOv8s checkpoints were actually loaded and their C2f detection architecture/depth/width verified (legacy checkpoint YAML lacks newer scale/filename keys). No packages were installed or upgraded. Local CUDA=false; no CUDA device or memory is available to this runtime. Historical Kaggle T4 availability is not current GPU evidence. Cloud GPU remains unverified. Automatic dependency installation is disabled in the new launcher/evaluator process. If Kaggle has a different Ultralytics version or lacks a package, stop and obtain approval before installation; do not replace its CUDA PyTorch automatically.

Official [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/) identifies YOLOv8 model variants. Download source for each initialization is the pinned [Ultralytics assets v8.3.0 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Generic pretrained80-class weights are transferred into a2-class detector during future training; generic COCO labels are not the helmet mapping.

| Initialization | Bytes | SHA-256 |
|---|---:|---|
| yolov8n.pt |6549796|f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36|
| yolov8s.pt |22588772|1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a|

Separate copies are in yolov8_training/pretrained, with provenance.json. Hashes were calculated from official pinned-release HTTPS downloads; GitHub's asset API reports digest=null. They are not claimed as upstream-signed published hashes. The launcher pins these bytes and rejects YOLO11/demo/modified files. No production weight is used as initialization.

## Frozen data and scope

Use only frozen Cloud v2:373train/76val/75held-out,524images,991objects. See DATASET_VERIFICATION.md/.json. Preserve classes0 With Helmet,1 Without Helmet. Intended annotation is the person's head: worn helmet versus no worn helmet. Standalone helmets are outside scope. Known ambiguous/unworn-helmet examples require a separate semantic audit; do not edit this frozen dataset or pretend numeric checks certify annotation scope. Any later approved correction must use a new version/manifest and equivalent new splits, not overwrite v2.

Frameworks may write label-cache files even when cache=False. Therefore each fresh experiment copies only train/validation files, verifies their copied checksums and trains on these writable copies. Original source data never receives framework cache writes. Comparison copies validation only; its required train YAML entry aliases the same validation directory, but only model.val(split='val') is invoked and no training occurs. No test images are copied or fed into a model. Full frozen manifest is retained only as provenance.

## Controlled configurations

Separate configs: yolov8_training/configs/yolov8n.yaml and yolov8s.yaml. Same conditions:imgsz640,max50epochs,patience10,AdamW lr0.001/lrf0.01,weight_decay0.0005,batch8,seed42,deterministic where supported,2workers,AMP requested and runtime-recorded. Moderate HSV0.01/0.25/0.20,rotation5,translate0.05,scale0.20,horizontal flip0.5,vertical flip0,mosaic0.3,close_mosaic10,mixup0. No thresholds selected from the test set.

A single NVIDIA GPU0 is required. No silent CPU training fallback and no automatic OOM/batch retry. If memory requires a smaller batch, use a separately documented override and memory reason. Prefer the same sustainable batch for both architectures; otherwise acknowledge different effective optimization conditions. Exact same configs beyond batch, same manifest, library versions, seed and selection split are enforced by comparison. Determinism is requested, not a cross-hardware bitwise guarantee. No improved accuracy is promised.

## Preflight now (safe; never trains)

From project root:

```powershell
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8n --preflight
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8s --preflight
```

These commands verify real initialization, data, versions and GPU. Preflight may complete successfully while reporting ready_for_gpu_training=false and explicit blockers. --report writes a new report only; existing reports are never overwritten. Both local reports are currently NO-GO for GPU training.

## Future training only after approval and verified GPU

The following are future commands, not runs already performed. Use a new timestamp and preserve all prior directories:

```powershell
$y8RunStamp = Get-Date -Format yyyyMMdd_HHmmss
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8n --train --output "models/experiments/yolov8n_cloud_v2_$y8RunStamp"
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8s --train --output "models/experiments/yolov8s_cloud_v2_$y8RunStamp"
```

A config/memory batch override uses --batch N --batch-reason 'measured GPU memory reason'; it is never automatic. Launcher verifies before creating the unique output, uses new training subdirectory and does not resume an older run. Save artifacts:best.pt,last.pt,args.yaml,results.csv,console.log,curves/plots,requested config,source hashes,environment,full frozen provenance manifest,staged input hash inventory and experiment metadata. Metadata stores actual epochs, actual batch, AMP and best epoch if framework exposes them; unknown values remain null. Interrupted/failed runs are marked as such, never completed by assumption.

Every fifth saved epoch creates an artifact/recovery ZIP with checkpoint bytes and checksum; final/failure export creates experiment_export.zip plus SHA256SUMS.json and ZIP checksum. Staged datasets/nested recovery ZIPs are excluded from model exports. Periodic snapshots are intended to retain epoch-time optimizer state; no real GPU resume/recovery was tested and there is no automatic resume command. End-of-run checkpoints may be optimizer-stripped by Ultralytics. A hard termination can bypass final export; externally download snapshots during a cloud session. Do not claim persistence from /kaggle/working alone.

## Comparison after both runs complete

```powershell
.\.venv-demo\Scripts\python.exe -m yolov8_training.compare --nano models/experiments/ACTUAL_YOLOV8N_RUN --small models/experiments/ACTUAL_YOLOV8S_RUN --output models/experiments/NEW_YOLOV8_COMPARISON --device cpu
```

Replace example directories with actual completed runs. Both checkpoint hashes/provenance, common configuration and data are checked. Only the original76-image validation split is scored. Comparison has no held-out-test flag. Outputs:overall/per-class precision,recall,AP50/AP50-95,F1,confusion matrix/normalized plot,PR/F1 curves where emitted,raw predictions,comparison.json,COMPARISON.md and export/checksums. F1 is2PR/(P+R) per class at the validator's common best-mean-F1 operating point; macro F1 is the mean class F1. It is not a threshold tuned on held-out test.

Validation options are fixed across models:640,conf0.001,NMS IoU0.7,max_det300,batch1. These evaluator metrics differ from application's conf0.25/IoU0.45 operating point. No default application thresholds change. Timing uses5warmup+30 measured predictions on the same validation frames at application settings, CUDA synchronization where applicable, and reports model load,median/p95/mean pipeline ms and1/mean latency throughput. It excludes image decode/HTTP/browser rendering and must not be called webcam display FPS. Models run sequentially, so thermal/order effects remain; repeat/interleave before strong speed claims. Validation guides model choice; do not reuse it as independent final generalization evidence.

## Kaggle workflow

Upload complete yolov8_training folder including both pretrained files/configs and the original frozen Cloud v2 dataset as private inputs. Open Kaggle_YOLOv8.ipynb. It discovers actual mounted directories by content/hash; no account or mount slug is assumed. Inputs must expose extracted files. Tool files are copied to a unique working directory; data stays immutable and new staging handles caches. Notebook checks installed versions without pip, verifies data and weights, reports GPU model/free/total memory and runs both preflights. If no GPU or dependency mismatch, stop; request an appropriate approved environment rather than force CPU or install silently.

RUN_TRAINING=False,RUN_COMPARISON=False,EXPORT=False are saved defaults. After authorization, select one architecture/run. Train the other separately under equivalent conditions. Once both finish, supply actual completed run directories and enable comparison. Export creates checksum-verified copies/download links. Download outputs and verify locally; committing a notebook can rerun enabled cells, so review switches before saving/running a version. No current Kaggle connection or cloud GPU was used/tested in this task.

## Remaining blockers

Local CUDA unavailable; actual cloud GPU/dependencies/mounts unverified. No YOLOv8 training, resulting accuracy, comparison metrics or deployment exists. Head-only annotation semantic certification remains incomplete. Notebook is locally syntax/safety/discovery-tested, not executed in Kaggle. Automatic cross-session training recovery is not implemented. Production remains YOLO11 until a future separately authorized YOLOv8 integration. Existing YOLO11 records/results remain valid historical evidence under their original architecture label.
