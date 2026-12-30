# Helmet detector improvement on Kaggle

Phase 1 prepares the experiment and leaves training disabled. Review the [dataset audit](DATASET_AUDIT.md) before using GPU quota. The cloud workflow has its own entry points and output paths. The web and desktop applications continue using `models/helmet_demo.pt`.

## 1. Review and freeze the split

The training candidate is `data/processed/helmet_detection_cloud_v2/`. It derives from the conservative 535-image v1 proposal. The reviewed dataset retains 524 images and preserves the v1 training split. See the [authorization report](AUTHORIZATION_REPORT.md) for the eight decisions, statistics, and pinned manifest. v1 and its audit remain available.

To reproduce the reviewed dataset into a new folder, run from the repository root in PowerShell:

```powershell
.\.venv-demo\Scripts\python.exe -m cloud_training.freeze_reviewed_split --output data/processed/helmet_detection_cloud_recheck
Get-FileHash data\processed\helmet_detection_cloud_v2\manifest.json
Get-FileHash data\processed\helmet_detection_cloud_recheck\manifest.json
```

If review finds additional related images, use `--related path/to/pairs.json` and a fresh output directory. The JSON format is an array of pairs such as `[["train/BikesHelmets558.png", "val/BikesHelmets8.png"]]`. Each key is the image's original split and filename as listed in the audit. The script keeps linked candidates together, including uncertain pairs. Confirm distribution and freeze the approved manifest before training. If exact duplicate groups should be recovered, reconcile their differing annotations first.

## 2. Attach the assets to a Kaggle notebook

1. After the split is approved, create a **private Kaggle Dataset** from the contents of the approved output directory. Upload the `dataset.yaml`, `manifest.json`, `audit.json`, `images/`, and `labels/` hierarchy together. A ZIP is suitable if Kaggle extracts it into that hierarchy. Check the mounted folder for `manifest.json` and the image and label split directories before proceeding.
2. Create a separate private input from `data/processed/helmet_cloud_v2_upload/helmet-cloud-tools-v2-remediated.zip`, with `train.py`, `evaluate.py`, `config.yaml`, and `requirements.txt` exposed as files. Import [Kaggle_Training.ipynb](Kaggle_Training.ipynb) and attach both inputs through **Add Input**. Detach the earlier tools package if it is still attached.
3. The first cell finds the dataset by its frozen manifest hash and locates the tools anywhere under `/kaggle/input`, including nested mounts. If multiple matching folders are attached, set `DATASET` and `SCRIPTS` explicitly. It prints the actual mounted paths and verifies every image and label checksum. Update `MANIFEST_SHA256` only if approving a newly reviewed split.
4. For the approved run, select an available **GPU** accelerator in notebook settings. Start with `MODEL = 'yolo11n'` and a fresh `RUN_NAME`. This workflow uses one CUDA device and records the GPU name, memory, and software versions at runtime. Kaggle's CUDA-enabled PyTorch is reused.
5. Enable Internet access for installing the pinned Ultralytics package and downloading its official v8.3.0 pretrained checkpoint. If the official checkpoint is attached as a private input, set `PRETRAINED` to its exact mounted path. The launcher verifies the pinned release bytes before loading any fresh initialization checkpoint.
6. Run the path, GPU, and recovery cells with all run switches off. The GPU cell supports both architectures. It checks the official weight hash for a fresh run or validates an explicit trusted snapshot for a resume. It uses a blank synthetic image for the GPU forward pass. Training requires successful GPU preflight and a saved-probe readback.
7. Run the recovery probe cell and record its SHA-256. Download the probe ZIP to local disk while the Kaggle session is alive, or use **Save Version → Quick Save** and explicitly enable saving output files under **Advanced Options**. Confirm the ZIP appears in that saved version's Output. If that setting is unavailable, download directly. In a fresh session, attach the saved probe as a private input (or attach the saved notebook output), fill in `RECOVERY_READBACK` and `EXPECTED_PROBE_SHA256`, and rerun the recovery cell. The ZIP must match the checksum and manifest marker. The initial write under `/kaggle/working` alone is not proof of persistence. **Save & Run All** re-executes the notebook and does not preserve an existing interactive run's recovery ZIP by itself. See [Kaggle's Quick Save output instructions](https://www.kaggle.com/product-feedback/161328).
8. Actual Kaggle resume remains unverified. After separate authorization, verify it on a tiny synthetic dataset by interrupting a short run after a checkpoint, saving the recovery ZIP outside the session, and resuming in a fresh session. Confirm the next epoch and restored optimizer/LR state. Before starting the FYP run, complete that check and get explicit authorization. Then choose YOLO11n, leave `RESUME_FROM = None`, use a fresh run name, enable training, and run the training cell by itself with validation, selection, and test switches off.

See [Kaggle's notebook documentation](https://www.kaggle.com/docs/notebooks) for GPU settings and [Ultralytics' training settings](https://docs.ultralytics.com/modes/train) for AutoBatch and training flags.

## 3. Compare models using validation

The starting configuration is pretrained YOLO11n, 640 px, up to 100 epochs, patience 20, AdamW at `lr0: 0.001`, seed 42, and configurable geometric/color augmentation. Ultralytics chooses the batch for the available GPU (`-1` targets roughly 60% of GPU memory). The launcher retries with batch 4 on a recognized memory or AutoBatch profiling failure. GPU runtime behavior has to be verified in Kaggle. A manually chosen integer batch is also supported.

Use a new run name and `MODEL = 'yolo11s'` for the comparison. Keep the approved manifest, 640 px resolution, seed, and settings fixed. Record any difference in effective batch. Choose using validation precision, recall, mAP, and speed, then freeze the selected checkpoint. For a fair deployment-speed comparison, run both models on the same hardware, input size, and evaluation batch. Ultralytics reports milliseconds per image for inference stages. That measurement is different from end-to-end webcam FPS, which includes capture, transfers, and rendering.

Run each completed experiment's validation evaluation with the same device, batch, resolution, software versions, and frozen manifest. Compare validation results before accessing test. Choose the winner, set `RUN_NAME` to its run, and set `SELECTED_CHECKPOINT` to that run's explicit `weights/best.pt` path. With training, validation, and test switches off, set `FREEZE_SELECTION = True` and run the export cell. It writes `model_selection.json` once. Preserve that file and the winning validation `metrics.json`. Then turn `FREEZE_SELECTION` off. Only the frozen winner may be scored with `RUN_FINAL_TEST = True` and the same evaluation runtime settings. Keep test off throughout model selection.

## 4. Export and inspect the outputs

Set `EXPORT = True` and run the final notebook cell. Download the `*_export.zip` files from **Output** before ending the session. Each run uses a separate directory under `/kaggle/working`.

### Recover an interrupted run

- After a checkpoint save, the launcher atomically publishes `<run>/recovery.zip` with optimizer-bearing `last.pt`, `best.pt`, run metadata, and `recovery.json` with per-file checksums. With a verified writable persistent mount, set `RECOVERY_EXPORT_DIR` to mirror the ZIP there after each save. Otherwise download or Quick Save the ZIP while the session is alive. Verify the destination with the saved-probe readback before enabling training. A snapshot that only exists under `/kaggle/working` can be lost.
- Attach your own extracted recovery ZIP to a new session. Set `RESUME_FROM` to its directory containing `experiment.json`, leave `PRETRAINED = None`, keep the same architecture and approved manifest, and use a new `RUN_NAME`. The launcher recreates the train/validation YAML with current mount paths. Resume requires a checkpoint with optimizer state. Completed runs should be exported using the final export cell.
- Only load checkpoints produced by your own run. Verify that a recovery ZIP has been saved outside the session before depending on it.

| Output | Contents |
| --- | --- |
| `<run>/experiment.json` | GPU, versions, requested settings, effective batch and AMP, determinism, completed epochs, early stopping, status and artifact checksums |
| `<run>/manifest.json`, `cloud_config.yaml`, `dataset_train.yaml` | Frozen split and experiment configuration |
| `<run>/training/weights/{best,last}.pt` | Best validation checkpoint and last checkpoint. A fallback run writes to `training_fallback/`. |
| `<run>/training/{args.yaml,results.csv}` and plots | Resolved config, per-epoch metrics, and train/validation box, classification, and distribution focal losses |
| `<run>_val/metrics.json`, `<run>_test/metrics.json` | Separate overall/per-class precision, recall, mAP50, mAP50–95, and speed measurements |
| `<run>_{val,test}/plots/` | Confusion matrices and precision-recall curves generated by Ultralytics |

Download approved experiment assets into separate folders such as `models/experiments/yolo11n_v1/`. Keep the current demo weights in place until a later deployment decision.

## Local verification

```powershell
.\.venv-demo\Scripts\python.exe -m cloud_training.train --dataset data/processed/helmet_detection_cloud_v2 --output models/experiments/yolo11n_reviewed_v2 --manifest-sha256 b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99 --preflight
.\.venv-demo\Scripts\python.exe -m pytest tests -q
```

The preparation and preflight commands run without CUDA. Training requires CUDA and a new output directory. No new training run is part of this preparation phase.
