"""One-epoch batch-54 training and validation on the frozen cloud v2 dataset."""
from argparse import Namespace
import json
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter
import traceback
from urllib.request import urlretrieve

import torch
import yaml

WORK = Path(__file__).resolve().parent
DATASET = Path("/kaggle/input/datasets/zunoorahmad19/helmet-detection-cloud-v2")
TOOLS = Path("/kaggle/input/datasets/zunoorahmad19/helmet-cloud-tools-v2/helmet-cloud-tools-v2-remediated")
MANIFEST = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
OFFICIAL = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
PINS = {
    "train.py": "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292",
    "evaluate.py": "6c4e2dc2bc4674ecf2bd3352128a6ef6f098db8d1d1a926a53b07254c1ce541d",
    "config.yaml": "f8c3adc9e2db4fdc5b24e4157638fe748427bd232f5dd453e5a61eb8087ef077",
    "requirements.txt": "2549f6a60438f10dbf7f9fe29a5081ec3e998ae7bc61a033c78c1dbc4319e3b8",
}


class BatchMemoryError(RuntimeError):
    """The original requested batch failed and Ultralytics tried to reduce it."""


def write(name, record):
    (WORK / name).write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def measure():
    free, total = torch.cuda.mem_get_info(0)
    return {"allocated_peak_bytes": torch.cuda.max_memory_allocated(0),
            "reserved_peak_bytes": torch.cuda.max_memory_reserved(0),
            "free_bytes": free, "total_bytes": total}


def execute(report):
    from hashlib import file_digest
    from importlib.metadata import PackageNotFoundError, version

    def sha(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    assert torch.cuda.is_available(), "CUDA unavailable"
    torch.cuda.set_device(0)
    assert torch.cuda.get_device_name(0) == "Tesla T4"
    assert torch.cuda.current_device() == 0
    torch.cuda.reset_peak_memory_stats(0)
    env = {"gpu": torch.cuda.get_device_name(0), "device": torch.cuda.current_device(),
           "cuda_available": True, "cuda": torch.version.cuda, "torch": torch.__version__,
           "python": sys.version.split()[0], "startup_memory": measure()}
    report["environment"] = env
    write("environment.json", env)
    assert torch.__version__ == "2.11.0+cu130" and torch.version.cuda == "13.0"
    assert sha(DATASET / "manifest.json") == MANIFEST
    assert all(sha(TOOLS / name) == expected for name, expected in PINS.items())
    sys.path.insert(0, str(TOOLS))
    import train

    assert Path(train.__file__).resolve() == TOOLS / "train.py"
    cfg, _, counts = train.load_inputs(DATASET, TOOLS / "config.yaml", "yolo11s")
    assert counts == {"train": 373, "val": 76, "test": 75}
    assert train.PRETRAINED_SHA256["yolo11s"] == OFFICIAL
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != "8.4.250":
        wheel = WORK / "ultralytics-8.4.250-py3-none-any.whl"
        urlretrieve("https://files.pythonhosted.org/packages/b0/06/5e1f3a4a72b9a8c2fc3f97dd6acd7f4b2ebf5e6eab09a499235c3d38628d/" + wheel.name, wheel)
        assert sha(wheel) == "ad49b91d0cc861a654556a3357ccf2ccbf108b1a49046f00ced7edc39065b6f2"
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)], check=True)
    os.environ.update(WANDB_MODE="disabled", MPLBACKEND="Agg", YOLO_CONFIG_DIR=str(WORK / "settings"))
    import ultralytics
    from ultralytics.utils.callbacks import default_callbacks

    assert ultralytics.__version__ == "8.4.250"
    for key in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        if key in ultralytics.settings:
            ultralytics.settings[key] = False
    env["ultralytics"] = ultralytics.__version__
    write("environment.json", env)
    weights = WORK / "yolo11s.pt"
    urlretrieve(f"{train.RELEASE}/{weights.name}", weights)
    train.verify_pretrained(weights, "yolo11s")
    # Keep mosaic active as in the baseline's first epoch.
    cfg["train"].update(epochs=1, batch=54, close_mosaic=0)
    option = cfg["train"]
    assert option["imgsz"] == 640 and option["amp"] and option["optimizer"] == "AdamW"
    config = WORK / "smoke_config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = WORK / "smoke_experiment"
    state = {"batch_sizes": [], "adamw_updates": [], "validation": []}
    report.update(manifest_sha256=MANIFEST, pretrained_sha256=OFFICIAL, dataset_counts=counts,
                  dataset_mount=str(DATASET), tools_mount=str(TOOLS), requested_training=option,
                  notes=["One epoch. Mosaic remains active.", "Ultralytics caps warmup to zero for one epoch.",
                         "AMP starts at scale 512, the actual YOLO11n scaler value after its first epoch."])
    report["training"] = state
    last_batch = None
    phase_start = None
    validation_start = None
    epoch_attempts = 0

    def train_start(trainer):
        nonlocal phase_start
        assert trainer.args.epochs == 1 and trainer.args.imgsz == 640
        assert trainer.batch_size == 54 and trainer.train_loader.batch_size == 54
        assert len(trainer.train_loader.dataset) == 373 and len(trainer.test_loader.dataset) == 76
        assert trainer.amp and trainer.device.index == 0 and trainer.world_size == 1
        assert isinstance(trainer.optimizer, torch.optim.AdamW)
        scaler = trainer.scaler.state_dict()
        state["default_amp_scale"] = scaler["scale"]
        scaler["scale"] = 512.0
        trainer.scaler.load_state_dict(scaler)
        state["amp_initial_scale"] = trainer.scaler.get_scale()
        trainer_data = yaml.safe_load(Path(trainer.args.data).read_text())
        assert set(trainer_data) == {"path", "train", "val", "names"}
        assert trainer_data["train"] == "images/train" and trainer_data["val"] == "images/val"
        state.update(effective_batch=54, image_size=640, amp=bool(trainer.amp),
                     epoch_validation_loader_batch=trainer.test_loader.batch_size)
        original_preprocess = trainer.preprocess_batch

        def capture_batch(batch):
            nonlocal last_batch
            value = original_preprocess(batch)
            images = value["img"]
            assert tuple(images.shape[1:]) == (3, 640, 640)
            assert all(Path(name).parent == DATASET / "images/train" for name in value["im_file"])
            assert len(set(value["im_file"])) == len(value["im_file"]) == len(images)
            last_batch = {"size": len(images), "shape": list(images.shape)}
            state["batch_sizes"].append(len(images))
            return value

        def optimizer_finished(optimizer, args, kwargs):
            # Fused AdamW's step hook can fire even if GradScaler rejected the batch.
            found_inf = getattr(optimizer, "found_inf", None)
            if found_inf is not None and found_inf.item():
                state["amp_skipped_updates"] = state.get("amp_skipped_updates", 0) + 1
                return
            steps = [s["step"] for s in optimizer.state.values() if "step" in s]
            step = int(steps[0].item()) if steps else 0
            if step > len(state["adamw_updates"]):
                state["adamw_updates"].append({**last_batch, "step": step})
                print("SMOKE_ADAMW_UPDATE", json.dumps(state["adamw_updates"][-1]), flush=True)

        trainer.preprocess_batch = capture_batch
        trainer.optimizer.register_step_post_hook(optimizer_finished)
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        phase_start = perf_counter()

    def epoch_start(trainer):
        nonlocal epoch_attempts
        epoch_attempts += 1
        if trainer.batch_size != 54:
            raise BatchMemoryError(f"CUDA memory failure triggered Ultralytics batch reduction to {trainer.batch_size}; stopped before a smaller batch ran.")
        assert epoch_attempts == 1

    def epoch_end(trainer):
        torch.cuda.synchronize(0)
        state.update(epoch_batches_completed=True, duration_seconds=perf_counter() - phase_start, memory=measure())
        assert state["batch_sizes"] == [54] * 6 + [49]
        state["amp_end_scale"] = trainer.scaler.get_scale()
        print("SMOKE_TRAINING_BATCHES_COMPLETE", json.dumps(state), flush=True)

    def val_start(validator):
        nonlocal validation_start
        assert validator.args.split == "val"
        assert Path(validator.data["val"]) == DATASET / "images/val"
        assert len(validator.dataloader.dataset) == 76
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        validation_start = perf_counter()

    def val_end(validator):
        torch.cuda.synchronize(0)
        state["validation"].append({
            "mode": "epoch" if validator.training else "final_checkpoint",
            "duration_seconds": perf_counter() - validation_start,
            "memory": measure(), "images": len(validator.dataloader.dataset), "image_size": validator.args.imgsz,
            "loader_batch": validator.dataloader.batch_size,
            "metrics": {key: float(value) for key, value in validator.metrics.results_dict.items()},
        })

    observers = {
        "on_train_start": train_start, "on_train_epoch_start": epoch_start, "on_train_epoch_end": epoch_end,
        "on_val_start": val_start, "on_val_end": val_end,
    }
    for event, observer in observers.items():
        default_callbacks[event].append(observer)
    train.train(Namespace(dataset=DATASET, config=config, model="yolo11s", pretrained=weights,
                          manifest_sha256=MANIFEST, resume_from=None, recovery_export_dir=None,
                          output=result, preflight=False))
    metadata = json.loads((result / "experiment.json").read_bytes())
    assert metadata["status"] == "completed" and metadata["epochs_completed"] == 1
    assert metadata["effective_batch"] == 54 and metadata["effective_amp"]
    assert any(entry["mode"] == "epoch" for entry in state["validation"])
    run = result / metadata["run_directory"]
    for name, checksum in metadata["artifact_sha256"].items():
        assert sha(run / name) == checksum
    state.update(epochs_completed=1, optimizer_updates=len(state["adamw_updates"]),
                 checkpoint_bytes=(run / "weights/last.pt").stat().st_size)
    report["checkpoints"] = {name: value for name, value in metadata["artifact_sha256"].items() if name.endswith(".pt")}
    write("training_metadata.json", metadata)
    write("validation_metadata.json", {"split": "val", "runs": state["validation"]})
    assert any(item["size"] == 54 for item in state["adamw_updates"]), "No full batch advanced AdamW state."
    report["outcome"] = "PASS"


report = {"outcome": "FAIL — CONFIGURATION", "held_out_evaluation": False, "full_training": False}
try:
    execute(report)
except Exception as exc:
    traceback.print_exc()
    msg = str(exc)
    if isinstance(exc, BatchMemoryError) or any(word in msg.lower() for word in (
        "out of memory", "cublas_status_alloc_failed", "cudnn_status_internal_error", "cuda error",
    )):
        report["outcome"] = "FAIL — CUDA/MEMORY"
    report["error"] = {"type": type(exc).__name__, "message": msg}
    if torch.cuda.is_available():
        report["memory_at_error"] = measure()
finally:
    write("smoke_test_report.json", report)
    print("SMOKE_REPORT", json.dumps(report, default=str), flush=True)
