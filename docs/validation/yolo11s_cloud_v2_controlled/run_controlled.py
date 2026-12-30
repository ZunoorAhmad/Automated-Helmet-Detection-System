"""Run the single authorized YOLO11s comparison with AMP and recovery monitoring."""

from argparse import Namespace
from csv import DictReader
from hashlib import file_digest
import json
import math
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import torch
import yaml

from baseline_storage import publish_private_version, sha256_file, verify_with_retry

WORK = Path(__file__).resolve().parent
NAME = "yolo11s_cloud_v2_controlled_20261227_r01"
DATA = Path("/kaggle/input/datasets/zunoorahmad19/helmet-detection-cloud-v2")
TOOLS = Path("/kaggle/input/datasets/zunoorahmad19/helmet-cloud-tools-v2/helmet-cloud-tools-v2-remediated")
HANDLE = "zunoorahmad19/helmet-yolo11s-v2-controlled-recovery-20261227"
MANIFEST = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
OFFICIAL = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
PINS = {
    "train.py": "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292",
    "evaluate.py": "6c4e2dc2bc4674ecf2bd3352128a6ef6f098db8d1d1a926a53b07254c1ce541d",
    "config.yaml": "f8c3adc9e2db4fdc5b24e4157638fe748427bd232f5dd453e5a61eb8087ef077",
    "requirements.txt": "2549f6a60438f10dbf7f9fe29a5081ec3e998ae7bc61a033c78c1dbc4319e3b8",
}


class SafeStop(RuntimeError):
    """Stop after recovery has been saved or if its publication fails."""


def emit(tag, value):
    print(tag, json.dumps(value, default=str), flush=True)


def main():
    from importlib.metadata import PackageNotFoundError, version

    torch.cuda.set_device(0)
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4"
    assert torch.cuda.current_device() == 0
    assert torch.__version__ == "2.11.0+cu130" and torch.version.cuda == "13.0"
    assert sha256_file(DATA / "manifest.json") == MANIFEST
    assert all(sha256_file(TOOLS / name) == pin for name, pin in PINS.items())
    sys.path.insert(0, str(TOOLS))
    import train

    assert Path(train.__file__).resolve() == TOOLS / "train.py"
    config, _, counts = train.load_inputs(DATA, TOOLS / "config.yaml", "yolo11s")
    assert counts == {"train": 373, "val": 76, "test": 75}
    declared = json.loads((DATA / "audit.json").read_bytes())["counts"]
    assert [declared[s]["objects"] for s in ("train", "val", "test")] == [715, 139, 137]
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != "8.4.250":
        wheel = WORK / "ultralytics-8.4.250-py3-none-any.whl"
        urlretrieve("https://files.pythonhosted.org/packages/b0/06/5e1f3a4a72b9a8c2fc3f97dd6acd7f4b2ebf5e6eab09a499235c3d38628d/" + wheel.name, wheel)
        assert sha256_file(wheel) == "ad49b91d0cc861a654556a3357ccf2ccbf108b1a49046f00ced7edc39065b6f2"
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)], check=True)
    os.environ.update(WANDB_MODE="disabled", MPLBACKEND="Agg", YOLO_CONFIG_DIR=str(WORK / "settings"))
    import ultralytics
    from ultralytics.nn.tasks import torch_safe_load
    from ultralytics.utils.callbacks import default_callbacks

    assert ultralytics.__version__ == "8.4.250"
    for key in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        if key in ultralytics.settings:
            ultralytics.settings[key] = False
    weights = WORK / "yolo11s.pt"
    urlretrieve(f"{train.RELEASE}/{weights.name}", weights)
    train.verify_pretrained(weights, "yolo11s")
    assert sha256_file(weights) == OFFICIAL
    version_number = verify_with_retry(HANDLE, {
        "smoke_test_report.json": "415089e2e199a4a08515f907f4bda87860b35c1f42c644365123e6bdc3c621d2",
    })
    assert version_number == 2
    config["train"].update(batch=54, warmup_epochs=3.0, warmup_bias_lr=0.1, warmup_momentum=0.8, nbs=64, cos_lr=False)
    config_path = WORK / "cloud_config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output, evidence, val = (WORK / name for name in (NAME, "evidence", NAME + "_val"))
    evidence.mkdir(exist_ok=False)
    progress, recovery, best = [], [], {}
    batch = {}
    amp = {}
    warmup = {}
    failed_epochs = 0
    start = perf_counter()
    original_recovery = train.save_recovery
    free, total = torch.cuda.mem_get_info(0)
    emit("CONTROLLED_PREFLIGHT", {
        "data": str(DATA), "tools": str(TOOLS), "manifest": MANIFEST, "weights": OFFICIAL,
        "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0), "free_bytes": free, "total_bytes": total,
        "recovery_version": version_number, "settings": config["train"],
    })

    def train_start(trainer):
        assert trainer.device.index == 0 and trainer.world_size == 1 and trainer.amp
        assert trainer.args.imgsz == 640 and trainer.train_loader.batch_size == 54
        assert len(trainer.train_loader.dataset) == 373 and len(trainer.test_loader.dataset) == 76
        assert isinstance(trainer.optimizer, torch.optim.AdamW)
        assert set(yaml.safe_load(Path(trainer.args.data).read_text())) == {"path", "train", "val", "names"}
        warmup.update(configured_epochs=trainer.args.warmup_epochs,
                      effective_iterations=trainer._get_warmup_iterations(len(trainer.train_loader)))
        state = trainer.scaler.state_dict()
        warmup["default_initial_scale"] = state["scale"]
        state["scale"] = 64.0
        trainer.scaler.load_state_dict(state)
        warmup["initial_scale"] = trainer.scaler.get_scale()
        train.dump(evidence / "amp_setup.json", warmup)
        original_prepare, original_step = trainer.preprocess_batch, trainer.optimizer_step

        def prepare(value):
            value = original_prepare(value)
            batch["size"] = len(value["img"])
            assert tuple(value["img"].shape[1:]) == (3, 640, 640)
            return value

        def read_step():
            # The state exists after AdamW attempts an update, including overflow skips.
            state = next(iter(trainer.optimizer.state.values()), {})
            return int(state["step"].item()) if "step" in state else 0

        def step():
            before, scale_before = read_step(), trainer.scaler.get_scale()
            original_step()
            after, scale_after = read_step(), trainer.scaler.get_scale()
            if after < before or after > before + 1:
                raise RuntimeError("Unexpected AdamW state-step transition")
            amp["attempts"] += 1
            amp["successful"] += int(after > before)
            amp["skipped"] += int(after == before)
            amp["full_batch_successful"] += int(after > before and batch["size"] == 54)
            amp["scaler_events"].append([batch["size"], scale_before, scale_after, after > before])

        trainer.preprocess_batch = prepare
        trainer.optimizer_step = step

    def epoch_start(trainer):
        if trainer.batch_size != 54:
            raise SafeStop(f"Ultralytics attempted to reduce batch to {trainer.batch_size}; no smaller batch ran.")
        amp.clear()
        amp.update(attempts=0, successful=0, skipped=0, full_batch_successful=0,
                   start_scale=trainer.scaler.get_scale(), scaler_events=[])

    def save_and_monitor(trainer, run_path, export_dir):
        nonlocal failed_epochs
        original_recovery(trainer, run_path, export_dir)
        epoch = trainer.epoch + 1
        best_hash = sha256_file(trainer.best)
        if best_hash != best.get("unstripped_sha256"):
            checkpoint, _ = torch_safe_load(trainer.best)
            best.update(epoch=checkpoint["epoch"] + 1, fitness=float(checkpoint["train_metrics"]["fitness"]),
                        unstripped_sha256=best_hash)
        path = trainer.save_dir / "results.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            row = list(DictReader(stream))[-1]
        assert int(row["epoch"]) == epoch and all(math.isfinite(float(x)) for x in row.values())
        free, total = torch.cuda.mem_get_info(0)
        record = {
            **{key: float(value) for key, value in row.items()}, "epoch": epoch, "best_epoch": best["epoch"],
            "best_fitness": best["fitness"], "effective_batch": trainer.batch_size, "amp": bool(trainer.amp),
            "amp_steps": {**amp, "end_scale": trainer.scaler.get_scale()},
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0), "gpu_free_bytes": free, "gpu_total_bytes": total,
        }
        progress.append(record)
        train.dump(evidence / "training-progress.json", progress)
        emit("CONTROLLED_EPOCH", record)
        bad_amp = epoch > 3 and (not amp["attempts"] or amp["skipped"] > amp["attempts"] / 2)
        failed_epochs = failed_epochs + 1 if bad_amp else 0
        stop = ("Majority of optimizer updates skipped in two consecutive post-warmup epochs." if failed_epochs >= 2
                else "Session time guard reached at a completed checkpoint." if perf_counter() - start > 3 * 3600 else None)
        if epoch == 1 or epoch % 5 == 0 or trainer.stop or stop:
            snapshot = output / "recovery.zip"
            try:
                checkpoint, _ = torch_safe_load(trainer.last)
                assert checkpoint["epoch"] + 1 == epoch and checkpoint["optimizer"]["state"]
                assert checkpoint["scaler"] and checkpoint["train_args"]["split"] == "val"
                assert checkpoint["train_args"]["batch"] == 54
                with ZipFile(snapshot) as archive:
                    index = json.loads(archive.read("recovery.json"))
                    assert index["completed_epochs"] == epoch and archive.testzip() is None
                    for name, expected in index["files"].items():
                        with archive.open(name) as stream:
                            assert file_digest(stream, "sha256").hexdigest() == expected
                filename = f"controlled-epoch-{epoch:03d}-recovery.zip.bin"
                version_number, hashes = publish_private_version(HANDLE, {
                    filename: snapshot, "results.csv": path,
                    "training-progress.json": evidence / "training-progress.json",
                    "amp_setup.json": evidence / "amp_setup.json",
                }, f"YOLO11s controlled epoch {epoch} optimizer-bearing recovery")
                recovered = {"epoch": epoch, "version": version_number, "files": hashes}
                recovery.append(recovered)
                train.dump(evidence / "recovery-versions.json", recovery)
                emit("CONTROLLED_RECOVERY", recovered)
            except Exception as exc:
                raise SafeStop(f"Recovery export failed at epoch {epoch}: {type(exc).__name__}: {exc}") from None
        if stop:
            raise SafeStop(stop)

    train.save_recovery = save_and_monitor
    default_callbacks["on_train_start"].append(train_start)
    default_callbacks["on_train_epoch_start"].append(epoch_start)
    try:
        train.train(Namespace(dataset=DATA, config=config_path, model="yolo11s", pretrained=weights,
                              manifest_sha256=MANIFEST, resume_from=None, recovery_export_dir=None,
                              output=output, preflight=False))
    except SafeStop as exc:
        train.dump(evidence / "interruption.json", {"error": str(exc), "recovery": recovery})
        emit("CONTROLLED_SAFE_STOP", {"error": str(exc), "recovery": recovery[-1:]})
        return
    finally:
        train.save_recovery = original_recovery
        default_callbacks["on_train_start"].remove(train_start)
        default_callbacks["on_train_epoch_start"].remove(epoch_start)
    meta = json.loads((output / "experiment.json").read_bytes())
    assert meta["status"] == "completed" and meta["effective_batch"] == 54 and meta["effective_amp"]
    run = output / meta["run_directory"]
    for name, digest in meta["artifact_sha256"].items():
        assert sha256_file(run / name) == digest
    subprocess.run([sys.executable, str(TOOLS / "evaluate.py"), "--dataset", str(DATA), "--experiment", str(output),
                    "--output", str(val), "--split", "val", "--device", "0", "--batch", "4"], cwd=WORK, check=True)
    metrics = json.loads((val / "metrics.json").read_bytes())
    assert metrics["split"] == "val" and metrics["checkpoint_sha256"] == sha256_file(run / "weights/best.pt")
    assert "test" not in yaml.safe_load((val / "dataset.yaml").read_text())
    required = {"confusion_matrix.svg", "confusion_matrix_normalized.svg", "BoxPR_curve.svg", "BoxF1_curve.svg"}
    assert required <= {file.name for file in (val / "plots").iterdir()}
    summary = {
        "experiment": meta, "best": best, "best_epoch_row": progress[best["epoch"] - 1], "last_epoch_row": progress[-1],
        "validation": metrics, "held_out_evaluation": False, "amp_setup": warmup, "recovery": recovery,
        "successful_updates": sum(row["amp_steps"]["successful"] for row in progress),
        "skipped_updates": sum(row["amp_steps"]["skipped"] for row in progress),
        "checkpoint_bytes": (run / "weights/best.pt").stat().st_size,
    }
    train.dump(WORK / "controlled-summary.json", summary)
    emit("CONTROLLED_COMPLETE", {key: value for key, value in summary.items() if key not in ("recovery", "experiment")})


if __name__ == "__main__":
    main()
