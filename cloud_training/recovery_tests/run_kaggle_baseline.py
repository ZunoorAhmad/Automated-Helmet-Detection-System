"""Orchestrate the authorized single Kaggle baseline with durable checkpoint exports."""

from argparse import Namespace
from csv import DictReader
import io
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


class RecoveryExportError(RuntimeError):
    """Stop after a checkpoint when its durable copy cannot be verified."""


def run_baseline(
    train, dataset, scripts, official_weights, work, run_name, manifest_sha,
    recovery_handle, storage_probe_hash, gpu_passed, probe_passed,
):
    import torch
    import ultralytics
    import yaml
    from ultralytics.nn.tasks import torch_safe_load

    if not gpu_passed or not probe_passed:
        raise RuntimeError("Kaggle GPU and recovery preflight must pass before training.")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("The authorized accelerator is Tesla T4 GPU 0.")
    if ultralytics.__version__ != "8.4.250":
        raise RuntimeError("The audited Ultralytics version is required.")
    storage_version = verify_with_retry(recovery_handle, {"storage-verified.bin": storage_probe_hash})
    print(f"Verified private recovery destination at version {storage_version}.", flush=True)

    config_path = scripts / "config.yaml"
    config, _, counts = train.load_inputs(dataset, config_path, "yolo11n")
    expected = {
        "imgsz": 640, "epochs": 100, "patience": 20, "batch": -1, "optimizer": "AdamW",
        "lr0": 0.001, "lrf": 0.01, "weight_decay": 0.0005, "seed": 42,
        "deterministic": True, "workers": 2, "amp": True, "val": True, "save": True, "plots": True,
    }
    if counts != {"train": 373, "val": 76, "test": 75} or any(
        config["train"][key] != value for key, value in expected.items()
    ):
        raise RuntimeError("Frozen counts or baseline settings differ from the audited values.")
    train.verify_pretrained(official_weights, "yolo11n")

    output = work / run_name
    evidence = work / (run_name + "_evidence")
    evidence.mkdir(exist_ok=False)
    versions = []
    metrics = []
    best = {}
    interrupted = False
    original_save_recovery = train.save_recovery
    args = Namespace(
        dataset=dataset, config=config_path, model="yolo11n", pretrained=official_weights,
        manifest_sha256=manifest_sha, resume_from=None, recovery_export_dir=None,
        output=output, preflight=False,
    )

    def save_and_publish(trainer, run_path, export_dir):
        original_save_recovery(trainer, run_path, export_dir)
        epoch = trainer.epoch + 1
        best_hash = sha256_file(trainer.best)
        if best.get("training_checkpoint_sha256") != best_hash:
            best_state, _ = torch_safe_load(trainer.best)
            best.update(epoch=best_state["epoch"] + 1, training_checkpoint_sha256=best_hash,
                        fitness=float(best_state["train_metrics"]["fitness"]))
        free, total = torch.cuda.mem_get_info(0)
        results_csv = trainer.save_dir / "results.csv"
        with results_csv.open(encoding="utf-8", newline="") as stream:
            row = list(DictReader(stream))[-1]
        if int(row["epoch"]) != epoch:
            raise RuntimeError("Checkpoint and results CSV disagree on the completed epoch.")
        observation = {
            **{key: float(value) for key, value in row.items()}, "epoch": epoch,
            "best_epoch": best["epoch"], "effective_batch": int(trainer.batch_size),
            "amp": bool(trainer.amp), "gpu_used_bytes": total - free,
            "gpu_total_bytes": total, "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        }
        metrics.append(observation)
        train.dump(evidence / "training-progress.json", metrics)
        print("BASELINE_EPOCH", json.dumps(observation), flush=True)
        if epoch == 1 or epoch % 5 == 0 or trainer.stop:
            try:
                checkpoint, _ = torch_safe_load(trainer.last)
                if checkpoint["epoch"] + 1 != epoch or not checkpoint["optimizer"]["state"]:
                    raise ValueError("last.pt has no usable training optimizer state.")
                snapshot = output / "recovery.zip"
                with ZipFile(snapshot) as archive:
                    archived = json.loads(archive.read("recovery.json"))
                    if archived["completed_epochs"] != epoch or archive.testzip() is not None:
                        raise ValueError("The snapshot is incomplete or has the wrong epoch.")
                    for name, checksum in archived["files"].items():
                        with archive.open(name) as stream:
                            if file_digest(stream, "sha256").hexdigest() != checksum:
                                raise ValueError(f"Invalid archived checksum for {name}.")
                note = f"YOLO11n baseline epoch {epoch}: optimizer-bearing recovery snapshot"
                files = {
                    f"baseline-epoch-{epoch:03d}-recovery.zip.bin": snapshot,
                    "results.csv": results_csv,
                    "training-progress.json": evidence / "training-progress.json",
                }
                version, hashes = publish_private_version(recovery_handle, files, note)
                durable = {"epoch": epoch, "version": version, "files": hashes}
                versions.append(durable)
                train.dump(evidence / "recovery-versions.json", versions)
                print("BASELINE_RECOVERY", json.dumps(durable), flush=True)
            except Exception as exc:
                raise RecoveryExportError(
                    f"Stopped after epoch {epoch} because its recovery export failed ({type(exc).__name__})."
                ) from None

    train.save_recovery = save_and_publish
    try:
        train.train(args)
    except RecoveryExportError as exc:
        interrupted = True
        train.dump(evidence / "interruption.json", {"message": str(exc), "versions": versions})
        print("BASELINE_CHECKPOINT_STOP", str(exc), flush=True)
    finally:
        train.save_recovery = original_save_recovery
    return output, evidence, metrics, best, versions, interrupted


def export_baseline(work, run_name, output, evidence, validate_dir, best, versions):
    import yaml

    metadata = json.loads((output / "experiment.json").read_bytes())
    if metadata["status"] != "completed" or not versions:
        raise RuntimeError("Final export requires completed training and verified recovery.")
    run = output / metadata["run_directory"]
    with (run / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(DictReader(stream))
    if [int(row["epoch"]) for row in rows] != list(range(1, metadata["epochs_completed"] + 1)):
        raise ValueError("Incomplete epoch history.")
    for name, expected in metadata["artifact_sha256"].items():
        if sha256_file(run / name) != expected:
            raise ValueError(f"Final artifact checksum mismatch: {name}.")
    train_yaml = yaml.safe_load((output / "dataset_train.yaml").read_text())
    val_yaml = yaml.safe_load((validate_dir / "dataset.yaml").read_text())
    metrics = json.loads((validate_dir / "metrics.json").read_bytes())
    if "test" in train_yaml or "test" in val_yaml or metrics["split"] != "val":
        raise ValueError("Both exported configs must exclude the held-out split.")
    if metrics["checkpoint_sha256"] != metadata["artifact_sha256"]["weights/best.pt"]:
        raise ValueError("Validation metrics are not for the final best.pt.")
    train_plots = sorted(p.name for p in run.iterdir() if p.suffix in {".png", ".jpg", ".svg"})
    val_plots = sorted(p.name for p in (validate_dir / "plots").iterdir() if p.suffix in {".png", ".jpg", ".svg"})
    if not train_plots or not val_plots:
        raise ValueError("Training or validation plots are missing.")
    archive = work / (run_name + "_export.zip")
    proof = {
        "run_name": run_name, "experiment": metadata, "best_checkpoint": best,
        "best_epoch_row": rows[best["epoch"] - 1], "last_epoch_row": rows[-1],
        "validation": metrics, "training_plots": train_plots, "validation_plots": val_plots,
        "recovery_versions": versions, "held_out_evaluation": False, "model_selection_frozen": False,
    }
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as package:
        for folder in (output, evidence, validate_dir):
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    package.write(file, file.relative_to(work))
        package.writestr("baseline-summary.json", json.dumps(proof, indent=2))
    with ZipFile(archive) as package:
        if package.testzip() is not None:
            raise ValueError("The final export ZIP failed its integrity check.")
    proof["export_zip"] = {"filename": archive.name, "sha256": sha256_file(archive)}
    (work / "baseline-summary.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print("BASELINE_COMPLETE", json.dumps(proof), flush=True)
