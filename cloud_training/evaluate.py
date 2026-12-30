"""Evaluate one frozen experiment checkpoint on validation or the held-out test split."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import platform

import yaml

# The scripts run directly in Kaggle and as modules from the repository root.
if __package__:
    from .train import CLASSES, PRETRAINED_SHA256, RUN_DIRECTORIES, RUN_FILES, check_architecture, dump, file_sha256, load_inputs
else:
    from train import CLASSES, PRETRAINED_SHA256, RUN_DIRECTORIES, RUN_FILES, check_architecture, dump, file_sha256, load_inputs


def completed_checkpoint(experiment, description, config):
    run = description.get("run_directory")
    epochs = description.get("epochs_completed")
    if (description.get("status") != "completed" or run not in RUN_DIRECTORIES
            or type(epochs) is not int or not 0 < epochs <= config["train"]["epochs"]
            or type(description.get("early_stopped")) is not bool
            or description["early_stopped"] != (epochs < config["train"]["epochs"])
            or description.get("requested_training") != config["train"]
            or description.get("pretrained_sha256") != PRETRAINED_SHA256[description["architecture"]]):
        raise ValueError("A completed experiment with matching training provenance is required")
    artifacts = description.get("artifact_sha256", {})
    run_dir = experiment / run
    if not isinstance(artifacts, dict) or set(artifacts) != set(RUN_FILES) or any(
        not (run_dir / name).is_file() or file_sha256(run_dir / name) != artifacts[name] for name in RUN_FILES
    ):
        raise ValueError("Completed experiment artifact checksum mismatch")
    return run_dir / "weights/best.pt"


def selection_record(experiment, description, checkpoint, selected, validation_metrics):
    if selected is None or selected.resolve() != checkpoint.resolve():
        raise ValueError("Explicitly select this completed experiment's recorded best.pt")
    if validation_metrics is None:
        raise ValueError("Validation metrics are required to freeze model selection")
    metrics = json.loads(validation_metrics.read_bytes())
    identity = {
        "architecture": description["architecture"],
        "manifest_sha256": description["split_manifest_sha256"],
        "checkpoint_sha256": file_sha256(checkpoint),
    }
    scores = metrics.get("overall")
    evaluation_keys = ("image_size", "device", "batch", "ultralytics", "torch")
    if (metrics.get("split") != "val" or any(metrics.get(k) != v for k, v in identity.items())
            or metrics.get("image_size") != description["requested_training"]["imgsz"]
            or not isinstance(scores, dict)
            or any(type(scores.get(key)) not in (int, float) or not math.isfinite(scores[key]) or not 0 <= scores[key] <= 1
                   for key in ("precision", "recall", "mAP50", "mAP50-95"))
            or not all(key in metrics for key in evaluation_keys)
            or type(metrics["batch"]) is not int or metrics["batch"] < 1
            or not all(isinstance(metrics[key], str) and metrics[key] for key in ("device", "ultralytics", "torch"))):
        raise ValueError("Validation metrics must belong to the selected checkpoint and frozen dataset")
    return {
        **identity,
        "status": "frozen",
        "checkpoint": checkpoint.relative_to(experiment).as_posix(),
        "experiment_sha256": file_sha256(experiment / "experiment.json"),
        "validation_metrics_sha256": file_sha256(validation_metrics),
        "evaluation": {key: metrics[key] for key in evaluation_keys},
    }


def metric_summary(metrics):
    box = metrics.box
    classes = {
        CLASSES[int(class_id)]: {
            "precision": float(precision), "recall": float(recall),
            "mAP50": float(ap50), "mAP50-95": float(ap),
        }
        for class_id, precision, recall, ap50, ap in zip(box.ap_class_index, box.p, box.r, box.ap50, box.ap)
    }
    return {
        "overall": {"precision": float(box.mp), "recall": float(box.mr),
                    "mAP50": float(box.map50), "mAP50-95": float(box.map)},
        "per_class": {name: classes.get(name) for name in CLASSES.values()},
        "speed_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
    }


def evaluate(args):
    experiment = args.experiment.resolve()
    description = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    dataset = args.dataset.resolve()
    config, meta, _ = load_inputs(dataset, experiment / "cloud_config.yaml", description["architecture"])
    manifest_hash = sha256((dataset / "manifest.json").read_bytes()).hexdigest()
    if description["split_manifest_sha256"] != manifest_hash:
        raise ValueError("This dataset manifest differs from the one used for training")
    freeze_selection = getattr(args, "freeze_selection", False)
    if args.split == "test" and (not args.final_test or freeze_selection):
        raise ValueError("Freeze and select the model using validation before running --split test --final-test")
    checkpoint = completed_checkpoint(experiment, description, config)
    if args.split == "test" or freeze_selection:
        record_path = getattr(args, "selection", None)
        if record_path is None:
            raise ValueError("An explicit model-selection record path is required")
        record = selection_record(experiment, description, checkpoint, getattr(args, "selected_checkpoint", None),
                                  getattr(args, "validation_metrics", None))
        if freeze_selection:
            if not args.preflight:
                with record_path.open("x", encoding="utf-8") as stream:
                    json.dump(record, stream, indent=2)
                    stream.write("\n")
            print(f"Model selection verified: {record_path}")
            return
        if json.loads(record_path.read_bytes()) != record:
            raise ValueError("Frozen model-selection record differs from checkpoint, experiment, or validation evidence")
        if args.device != record["evaluation"]["device"] or args.batch != record["evaluation"]["batch"]:
            raise ValueError("Use the same evaluation device and batch as the frozen validation run")
    if args.batch < 1:
        raise ValueError("Evaluation batch must be positive")
    print(f"{args.split} evaluation input validated: {checkpoint}")
    if args.preflight:
        return

    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use Kaggle GPU or explicitly request --device cpu")
    if args.split == "test" and (ultralytics.__version__ != record["evaluation"]["ultralytics"]
                                or torch.__version__ != record["evaluation"]["torch"]):
        raise ValueError("Use the same Ultralytics and PyTorch versions as the frozen validation run")
    model = YOLO(str(checkpoint))
    check_architecture(model, description["architecture"])
    if model.names != CLASSES:
        raise ValueError("Incompatible checkpoint classes or task")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Keep the held-out images out of the evaluation config unless explicitly requested.
    data_file = output / "dataset.yaml"
    data_file.write_text(yaml.safe_dump({
        "path": str(dataset), "train": meta["train"], "val": meta["val"], "names": CLASSES,
        **({"test": meta["test"]} if args.split == "test" else {}),
    }), encoding="utf-8")
    size = description["requested_training"]["imgsz"]
    metrics = model.val(
        data=str(data_file), split=args.split, imgsz=size, device=args.device, batch=args.batch,
        workers=0, plots=True, project=str(output), name="plots",
    )
    result = {
        "split": args.split, "architecture": description["architecture"], "image_size": size,
        "manifest_sha256": manifest_hash, "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "device": args.device, "batch": args.batch, "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "platform": platform.platform(),
        "gpu": None if args.device == "cpu" else torch.cuda.get_device_name(int(args.device)),
        **metric_summary(metrics),
    }
    dump(output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--freeze-selection", action="store_true", help="Record a model choice after comparing validation results")
    parser.add_argument("--selection", type=Path, help="Frozen model-selection JSON")
    parser.add_argument("--selected-checkpoint", type=Path, help="Explicit selected best.pt path")
    parser.add_argument("--validation-metrics", type=Path, help="Validation metrics.json for the selected checkpoint")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.freeze_selection and not args.output:
        parser.error("--output is required for evaluation")
    evaluate(args)
