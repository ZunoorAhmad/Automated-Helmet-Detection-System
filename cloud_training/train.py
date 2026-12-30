"""Train a YOLO11 experiment on CUDA, or check its inputs without training."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
from urllib.request import urlretrieve
from zipfile import ZipFile

import yaml

CLASSES = {0: "With Helmet", 1: "Without Helmet"}
SPLITS = ("train", "val", "test")
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
PRETRAINED_SHA256 = {
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11s": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
}
RUN_DIRECTORIES = ("training", "training_fallback")
RUN_FILES = ("weights/best.pt", "weights/last.pt", "args.yaml", "results.csv")


def file_sha256(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pretrained(path, architecture):
    if file_sha256(path) != PRETRAINED_SHA256[architecture]:
        raise ValueError(f"Checkpoint bytes differ from the official {architecture} release: {path}")


def find_mount(root, files, explicit=None):
    candidates = [explicit] if explicit else sorted({p.parent for p in root.rglob(files[0])})
    matches = [p for p in candidates if all((p / name).is_file() for name in files)]
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted directory containing {files}, found {matches}. Set the path explicitly.")
    return matches[0].resolve()


def save_recovery(trainer, output, export_dir=None):
    # Publish a completed snapshot atomically, keeping the previous ZIP if this write is interrupted.
    files = [trainer.save_dir / name for name in RUN_FILES]
    files += [output / name for name in ("experiment.json", "manifest.json", "cloud_config.yaml")]
    record = {
        "completed_epochs": trainer.epoch + 1,
        "files": {path.relative_to(output).as_posix(): file_sha256(path) for path in files},
    }
    temp = output / "recovery.zip.tmp"
    with ZipFile(temp, "w") as archive:
        for path in files:
            archive.write(path, path.relative_to(output).as_posix())
        archive.writestr("recovery.json", json.dumps(record, indent=2))
    snapshot = temp.replace(output / "recovery.zip")
    if export_dir is not None:
        exported = export_dir / f"{output.name}-recovery.zip"
        pending = exported.with_suffix(".zip.tmp")
        shutil.copyfile(snapshot, pending)
        pending.replace(exported)


def check_architecture(model, architecture):
    name = Path(str(model.model.yaml.get("yaml_file", ""))).stem
    if model.task != "detect" or name not in ("yolo11", architecture) or model.model.yaml.get("scale") != architecture[-1]:
        raise ValueError(f"Expected a {architecture} detection checkpoint")


def validate_recovery(root, architecture, manifest_sha, config_path, config):
    """Check an extracted, trusted snapshot before deserializing its checkpoint."""
    from csv import DictReader

    try:
        metadata = json.loads((root / "experiment.json").read_bytes())
        record = json.loads((root / "recovery.json").read_bytes())
        run = metadata["run_directory"]
        if run not in RUN_DIRECTORIES:
            raise ValueError("Unexpected recovery run directory")
        required = {"experiment.json", "manifest.json", "cloud_config.yaml", *(f"{run}/{name}" for name in RUN_FILES)}
        if set(record["files"]) != required or any(file_sha256(root / name) != record["files"][name] for name in required):
            raise ValueError("Recovery snapshot file list or checksum mismatch")
        if (
            metadata["status"] != "running"
            or metadata["architecture"] != architecture
            or metadata["split_manifest_sha256"] != manifest_sha
            or file_sha256(root / "manifest.json") != manifest_sha
            or metadata["pretrained"] != config["models"][architecture]
            or metadata["pretrained_sha256"] != PRETRAINED_SHA256[architecture]
            or metadata["requested_training"] != config["train"]
            or metadata["device_used"] != 0
            or (root / "cloud_config.yaml").read_bytes() != config_path.read_bytes()
        ):
            raise ValueError("Recovery snapshot does not match the run provenance, frozen split, or config")
        epoch = record["completed_epochs"]
        with (root / run / "results.csv").open(encoding="utf-8", newline="") as stream:
            epochs = [int(row["epoch"]) for row in DictReader(stream)]
        if type(epoch) is not int or not 0 < epoch < config["train"]["epochs"] or epochs != list(range(1, epoch + 1)):
            raise ValueError("Recovery epoch does not match the completed training history")
    except (KeyError, OSError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid recovery snapshot: {exc}") from exc

    import ultralytics
    from ultralytics import YOLO

    if metadata.get("ultralytics") != ultralytics.__version__:
        raise ValueError("Recovery requires the same Ultralytics version as the saved run")
    checkpoint = root / run / "weights/last.pt"
    try:
        model = YOLO(str(checkpoint))
    except Exception as exc:
        raise ValueError("Recovery last.pt could not be loaded") from exc
    check_architecture(model, architecture)
    state = model.ckpt or {}
    optimizer = state.get("optimizer")
    args = state.get("train_args", {})
    if (
        model.names != CLASSES or state.get("epoch") != epoch - 1
        or not isinstance(optimizer, dict) or not optimizer.get("param_groups")
        or not optimizer.get("state") or not isinstance(state.get("scaler"), dict)
        or state.get("ema") is None or not isinstance(state.get("stopper"), dict)
        or not {"best_fitness", "best_epoch"} <= state["stopper"].keys()
        or state.get("version") != metadata["ultralytics"]
        or any(args.get(key) != value for key, value in config["train"].items() if key != "batch")
        or not isinstance(args.get("batch"), int) or args["batch"] < 1
        or args.get("split") != "val" or str(args.get("device")) != "0"
    ):
        raise ValueError("Recovery last.pt is missing matching epoch, model, optimizer, or training state")
    return metadata, epoch


def recovery_train_args(output, attempt, train_yaml):
    return {"data": str(train_yaml), "device": 0, "save_dir": str(output / attempt), "resume": True}


def load_inputs(dataset, config_path, architecture):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    weights = config["models"][architecture]
    if weights != f"{architecture}.pt":
        raise ValueError("Expected the matching official YOLO11 pretrained checkpoint")
    options = config["train"]
    if options["imgsz"] <= 0 or options["imgsz"] % 32 or options["epochs"] < 1 or options["patience"] < 1:
        raise ValueError("Expected positive epochs/patience and an image size divisible by 32")
    batch = options["batch"]
    if not (batch == -1 or (isinstance(batch, int) and batch > 0) or 0 < batch < 1):
        raise ValueError("Batch must be -1, a GPU memory fraction, or a positive integer")
    if not isinstance(config["fallback_batch"], int) or config["fallback_batch"] < 1:
        raise ValueError("Fallback batch must be a positive integer")
    if not all(options[key] is True for key in ("val", "plots", "save")):
        raise ValueError("Validation, plots, and checkpoint saving must remain enabled")
    if {"data", "device", "project", "name", "resume", "split", "model", "exist_ok", "pretrained", "save_dir"} & options.keys():
        raise ValueError("Dataset, split, model and output paths are controlled by the launcher")
    meta = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    if meta["names"] != CLASSES or any(meta.get(split) != f"images/{split}" for split in SPLITS):
        raise ValueError("Unexpected dataset layout or class mapping")
    manifest_file = dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    groups, pixels = {}, set()
    expected = {split: [set(), set()] for split in SPLITS}
    for row in manifest["samples"]:
        split = row["split"]
        if split is None:
            continue
        group = row["group"]
        if not group or groups.setdefault(group, split) != split or row["pixel_sha256"] in pixels:
            raise ValueError("Manifest contains cross-split groups or exact duplicates")
        pixels.add(row["pixel_sha256"])
        for index, kind in enumerate(("image", "label")):
            name = Path(row[f"source_{kind}"]).name
            directory = dataset / (kind + "s") / split
            if name in expected[split][index]:
                raise ValueError(f"Repeated dataset filename: {name}")
            expected[split][index].add(name)
            if sha256((directory / name).read_bytes()).hexdigest() != row[f"{kind}_sha256"]:
                raise ValueError(f"Dataset file does not match manifest: {directory / name}")
    for split, directories in expected.items():
        for kind, filenames in zip(("images", "labels"), directories):
            actual = {p.name for p in (dataset / kind / split).iterdir() if p.is_file()}
            if not filenames or actual != filenames:
                raise ValueError(f"Unexpected files in {kind}/{split}")
    return config, meta, {key: len(value[0]) for key, value in expected.items()}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def train(args):
    dataset = args.dataset.resolve()
    config, dataset_yaml, counts = load_inputs(dataset, args.config, args.model)
    manifest_sha = file_sha256(dataset / "manifest.json")
    expected_manifest = getattr(args, "manifest_sha256", None)
    if expected_manifest and manifest_sha != expected_manifest.lower():
        raise ValueError("Dataset does not match the approved manifest checksum")
    resume = getattr(args, "resume_from", None)
    pretrained = getattr(args, "pretrained", None)
    if pretrained and resume:
        raise ValueError("Choose either official initialization or a recovery snapshot")
    if pretrained:
        verify_pretrained(pretrained, args.model)
    if resume:
        previous, completed_epochs = validate_recovery(resume, args.model, manifest_sha, args.config, config)
        print(f"Verified recovery checkpoint. Next epoch: {completed_epochs + 1}")
    print(f"Verified dataset: {counts}")
    print(f"Experiment: {args.model}, {config['train']}")
    if args.preflight:
        return

    import torch
    import ultralytics
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Enable an NVIDIA GPU in Kaggle before training.")
    if args.output.name in ("models", "helmet_demo.pt"):
        raise ValueError("Choose a new experiment output directory")
    output = args.output.resolve()
    export_dir = getattr(args, "recovery_export_dir", None)
    if export_dir is not None:
        export_dir = export_dir.resolve()
        if (not export_dir.is_dir() or export_dir.is_relative_to(output) or export_dir.is_relative_to(dataset)
                or export_dir.is_relative_to(Path("/kaggle/working").resolve())):
            raise ValueError("Recovery export needs an existing writable destination outside the run, dataset, and Kaggle working directory")
    if output == dataset or dataset in output.parents:
        raise ValueError("Choose an output directory outside the frozen dataset")
    output.mkdir(parents=True, exist_ok=False)
    requested_weights = config["models"][args.model]
    if resume:
        attempt = previous["run_directory"]
        old_run = resume / attempt
        shutil.copytree(old_run, output / attempt)
        checkpoint = output / attempt / "weights/last.pt"
    else:
        checkpoint = pretrained.resolve() if pretrained else output / requested_weights
        if not pretrained:
            urlretrieve(f"{RELEASE}/{requested_weights}", checkpoint)
        verify_pretrained(checkpoint, args.model)
        attempt = "training"
    model = YOLO(str(checkpoint))
    check_architecture(model, args.model)

    train_yaml = output / "dataset_train.yaml"
    # Only train and validation are registered with the training job.
    train_yaml.write_text(yaml.safe_dump({
        "path": str(dataset), "train": dataset_yaml["train"], "val": dataset_yaml["val"], "names": CLASSES,
    }), encoding="utf-8")
    options = dict(config["train"])
    provenance = {
        "status": "running",
        "architecture": args.model, "pretrained": requested_weights, "pretrained_path": str(checkpoint.resolve()),
        "pretrained_sha256": PRETRAINED_SHA256[args.model], "requested_training": dict(options),
        "split_manifest_sha256": manifest_sha,
        "dataset_yaml": str(train_yaml), "split_counts": counts,
        "gpu": [{"name": p.name, "memory_bytes": p.total_memory, "capability": [p.major, p.minor]}
                for p in (torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count()))],
        "device_used": 0, "cuda": torch.version.cuda, "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "python": platform.python_version(),
    }
    shutil.copyfile(dataset / "manifest.json", output / "manifest.json")
    shutil.copyfile(args.config, output / "cloud_config.yaml")
    provenance["run_directory"] = attempt
    if resume:
        provenance["pretrained_path"] = previous["pretrained_path"]
        provenance["resumed_from_epoch"] = completed_epochs
        provenance["next_epoch_at_resume"] = completed_epochs + 1
    dump(output / "experiment.json", provenance)
    model.add_callback("on_model_save", lambda trainer: save_recovery(trainer, output, export_dir))
    try:
        if resume:
            model.train(**recovery_train_args(output, attempt, train_yaml))
        else:
            model.train(data=str(train_yaml), device=0, project=str(output), name=attempt, **options)
    except RuntimeError as exc:
        message = str(exc).lower()
        if not resume and (options["batch"] == -1 or 0 < options["batch"] < 1):
            if (isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in message
                    or "no usable batch size found while profiling" in message):
                provenance["batch_fallback"] = config["fallback_batch"]
            else:
                raise
        else:
            raise
    if "batch_fallback" in provenance:
        del model
        torch.cuda.empty_cache()
        model = YOLO(str(checkpoint.resolve()))
        model.add_callback("on_model_save", lambda trainer: save_recovery(trainer, output, export_dir))
        options["batch"] = config["fallback_batch"]
        attempt = "training_fallback"
        provenance["run_directory"] = attempt
        dump(output / "experiment.json", provenance)
        model.train(data=str(train_yaml), device=0, project=str(output), name=attempt, **options)
    trainer = model.trainer
    resolved = Path(trainer.save_dir)
    for required in RUN_FILES:
        if not (resolved / required).is_file():
            raise RuntimeError(f"Missing expected run artifact: {resolved / required}")
    provenance["run_directory"] = resolved.name
    provenance["effective_batch"] = trainer.batch_size
    provenance["effective_amp"] = bool(trainer.amp)
    provenance["deterministic"] = bool(trainer.args.deterministic)
    provenance["epochs_completed"] = trainer.epoch + 1
    provenance["early_stopped"] = (
        provenance["epochs_completed"] < trainer.epochs
        and trainer.epoch + 1 - trainer.stopper.best_epoch >= trainer.stopper.patience
    )
    if provenance["epochs_completed"] < trainer.epochs and not provenance["early_stopped"]:
        raise RuntimeError("Run stopped before reaching the epoch limit or early-stopping criterion")
    provenance["status"] = "completed"
    provenance["artifact_sha256"] = {name: file_sha256(resolved / name) for name in RUN_FILES}
    dump(output / "experiment.json", provenance)
    print(f"Best weights: {resolved / 'weights/best.pt'}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--model", choices=("yolo11n", "yolo11s"), default="yolo11n")
    parser.add_argument("--pretrained", type=Path, help="Local copy of the official pretrained checkpoint")
    parser.add_argument("--manifest-sha256", help="Require an approved manifest SHA-256")
    parser.add_argument("--resume-from", type=Path, help="Extracted trusted recovery.zip directory")
    parser.add_argument("--recovery-export-dir", type=Path, help="Optional separately verified writable persistent directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    train(parser.parse_args())
