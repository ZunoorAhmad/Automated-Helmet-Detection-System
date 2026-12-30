"""Run the frozen YOLO11n held-out evaluation once, with same-pass diagnostic capture."""

from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from json import dumps, loads
from math import isfinite
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from PIL import Image
import yaml

OWNER = "zunoorahmad19"
BASELINE_NOTEBOOK = "helmet-yolo11n-cloud-v2-baseline-20261221"
RUN = "yolo11n_cloud_v2_baseline_20261221_r01"
MANIFEST_SHA = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
BEST_SHA = "3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242"
ARCHIVE_SHA = "d4604d7ec24baea958b329358982ce55d443291e8e94f102af129c06ba162843"
SELECTION_SHA = "65caaad77ffd0e1b48a937711aa8f491fa24c589307cb96e6137c294d1ed4769"
GATE_SHA = "e7eb4a45bc840289c10d5d189fd71778ca250477c35f838656f9e7324164da5e"
FREEZE_SHA = "3949a9b14fc0774ed6e2067f0bed197af367f7d3b5371222fd1dc3a39877789c"
TOOL_HASHES = {
    "train.py": "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292",
    "evaluate.py": "6c4e2dc2bc4674ecf2bd3352128a6ef6f098db8d1d1a926a53b07254c1ce541d",
}
WHEEL_SHA = "ad49b91d0cc861a654556a3357ccf2ccbf108b1a49046f00ced7edc39065b6f2"
CLASSES = {0: "With Helmet", 1: "Without Helmet"}
COUNTS = {"train": 373, "val": 76, "test": 75}


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    with path.open("x", encoding="utf-8") as output:
        output.write(dumps(data, indent=2, allow_nan=False) + "\n")


def checksum(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def find_mount(base, filename, expected, required=()):
    matches = [p for p in base.rglob(filename) if all((p.parent / n).is_file() for n in required)
               and checksum(p) == expected]
    verify(len(matches) == 1, f"Expected a unique verified {filename} mount under {base}: {matches}")
    return matches[0]


def file_sets(dataset):
    rows = loads((dataset / "manifest.json").read_bytes())["samples"]
    test = {}
    counts = Counter()
    for row in rows:
        if row["split"] != "test":
            continue
        image = dataset / "images/test" / Path(row["source_image"]).name
        label = dataset / "labels/test" / Path(row["source_label"]).name
        verify(image.stem == label.stem and image.suffix.lower() == ".png" and label.suffix == ".txt",
               f"Invalid test image/label pair: {image.name}")
        verify(image.name not in test, f"Duplicate test image: {image.name}")
        with Image.open(image) as data:
            dims = data.size
        values = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        for box in values:
            verify(len(box) == 5 and box[0] in {"0", "1"}, f"Invalid label: {label.name}")
            x, y, w, h = map(float, box[1:])
            verify(all(isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0
                   and x - w / 2 >= -1e-6 and y - h / 2 >= -1e-6
                   and x + w / 2 <= 1 + 1e-6 and y + h / 2 <= 1 + 1e-6,
                   f"Invalid normalized box: {label.name}")
        class_counts = Counter(int(row[0]) for row in values)
        counts.update(class_counts)
        test[image.name] = {"image_sha256": row["image_sha256"], "label_sha256": row["label_sha256"],
                            "size": dims, "classes": class_counts}
    verify(len(test) == 75 and sum(counts.values()) == 137 and set(counts) == {0, 1},
           "Test image or object counts differ from the frozen protocol")
    return test, counts


def prepare_runtime(temp, policy):
    import torch

    verify(torch.cuda.is_available() and torch.cuda.get_device_name(0) == policy["gpu"]
           and torch.__version__ == policy["torch"] and torch.version.cuda == policy["cuda"],
           "Kaggle GPU or PyTorch/CUDA environment differs from the frozen validation runtime")
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != policy["ultralytics"]:
        wheel = temp / "ultralytics-8.4.250-py3-none-any.whl"
        urlretrieve("https://files.pythonhosted.org/packages/b0/06/5e1f3a4a72b9a8c2fc3f97dd6acd7f4b2ebf5e6eab09a499235c3d38628d/"
                    + wheel.name, wheel)
        verify(checksum(wheel) == WHEEL_SHA, "Ultralytics wheel checksum mismatch")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)], check=True)
    os.environ.update(YOLO_CONFIG_DIR=str(temp / "settings"), WANDB_MODE="disabled", MPLBACKEND="Agg")
    return torch


def run(temp, out, selection_path, gate_path, receipt_path):
    for path, expected in ((selection_path, SELECTION_SHA), (gate_path, GATE_SHA), (receipt_path, FREEZE_SHA)):
        verify(checksum(path) == expected, f"Frozen selection checksum mismatch: {path.name}")
    selected, gate, receipt = [loads(p.read_bytes()) for p in (selection_path, gate_path, receipt_path)]
    verify(selected["status"] == gate["status"] == "frozen" and selected["selection_split"] == "val"
           and selected["selected_architecture"] == gate["architecture"] == "yolo11n"
           and selected["checkpoint_sha256"] == gate["checkpoint_sha256"] == receipt["checkpoint_sha256"] == BEST_SHA
           and selected["dataset_manifest_sha256"] == gate["manifest_sha256"] == receipt["manifest_sha256"] == MANIFEST_SHA
           and selected["evaluator_selection_sha256"] == receipt["evaluator_selection_sha256"] == GATE_SHA
           and receipt["selection_sha256"] == SELECTION_SHA
           and not receipt["test_image_or_label_bytes_read_before_freeze"]
           and datetime.fromisoformat(selected["frozen_at_utc"]) <= datetime.fromisoformat(receipt["verified_at_utc"])
           < datetime.now(timezone.utc),
           "Invalid frozen selection evidence")
    policy = selected["evaluation_protocol"]
    verify((policy["image_size"], policy["device"], policy["batch"], policy["diagnostics_confidence"],
            policy["diagnostics_match_iou"], policy["test_images"], policy["test_objects"])
           == (640, "0", 4, 0.584, 0.5, 75, 137), "Unexpected evaluation protocol")
    torch = prepare_runtime(temp, policy)
    from ultralytics import YOLO, __version__, settings
    from ultralytics.models.yolo.detect import DetectionValidator

    verify(__version__ == policy["ultralytics"], "Ultralytics runtime differs from frozen validation")
    for key in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        if key in settings:
            settings[key] = False

    mounts = Path("/kaggle/input")
    dataset = find_mount(mounts / "datasets" / OWNER / "helmet-detection-cloud-v2", "manifest.json",
                         MANIFEST_SHA, ("dataset.yaml",)).parent
    tools = find_mount(mounts / "datasets" / OWNER / "helmet-cloud-tools-v2", "evaluate.py",
                       TOOL_HASHES["evaluate.py"], ("train.py", "config.yaml")).parent
    verify(all(checksum(tools / name) == digest for name, digest in TOOL_HASHES.items()),
           "Mounted cloud tools mismatch")
    sys.path.insert(0, str(tools))
    from evaluate import completed_checkpoint, metric_summary, selection_record
    from train import RUN_FILES, check_architecture, load_inputs

    verify(Path(sys.modules["evaluate"].__file__).resolve() == tools / "evaluate.py" and
           Path(sys.modules["train"].__file__).resolve() == tools / "train.py", "Unexpected cloud tools import")
    baseline_mount = mounts / "notebooks" / OWNER / BASELINE_NOTEBOOK
    export = find_mount(baseline_mount, f"{RUN}_export.zip", ARCHIVE_SHA)
    exp = temp / RUN
    metrics_file = temp / "validation-metrics.json"
    with ZipFile(export) as archive:
        verify(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate baseline archive entries")
        for name in (f"{RUN}/dataset_train.yaml", f"{RUN}_val/dataset.yaml"):
            paths = yaml.safe_load(archive.read(name))
            verify(set(paths) == {"names", "path", "train", "val"} and paths["names"] == CLASSES
                   and paths["train"] == "images/train" and paths["val"] == "images/val",
                   "Baseline archive exposes test in its train/validation configuration")
        for key in ("experiment.json", "cloud_config.yaml", "manifest.json",
                    *(f"training/{file}" for file in RUN_FILES)):
            target = exp / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(f"{RUN}/{key}"))
        metrics_file.write_bytes(archive.read(f"{RUN}_val/metrics.json"))
    verify(checksum(exp / "manifest.json") == MANIFEST_SHA, "Baseline manifest mismatch")
    metadata = loads((exp / "experiment.json").read_bytes())
    config = yaml.safe_load((exp / "cloud_config.yaml").read_bytes())
    checkpoint = completed_checkpoint(exp, metadata, config)
    verify(checksum(checkpoint) == BEST_SHA and checkpoint.relative_to(exp).as_posix() == gate["checkpoint"],
           "Unexpected archived best.pt")
    verify(gate == selection_record(exp, metadata, checkpoint, checkpoint, metrics_file),
           "Existing evaluator selection gate rejected the preserved record")

    verified_at = datetime.now(timezone.utc).isoformat()
    _, meta, splits = load_inputs(dataset, exp / "cloud_config.yaml", "yolo11n")
    verify(splits == COUNTS and meta["names"] == CLASSES, "Unexpected verified dataset counts or class mapping")
    test, objects = file_sets(dataset)
    expected_images = (dataset / "images/test").resolve()
    verify(expected_images.is_relative_to(dataset.resolve())
           and all((dataset / "images" / split).resolve() != expected_images for split in ("train", "val"))
           and not (dataset / "labels/test.cache").exists(),
           "Test isolation or label cache check failed")

    out.mkdir(exist_ok=False)
    data = out / "dataset.yaml"
    data.write_text(yaml.safe_dump({"path": str(dataset), "train": meta["train"], "val": meta["val"],
                                    "test": meta["test"], "names": CLASSES}), encoding="utf-8")
    save(out / "preflight.json", {
        "selection_sha256": SELECTION_SHA, "evaluator_selection_sha256": GATE_SHA,
        "selection_freeze_receipt_sha256": FREEZE_SHA,
        "selection_reverified_before_first_split_file_check_utc": verified_at,
        "verified_before_inference_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": BEST_SHA, "dataset_manifest_sha256": MANIFEST_SHA,
        "baseline_export_sha256": ARCHIVE_SHA, "experiment_sha256": gate["experiment_sha256"],
        "validation_metrics_sha256": gate["validation_metrics_sha256"],
        "tools_sha256": TOOL_HASHES, "dataset_mount": str(dataset), "tools_mount": str(tools),
        "baseline_export_mount": str(export), "verified_split_image_counts": splits,
        "known_duplicate_groups_cross_splits": False, "test_objects_by_class": dict(objects),
        "classes": CLASSES, "test_loader_expected_path": str(expected_images),
    })
    print("FINAL_TEST_PREFLIGHT_PASS", dumps({"images": len(test), "objects": objects}), flush=True)
    seen = {}
    options = {}

    class TestValidator(DetectionValidator):
        def get_dataloader(self, dataset_path, batch_size):
            verify(self.args.split == "test" and Path(dataset_path).resolve() == expected_images
                   and batch_size == policy["batch"], "The model loader requested an unexpected split or batch")
            loader = super().get_dataloader(dataset_path, batch_size)
            actual = {Path(p).resolve() for p in loader.dataset.im_files}
            verify(actual == {expected_images / name for name in test}
                   and len(loader.dataset.im_files) == len(test), "Test dataloader image set differs from the manifest")
            return loader

        def init_metrics(self, model):
            super().init_metrics(model)
            options.update({name: getattr(self.args, name) for name in
                            ("conf", "iou", "max_det", "rect", "imgsz", "batch", "workers", "quantize",
                             "augment", "split", "agnostic_nms", "nms")})
            verify(options["conf"] == 0.001 and options["iou"] == 0.7 and options["max_det"] == 300
                   and options["quantize"] is None and not options["augment"],
                   "Evaluator defaults differ from the frozen protocol")
            save(out / "run-start.json", {"test_inference_start_utc": datetime.now(timezone.utc).isoformat(),
                                          "effective_evaluator_options": options})

        def update_metrics(self, preds, batch):
            for pred, prepared in zip(preds, self._prepare_batch(batch)):
                image = Path(prepared["im_file"]).resolve()
                name = image.name
                verify(image == expected_images / name and name in test and name not in seen,
                       f"Unexpected test inference input: {image}")
                boxes = self.scale_preds(pred, prepared)
                width, height = reversed(prepared["ori_shape"])
                ids = prepared["cls"].int().tolist()
                verify([width, height] == list(test[name]["size"]) and Counter(ids) == test[name]["classes"],
                       f"Loaded labels or image size differ from the manifest: {name}")
                seen[name] = {"image": name, "size": [width, height], "image_sha256": test[name]["image_sha256"],
                              "label_sha256": test[name]["label_sha256"], "predictions": [
                    {"class": CLASSES[class_id], "confidence": confidence, "box": box}
                    for class_id, confidence, box in zip(boxes["cls"].int().tolist(), boxes["conf"].tolist(),
                                                         boxes["bboxes"].tolist())
                ]}
            super().update_metrics(preds, batch)

    model = YOLO(str(checkpoint))
    check_architecture(model, "yolo11n")
    verify(model.names == CLASSES, "Checkpoint class mapping mismatch")
    metrics = model.val(validator=TestValidator, data=str(data), split="test", imgsz=policy["image_size"],
                        device=policy["device"], batch=policy["batch"], workers=0, plots=True,
                        project=str(out), name="plots")
    verify(set(seen) == set(test) and metrics is not None, "Evaluation did not score every intended image")
    verify(checksum(checkpoint) == BEST_SHA and checksum(dataset / "manifest.json") == MANIFEST_SHA
           and checksum(selection_path) == SELECTION_SHA and checksum(gate_path) == GATE_SHA
           and checksum(receipt_path) == FREEZE_SHA, "Post-evaluation integrity check failed")
    matrix = metrics.confusion_matrix.matrix.astype(int)
    verify(matrix.shape == (3, 3) and matrix[:, :2].sum(axis=0).tolist() == [objects[0], objects[1]],
           "Confusion matrix totals differ from the test labels")
    save(out / "confusion_matrix.json", {
        "labels": [*CLASSES.values(), "Background"], "rows": "predicted", "columns": "true",
        "confidence": options["conf"], "match_iou": 0.50, "counts": matrix.tolist(),
        "column_normalized": (matrix / matrix.sum(axis=0).clip(min=1)).tolist(),
    })
    save(out / "test_predictions.json", {
        "split": "test", "checkpoint_sha256": BEST_SHA, "manifest_sha256": MANIFEST_SHA,
        "selection_sha256": SELECTION_SHA, "candidate_min_confidence": options["conf"],
        "nms_iou": options["iou"], "images": list(seen.values()),
    })
    result = {
        "split": "test", "architecture": "yolo11n", "checkpoint_sha256": BEST_SHA,
        "manifest_sha256": MANIFEST_SHA, "selection_sha256": SELECTION_SHA, "images": len(test),
        "objects": sum(objects.values()), "objects_by_class": {CLASSES[k]: v for k, v in sorted(objects.items())},
        "gpu": torch.cuda.get_device_name(0), "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": __version__,
        "platform": platform.platform(), "python": platform.python_version(), "device": policy["device"],
        "effective_evaluator_options": options, "completed_utc": datetime.now(timezone.utc).isoformat(),
        **metric_summary(metrics),
    }
    save(out / "metrics.json", result)
    print("FINAL_TEST_COMPLETE", dumps(result), flush=True)


def main():
    with TemporaryDirectory(prefix="helmet-final-test-") as temp:
        run(Path(temp), Path(sys.argv[1]), *(Path(arg) for arg in sys.argv[2:]))


if __name__ == "__main__":
    main()
