"""Freeze final model choice using only preserved validation evidence."""

from datetime import datetime, timezone
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from cloud_training.evaluate import completed_checkpoint, selection_record
from cloud_training.train import CLASSES, RUN_FILES, file_sha256

N = ROOT / "models/experiments/yolo11n_cloud_v2_baseline_20261221_r01"
S = ROOT / "models/experiments/yolo11s_cloud_v2_controlled_20261227_r01"
DATA = ROOT / "data/processed/helmet_detection_cloud_v2"
MANIFEST_SHA = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
BEST_SHA = "3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242"
BASELINE_EXPORT_SHA = "d4604d7ec24baea958b329358982ce55d443291e8e94f102af129c06ba162843"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def save_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(dumps(data, indent=2) + "\n")


def check_trainval_yaml(data):
    config = yaml.safe_load(data)
    verify(set(config) == {"path", "train", "val", "names"} and
           config["train"] == "images/train" and config["val"] == "images/val" and
           config["names"] == CLASSES, "Train/validation configuration isolation failed")


def main():
    paths = [HERE / name for name in ("model_selection.json", "evaluator_selection.json", "selection_freeze.json")]
    verify(not any(p.exists() for p in paths), "Selection evidence already exists")
    verify(file_sha256(DATA / "manifest.json") == MANIFEST_SHA, "Frozen manifest checksum mismatch")
    verify(file_sha256(N / "best.pt") == BEST_SHA, "Baseline best.pt checksum mismatch")
    archive_path = N / f"{N.name}_export.zip"
    verify(file_sha256(archive_path) == BASELINE_EXPORT_SHA, "Baseline export checksum mismatch")
    relative = lambda p: p.relative_to(ROOT).as_posix()
    split_checks = []
    with TemporaryDirectory(prefix="helmet-selection-") as tmp, ZipFile(archive_path) as archive:
        verify(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP entries")
        for key in (f"{N.name}/dataset_train.yaml", f"{N.name}_val/dataset.yaml"):
            check_trainval_yaml(archive.read(key))
            split_checks.append({"artifact": f"{relative(archive_path)}!{key}", "allowed_splits": ["train", "val"]})
        config_s = S / "validation-dataset.yaml"
        check_trainval_yaml(config_s.read_bytes())
        split_checks.append({"artifact": relative(config_s), "allowed_splits": ["train", "val"]})
        for script, expected in (
            ("cloud_training/train.py", "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292"),
            ("cloud_training/evaluate.py", "6c4e2dc2bc4674ecf2bd3352128a6ef6f098db8d1d1a926a53b07254c1ce541d"),
        ):
            verify(file_sha256(ROOT / script) == expected, f"Reviewed tool checksum mismatch: {script}")
        exp = Path(tmp) / N.name
        for key in ("experiment.json", "cloud_config.yaml", "manifest.json",
                    *(f"training/{file}" for file in RUN_FILES)):
            target = exp / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(f"{N.name}/{key}"))
        verify(file_sha256(exp / "manifest.json") == MANIFEST_SHA, "Baseline archived manifest mismatch")
        verify((exp / "experiment.json").read_bytes() == (N / "experiment.json").read_bytes(),
               "Local baseline metadata differs from preserved export")
        metrics_n = N / "validation-metrics.json"
        verify(archive.read(f"{N.name}_val/metrics.json") == metrics_n.read_bytes(),
               "Baseline validation metrics differ from preserved export")
        meta_n = loads((exp / "experiment.json").read_bytes())
        config = yaml.safe_load((exp / "cloud_config.yaml").read_bytes())
        best = completed_checkpoint(exp, meta_n, config)
        verify(file_sha256(best) == BEST_SHA, "Baseline archived checkpoint mismatch")
        gate = selection_record(exp, meta_n, best, best, metrics_n)

    comparison = {}
    for experiment, folder, arch, epoch in (
        (N, "yolo11n_cloud_v2_baseline", "yolo11n", 67),
        (S, "yolo11s_cloud_v2_controlled", "yolo11s", 39),
    ):
        metrics_path = experiment / "validation-metrics.json"
        report_path = HERE.parent / folder / "VALIDATION_ANALYSIS.md"
        audit_path = report_path.with_name("validation_prediction_audit.json")
        description = loads((experiment / "experiment.json").read_bytes())
        metrics = loads(metrics_path.read_bytes())
        audit = loads(audit_path.read_bytes())
        original_path = experiment / "original-completion-summary.json"
        original = loads(original_path.read_bytes())["validation"] if arch == "yolo11s" else metrics
        actual_hash = file_sha256(experiment / "best.pt")
        verify(
            metrics["split"] == audit["split"] == "val"
            and metrics["architecture"] == description["architecture"] == arch
            and metrics["checkpoint_sha256"] == description["artifact_sha256"]["weights/best.pt"]
            == audit["checkpoint_sha256"] == actual_hash
            and metrics["manifest_sha256"] == description["split_manifest_sha256"]
            == audit["manifest_sha256"] == MANIFEST_SHA
            and metrics["overall"] == original["overall"] and metrics["per_class"] == original["per_class"]
            and audit["confidence"] == 0.584 and audit["match_iou"] == 0.5
            and all(metrics[k] == v for k, v in gate["evaluation"].items())
            and metrics["gpu"] == original["gpu"] == "Tesla T4"
            and description["split_counts"] == {"train": 373, "val": 76, "test": 75}
            and len(audit["images"]) == 76,
            f"Validation evidence mismatch: {arch}",
        )
        comparison[arch] = {
            "experiment": relative(experiment),
            "best_epoch": epoch,
            "checkpoint_sha256": actual_hash,
            "report": relative(report_path),
            "report_sha256": file_sha256(report_path),
            "metrics": relative(metrics_path),
            "metrics_sha256": file_sha256(metrics_path),
            "overall": metrics["overall"],
            "per_class": metrics["per_class"],
            "inference_ms_per_image_t4_batch_4": original["speed_ms_per_image"]["inference"],
            "latency_source": relative(original_path if arch == "yolo11s" else metrics_path),
            "prediction_audit": relative(audit_path),
            "prediction_audit_sha256": file_sha256(audit_path),
            "crowded_scene_audit": audit["summary"]["strata"]["crowded"],
            "small_object_audit": audit["summary"]["strata"]["small"],
        }
    rationale = [
        "YOLO11n had higher overall validation mAP50 and mAP50-95 and higher Without Helmet recall and AP50-95.",
        "YOLO11n had lower measured Tesla T4 latency at the same resolution and batch.",
        "YOLO11s had higher overall precision and matched more objects in crowded images and in the small-object subset at confidence 0.584. The crowded finding covers six validation images.",
        "The separate Kaggle sessions and different early AMP update histories limit attribution to architecture alone.",
    ]
    n, s = comparison.values()
    verify(all(n["overall"][key] > s["overall"][key] for key in ("mAP50", "mAP50-95")) and
           n["per_class"]["Without Helmet"]["recall"] > s["per_class"]["Without Helmet"]["recall"] and
           n["inference_ms_per_image_t4_batch_4"] < s["inference_ms_per_image_t4_batch_4"],
           "Selection rationale does not match validation evidence")
    save_new(paths[1], gate)
    selected = {
        "schema_version": 1,
        "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_split": "val",
        "selected_architecture": "yolo11n",
        "selected_checkpoint": relative(N / "best.pt"),
        "checkpoint_sha256": BEST_SHA,
        "dataset_manifest": relative(DATA / "manifest.json"),
        "dataset_manifest_sha256": MANIFEST_SHA,
        "baseline_export_sha256": BASELINE_EXPORT_SHA,
        "validation_images": 76,
        "validation_comparison": comparison,
        "selection_rationale": rationale,
        "evaluator_selection": paths[1].name,
        "evaluator_selection_sha256": file_sha256(paths[1]),
        "evaluation_protocol": {
            **gate["evaluation"],
            "gpu": "Tesla T4",
            "cuda": "13.0",
            "official_metrics": "Preserve the existing Ultralytics evaluator defaults.",
            "diagnostics_confidence": 0.584,
            "diagnostics_match_iou": 0.5,
            "diagnostics_localization_min_iou": 0.2,
            "test_images": 75,
            "test_objects": 137,
        },
        "split_isolation_evidence": split_checks,
    }
    save_new(paths[0], selected)
    verify(loads(paths[0].read_bytes()) == selected and loads(paths[1].read_bytes()) == gate,
           "Selection did not survive readback")
    receipt = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
               "selection_sha256": file_sha256(paths[0]),
               "evaluator_selection_sha256": file_sha256(paths[1]),
               "checkpoint_sha256": BEST_SHA, "manifest_sha256": MANIFEST_SHA,
               "test_image_or_label_bytes_read_before_freeze": False}
    save_new(paths[2], receipt)
    verify(loads(paths[2].read_bytes()) == receipt, "Selection receipt did not survive readback")
    print(dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
