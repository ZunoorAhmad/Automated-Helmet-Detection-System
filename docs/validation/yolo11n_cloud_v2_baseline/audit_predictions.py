"""Reproduce the validation-only box audit on the frozen YOLO11n baseline."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import os

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/helmet_detection_cloud_v2"
EXPERIMENT = ROOT / "models/experiments/yolo11n_cloud_v2_baseline_20261221_r01"
CHECKPOINT = EXPERIMENT / "best.pt"
CHECKPOINT_SHA = "3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242"
MANIFEST_SHA = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
CONF = 0.584
NMS_IOU = 0.7
MATCH_IOU = 0.5
LOCALIZATION_MIN_IOU = 0.2
CLASSES = {0: "With Helmet", 1: "Without Helmet"}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    area = max(0.0, min(x2, u2) - max(x1, u1)) * max(0.0, min(y2, v2) - max(y1, v1))
    return area / ((x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - area) if area else 0.0


def ground_truth(path, width, height):
    boxes = []
    scale = 640 / max(width, height)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_id, x, y, w, h = map(float, line.split())
        box = [(x - w / 2) * width, (y - h / 2) * height,
               (x + w / 2) * width, (y + h / 2) * height]
        side = math.sqrt(w * width * h * height) * scale
        boxes.append({"class": CLASSES[int(class_id)], "box": box,
                      "size_640": side, "small": side < 32})
    return boxes


def match(ground, predictions, confidence=CONF):
    """Match model outputs in descending confidence, then explain unmatched boxes."""
    available = set(range(len(ground)))
    matched = []
    unmatched = []
    for index, pred in enumerate(predictions):
        if pred["confidence"] < confidence:
            continue
        overlaps = [(iou(pred["box"], ground[j]["box"]), j) for j in sorted(available)]
        overlap, target = max(overlaps, default=(0.0, -1))
        if overlap >= MATCH_IOU:
            kind = "correct" if pred["class"] == ground[target]["class"] else "class_confusion"
            matched.append({"kind": kind, "prediction": index, "ground_truth": target, "iou": overlap})
            available.remove(target)
        else:
            unmatched.append(index)
    candidates = sorted(
        ((iou(predictions[i]["box"], ground[j]["box"]), i, j)
         for i in unmatched for j in available if predictions[i]["class"] == ground[j]["class"]),
        reverse=True,
    )
    poorly_localized = set()
    for overlap, index, target in candidates:
        if not LOCALIZATION_MIN_IOU <= overlap < MATCH_IOU or index in poorly_localized or target not in available:
            continue
        matched.append({"kind": "poor_localization", "prediction": index, "ground_truth": target, "iou": overlap})
        poorly_localized.add(index)
        available.remove(target)
    for index in sorted(set(unmatched) - poorly_localized):
        pred = predictions[index]
        overlap, target = max(((iou(pred["box"], gt["box"]), j) for j, gt in enumerate(ground)), default=(0.0, -1))
        matched.append({"kind": "duplicate_prediction" if overlap >= MATCH_IOU else "unmatched_prediction",
                        "prediction": index, "nearest_ground_truth": target if target >= 0 else None, "iou": overlap})
    for target in sorted(available):
        gt = ground[target]
        low = [(pred["confidence"], iou(pred["box"], gt["box"]), i)
               for i, pred in enumerate(predictions)
               if pred["class"] == gt["class"] and pred["confidence"] < confidence and iou(pred["box"], gt["box"]) >= MATCH_IOU]
        evidence = max(low, default=None)
        matched.append({"kind": "missed_ground_truth", "ground_truth": target,
                        "lower_confidence_match": ({"confidence": evidence[0], "iou": evidence[1], "prediction": evidence[2]}
                                                   if evidence else None)})
    return matched


def counts(images):
    target_counts = Counter()
    category_counts = Counter()
    class_counts = {name: Counter() for name in CLASSES.values()}
    for image in images:
        for event in image["events"]:
            kind = event["kind"]
            category_counts[kind] += 1
            if "prediction" in event:
                pred = image["predictions"][event["prediction"]]
                class_counts[pred["class"]]["tp" if kind == "correct" else "fp"] += 1
            if "ground_truth" in event:
                gt = image["ground_truth"][event["ground_truth"]]
                class_counts[gt["class"]]["gt"] += 1
                if kind != "correct":
                    class_counts[gt["class"]]["fn"] += 1
                for name in ("all", "small" if gt["small"] else "other") + (("crowded",) if image["crowded"] else ()):
                    target_counts[(name, "gt")] += 1
                    target_counts[(name, "correct" if kind == "correct" else "failure")] += 1
    strata = {name: {k: target_counts[(name, k)] for k in ("gt", "correct", "failure")}
              for name in ("all", "small", "other", "crowded")}
    return {"categories": dict(category_counts), "classes": class_counts, "strata": strata}


def run():
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    assert ultralytics.__version__ == "8.4.250"
    assert checksum(CHECKPOINT) == CHECKPOINT_SHA
    manifest_path = DATA / "manifest.json"
    assert checksum(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_bytes())
    rows = [row for row in manifest["samples"] if row["split"] == "val"]
    assert len(rows) == 76
    images = [DATA / "images/val" / Path(row["source_image"]).name for row in rows]
    labels = [DATA / "labels/val" / Path(row["source_label"]).name for row in rows]
    assert set(images) == set((DATA / "images/val").iterdir())
    assert set(labels) == set((DATA / "labels/val").iterdir())
    for row, image, label in zip(rows, images, labels):
        assert image.stem == label.stem and checksum(image) == row["image_sha256"]
        assert checksum(label) == row["label_sha256"]

    model = YOLO(str(CHECKPOINT))
    assert model.names == CLASSES
    data = []
    results = model.predict(
        source=[str(path) for path in images], stream=True, device="cpu", imgsz=640, rect=False,
        conf=0.05, iou=NMS_IOU, max_det=300, save=False, verbose=False,
    )
    for result, image, label in zip(results, images, labels, strict=True):
        assert Path(result.path).name == image.name
        height, width = result.orig_shape
        ground = ground_truth(label, width, height)
        pred = [{"class": CLASSES[int(class_id)], "confidence": confidence, "box": [x1, y1, x2, y2]}
                for x1, y1, x2, y2, confidence, class_id in result.boxes.data.tolist()]
        pred.sort(key=lambda p: p["confidence"], reverse=True)
        data.append({"image": image.name, "size": [width, height], "crowded": len(ground) >= 4,
                     "ground_truth": ground, "predictions": pred, "events": match(ground, pred)})
    payload = {
        "checkpoint_sha256": CHECKPOINT_SHA, "manifest_sha256": MANIFEST_SHA, "split": "val",
        "confidence": CONF, "candidate_min_confidence": 0.05, "nms_iou": NMS_IOU,
        "match_iou": MATCH_IOU, "localization_min_iou": LOCALIZATION_MIN_IOU,
        "image_size": 640, "device": "cpu", "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "summary": counts(data), "images": data,
    }
    (OUTPUT / "validation_prediction_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    assert checksum(CHECKPOINT) == CHECKPOINT_SHA and checksum(manifest_path) == MANIFEST_SHA


if __name__ == "__main__":
    with TemporaryDirectory(prefix="helmet-validation-") as config:
        os.environ["YOLO_CONFIG_DIR"] = config
        run()
