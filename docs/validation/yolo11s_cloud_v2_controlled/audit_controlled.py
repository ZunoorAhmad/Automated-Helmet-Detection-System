"""Run the baseline prediction audit on the verified YOLO11s best checkpoint."""

from collections import Counter
import json
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT = ROOT / "models/experiments/yolo11s_cloud_v2_controlled_20261227_r01"
sys.path.insert(0, str(HERE.parent / "yolo11n_cloud_v2_baseline"))
import audit_predictions as audit
from render_examples import font, panel


def render():
    dataset = json.loads((HERE / "validation_prediction_audit.json").read_bytes())
    rows = dataset["images"]
    selected = []
    used = set()
    categories = [
        ("Unmatched prediction", lambda row, event: event["kind"] in {"unmatched_prediction", "duplicate_prediction"}),
        ("Unmatched prediction", lambda row, event: event["kind"] == "unmatched_prediction"),
        ("Missed annotation", lambda row, event: event["kind"] == "missed_ground_truth"),
        ("Poor localization", lambda row, event: event["kind"] == "poor_localization"),
        ("Helmet status confusion", lambda row, event: event["kind"] == "class_confusion"),
        ("Small-object failure", lambda row, event: "ground_truth" in event and
         event["kind"] != "correct" and row["ground_truth"][event["ground_truth"]]["small"]),
        ("Crowded-scene failure", lambda row, event: row["crowded"] and
         "ground_truth" in event and event["kind"] != "correct"),
        ("Crowded-scene failure", lambda row, event: row["crowded"] and
         "ground_truth" in event and event["kind"] != "correct"),
    ]
    for title, matches in categories:
        candidates = [(row, event) for row in rows if row["image"] not in used
                      for event in row["events"] if matches(row, event)]
        if not candidates:
            continue
        row, event = max(candidates, key=lambda pair: (
            len(pair[0]["ground_truth"]) if pair[0]["crowded"] and "Crowded" in title else 0,
            -pair[0]["ground_truth"][pair[1]["ground_truth"]]["size_640"] if "Small" in title else 0,
            pair[0]["predictions"][pair[1]["prediction"]]["confidence"] if "prediction" in pair[1] else 0,
        ))
        used.add(row["image"])
        gt = row["ground_truth"][event["ground_truth"]] if "ground_truth" in event else None
        pred = row["predictions"][event["prediction"]] if "prediction" in event else None
        details = [f"{gt['class']} label" if gt else "No matched label"]
        if pred:
            details.append(f"{pred['class']} prediction at {pred['confidence']:.3f}, IoU {event['iou']:.3f}")
        if "Small" in title:
            details.append(f"{gt['size_640']:.1f} px size")
        if "Crowded" in title:
            correct = Counter(item["kind"] for item in row["events"])["correct"]
            details.append(f"{correct}/{len(row['ground_truth'])} labels matched")
        selected.append((row, title, ", ".join(details)))
    width, height = 2320, 120 + (len(selected) + 1) // 2 * 388
    canvas = Image.new("RGB", (width, height), "#111822")
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 20), "YOLO11s validation error examples", font=font(32, True), fill="#f0f4f8")
    draw.text((30, 62), "WH = With Helmet     NH = Without Helmet     Dashed boxes mark label-based errors",
              font=font(21), fill="#a9bfd0")
    cases = []
    for index, (row, title, note) in enumerate(selected):
        x, y = 30 + index % 2 * 1155, 105 + index // 2 * 388
        with Image.open(audit.DATA / "images/val" / row["image"]) as handle:
            original = handle.convert("RGB")
        draw.text((x, y), f"{row['image']}  |  {title}", font=font(22, True), fill="#f0f4f8")
        for offset, caption in [(0, "Frozen labels"), (560, f"Predictions at confidence ≥ {audit.CONF:.3f}")]:
            draw.text((x + offset, y + 31), caption, font=font(17), fill="#a9bfd0")
            panel(canvas, original, row, x + offset, y + 56, offset != 0)
        draw.text((x, y + 361), note, font=font(17), fill="#dae4ec")
        cases.append({"image": row["image"], "category": title, "evidence": note})
    canvas.save(HERE / "validation_error_examples.png")
    (HERE / "validation_error_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")


if __name__ == "__main__":
    meta = json.loads((EXPERIMENT / "experiment.json").read_bytes())
    metrics = json.loads((EXPERIMENT / "validation-metrics.json").read_bytes())
    assert meta["architecture"] == "yolo11s" and meta["status"] == "completed"
    assert metrics["split"] == "val" and metrics["manifest_sha256"] == audit.MANIFEST_SHA
    assert meta["artifact_sha256"]["weights/best.pt"] == metrics["checkpoint_sha256"]
    audit.OUTPUT = HERE
    audit.CHECKPOINT = EXPERIMENT / "best.pt"
    audit.CHECKPOINT_SHA = metrics["checkpoint_sha256"]
    with TemporaryDirectory(prefix="helmet-yolo11s-audit-") as config:
        os.environ["YOLO_CONFIG_DIR"] = config
        audit.run()
    render()
