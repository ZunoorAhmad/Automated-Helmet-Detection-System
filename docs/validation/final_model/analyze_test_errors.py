"""Explain the frozen test predictions without running inference again."""

from collections import Counter
from json import dumps, loads
from pathlib import Path
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "yolo11n_cloud_v2_baseline"))
from audit_predictions import CLASSES, LOCALIZATION_MIN_IOU, checksum, counts, ground_truth, match
from render_examples import font, panel


def save(path, data):
    with path.open("x", encoding="utf-8") as output:
        output.write(dumps(data, indent=2, allow_nan=False) + "\n")


def selected_cases(rows):
    cases = []
    used = set()
    policies = [
        ("Unmatched prediction", lambda r, e: e["kind"] == "unmatched_prediction",
         lambda r, e: r["predictions"][e["prediction"]]["confidence"]),
        ("Missed annotation", lambda r, e: e["kind"] == "missed_ground_truth",
         lambda r, e: r["ground_truth"][e["ground_truth"]]["size_640"]),
        ("Poor localization", lambda r, e: e["kind"] == "poor_localization",
         lambda r, e: e["iou"]),
        ("Helmet status confusion", lambda r, e: e["kind"] == "class_confusion",
         lambda r, e: r["predictions"][e["prediction"]]["confidence"]),
        ("Small-object failure",
         lambda r, e: e["kind"] != "correct" and "ground_truth" in e and
         r["ground_truth"][e["ground_truth"]]["small"],
         lambda r, e: -r["ground_truth"][e["ground_truth"]]["size_640"]),
        ("Crowded-scene failure",
         lambda r, e: r["crowded"] and e["kind"] != "correct" and "ground_truth" in e,
         lambda r, e: len(r["ground_truth"])),
        ("Unmatched prediction", lambda r, e: e["kind"] == "unmatched_prediction",
         lambda r, e: r["predictions"][e["prediction"]]["confidence"]),
        ("Missed annotation", lambda r, e: e["kind"] == "missed_ground_truth",
         lambda r, e: r["ground_truth"][e["ground_truth"]]["size_640"]),
    ]
    for category, accept, score in policies:
        candidates = [(row, event) for row in rows if row["image"] not in used
                      for event in row["events"] if accept(row, event)]
        if not candidates:
            continue
        row, event = max(candidates, key=lambda pair: score(*pair))
        used.add(row["image"])
        gt = row["ground_truth"][event["ground_truth"]] if "ground_truth" in event else None
        pred = row["predictions"][event["prediction"]] if "prediction" in event else None
        evidence = [f"{gt['class']} label" if gt else "No matched label"]
        if pred:
            evidence.append(f"{pred['class']} score {pred['confidence']:.3f}, IoU {event['iou']:.3f}")
        if alternative := event.get("lower_confidence_match"):
            evidence.append(f"below-threshold match score {alternative['confidence']:.3f}, IoU {alternative['iou']:.3f}")
        if gt and gt["small"]:
            evidence.append(f"size {gt['size_640']:.1f} px")
        if row["crowded"]:
            matched = sum(e["kind"] == "correct" for e in row["events"])
            evidence.append(f"{matched}/{len(row['ground_truth'])} labels matched")
        cases.append({"image": row["image"], "category": category, "evidence": ", ".join(evidence),
                      "event": event, "ground_truth": gt, "prediction": pred})
    return cases


def render(cases, rows, dataset, path, confidence):
    width, height = 2320, 120 + (len(cases) + 1) // 2 * 388
    sheet = Image.new("RGB", (width, height), "#111822")
    draw = ImageDraw.Draw(sheet)
    draw.text((28, 20), "YOLO11n held-out test error examples", font=font(32, True), fill="#f0f4f8")
    draw.text((30, 62), "WH = With Helmet     NH = Without Helmet     Dashed boxes mark label-based errors",
              font=font(21), fill="#a9bfd0")
    for index, case in enumerate(cases):
        name = case["image"]
        row = rows[name]
        x, y = 30 + index % 2 * 1155, 105 + index // 2 * 388
        with Image.open(dataset / "images/test" / name) as handle:
            original = handle.convert("RGB")
        draw.text((x, y), f"{name}  |  {case['category']}", font=font(22, True), fill="#f0f4f8")
        for offset, caption in ((0, "Frozen labels"), (560, f"Predictions at confidence >= {confidence:.3f}")):
            draw.text((x + offset, y + 31), caption, font=font(17), fill="#a9bfd0")
            panel(sheet, original, row, x + offset, y + 56, offset != 0)
        draw.text((x, y + 361), case["evidence"], font=font(17), fill="#dae4ec")
    with path.open("xb") as output:
        sheet.save(output, format="PNG")


def main():
    out = HERE / "held_out_test"
    if any((out / name).exists() for name in ("error_audit.json", "representative_errors.json", "error_examples.png")):
        raise ValueError("Diagnostic output already exists")
    selected_path = HERE / "model_selection.json"
    selected = loads(selected_path.read_bytes())
    receipt = loads((HERE / "selection_freeze.json").read_bytes())
    prediction = loads((out / "test_predictions.json").read_bytes())
    metrics = loads((out / "metrics.json").read_bytes())
    selection_sha = checksum(selected_path)
    if not (selection_sha == receipt["selection_sha256"] == prediction["selection_sha256"] == metrics["selection_sha256"]
            and selected["status"] == "frozen" and selected["selected_architecture"] == metrics["architecture"] == "yolo11n"
            and selected["checkpoint_sha256"] == metrics["checkpoint_sha256"] == prediction["checkpoint_sha256"]
            and selected["dataset_manifest_sha256"] == metrics["manifest_sha256"] == prediction["manifest_sha256"]
            and prediction["split"] == metrics["split"] == "test"):
        raise ValueError("Prediction, selection or metric provenance mismatch")
    manifest_path = ROOT / selected["dataset_manifest"]
    if checksum(manifest_path) != metrics["manifest_sha256"]:
        raise ValueError("Frozen dataset mismatch")
    dataset = manifest_path.parent
    rows = {Path(row["source_image"]).name: row for row in loads(manifest_path.read_bytes())["samples"]
            if row["split"] == "test"}
    seen = {}
    protocol = selected["evaluation_protocol"]
    if (protocol["diagnostics_confidence"], protocol["diagnostics_match_iou"],
            protocol["diagnostics_localization_min_iou"]) != (0.584, 0.5, LOCALIZATION_MIN_IOU):
        raise ValueError("Fixed image audit protocol mismatch")
    confidence = protocol["diagnostics_confidence"]
    for row in prediction["images"]:
        name = row["image"]
        entry = rows[name]
        image, label = dataset / "images/test" / name, dataset / "labels/test" / Path(entry["source_label"]).name
        if not (name not in seen and checksum(image) == entry["image_sha256"] == row["image_sha256"]
                and checksum(label) == entry["label_sha256"] == row["label_sha256"]):
            raise ValueError(f"Test prediction inputs mismatch: {name}")
        ground = ground_truth(label, *row["size"])
        boxes = sorted(row["predictions"], key=lambda pred: pred["confidence"], reverse=True)
        seen[name] = {"image": name, "size": row["size"], "ground_truth": ground, "predictions": boxes,
                      "crowded": len(ground) >= 4, "events": match(ground, boxes, confidence)}
    if set(seen) != set(rows) or len(seen) != 75:
        raise ValueError("Prediction coverage differs from the frozen test split")
    cases = selected_cases(list(seen.values()))
    summary = counts(seen.values())
    if {name: summary["classes"][name]["gt"] for name in CLASSES.values()} != metrics["objects_by_class"]:
        raise ValueError("Audit object counts do not match the evaluation")
    save(out / "error_audit.json", {
        "split": "test", "selection_sha256": selection_sha, "checkpoint_sha256": metrics["checkpoint_sha256"],
        "source_predictions_sha256": checksum(out / "test_predictions.json"), "confidence": confidence,
        "candidate_min_confidence": prediction["candidate_min_confidence"], "nms_iou": prediction["nms_iou"],
        "match_iou": protocol["diagnostics_match_iou"], "localization_min_iou": LOCALIZATION_MIN_IOU,
        "images_with_at_least_four_labels": sum(row["crowded"] for row in seen.values()),
        "summary": summary, "images": list(seen.values()),
    })
    save(out / "representative_errors.json", cases)
    render(cases, seen, dataset, out / "error_examples.png", confidence)
    print(dumps({"summary": summary, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
