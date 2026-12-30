"""Render selected validation cases from the saved box audit."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from audit_predictions import CONF, DATA, OUTPUT

CASES = [
    (236, "Unmatched predictions", "Two With Helmet detections lack overlapping labels."),
    (595, "Unmatched prediction", "With Helmet confidence 0.831, best IoU 0.049."),
    (662, "Unworn helmet false positive", "With Helmet confidence 0.869 on a helmet resting on the motorcycle."),
    (411, "Low-light missed labels", "Two misses. The distant helmet had no candidate match at confidence 0.05."),
    (438, "Localization near the cutoff", "Without Helmet confidence 0.869, IoU 0.495."),
    (513, "Class reversal", "Without Helmet label, With Helmet prediction, IoU 0.798."),
    (424, "Ambiguous label", "The With Helmet label covers a head wrapped in cloth."),
    (293, "Small objects", "Three small labels; none matched at confidence 0.584."),
    (351, "Crowd with low-confidence misses", "Four of nine labels missed at confidence 0.584."),
    (303, "Crowd with mixed errors", "Four of eight labels matched. Three misses and one class swap."),
]


def font(size, bold=False):
    file = Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf")
    return ImageFont.truetype(str(file), size) if file.exists() else ImageFont.load_default(size=size)


def outline(draw, coords, color, dashed):
    x, y, u, v = map(round, coords)
    if not dashed:
        draw.rectangle((x, y, u, v), outline=color, width=3)
        return
    for start in range(x, u, 11):
        for row in (y, v):
            draw.line((start, row, min(start + 7, u), row), fill=color, width=3)
    for start in range(y, v, 11):
        for col in (x, u):
            draw.line((col, start, col, min(start + 7, v)), fill=color, width=3)


def panel(canvas, image, audit, x, y, predictions):
    size = (550, 300)
    image = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    xp = x + (size[0] - image.width) // 2
    yp = y + (size[1] - image.height) // 2
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x, y, x + size[0], y + size[1]), fill="#202832")
    canvas.paste(image, (xp, yp))
    flagged = {ev["prediction"] for ev in audit["events"] if "prediction" in ev and ev["kind"] != "correct"}
    missed = {ev["ground_truth"] for ev in audit["events"] if "ground_truth" in ev and ev["kind"] != "correct"}
    boxes = audit["predictions" if predictions else "ground_truth"]
    for i, item in enumerate(boxes):
        if predictions and item["confidence"] < CONF:
            continue
        native_w, native_h = audit["size"]
        a, b, c, d = item["box"]
        coords = (xp + a * image.width / native_w, yp + b * image.height / native_h,
                  xp + c * image.width / native_w, yp + d * image.height / native_h)
        label_class = "WH" if item["class"] == "With Helmet" else "NH"
        color = "#55e297" if label_class == "WH" else "#ffbd59"
        is_error = i in (flagged if predictions else missed)
        outline(draw, coords, color, is_error)
        label = label_class + (f' {item["confidence"]:.2f}' if predictions else "")
        label_x, label_y = int(coords[0]), max(y, int(coords[1]) - 20)
        draw.rectangle((label_x, label_y, label_x + draw.textlength(label, font=font(14)) + 8, label_y + 19), fill="#111822")
        draw.text((label_x + 4, label_y + 1), label, font=font(14, True), fill=color)


def run():
    audit = json.loads((OUTPUT / "validation_prediction_audit.json").read_bytes())
    rows = {row["image"]: row for row in audit["images"]}
    canvas = Image.new("RGB", (2320, 115 + (len(CASES) + 1) // 2 * 388), "#111822")
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 20), "YOLO11n validation error examples", font=font(32, True), fill="#f0f4f8")
    draw.text((30, 63), "WH = With Helmet     NH = Without Helmet     Dashed boxes mark an error in the label-based audit",
              font=font(21), fill="#a9bfd0")
    for index, (number, title, note) in enumerate(CASES):
        name = f"BikesHelmets{number}.png"
        x, y = 30 + index % 2 * 1155, 105 + index // 2 * 388
        row = rows[name]
        with Image.open(DATA / "images/val" / name) as handle:
            original = handle.convert("RGB")
        draw.text((x, y), f"{name}  |  {title}", font=font(22, True), fill="#f0f4f8")
        for offset, caption in [(0, "Frozen labels"), (560, f"Predictions at confidence ≥ {CONF:.3f}")]:
            draw.text((x + offset, y + 31), caption, font=font(17), fill="#a9bfd0")
            panel(canvas, original, row, x + offset, y + 56, offset != 0)
        draw.text((x, y + 361), note, font=font(17), fill="#dae4ec")
    canvas.save(OUTPUT / "validation_error_examples.png")


if __name__ == "__main__":
    run()
