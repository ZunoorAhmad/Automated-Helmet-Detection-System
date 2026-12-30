"""Render the flagged pairs and run a second similarity screen on cloud v1."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from cloud_training.prepare_dataset import read_boxes
from cloud_training.train import load_inputs

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/processed/helmet_detection_cloud_v1"
OUT = ROOT / "cloud_training/review"


def descriptor(image, crop):
    width, height = image.size
    x, y = round(width * crop), round(height * crop)
    tile = image.crop((x, y, width - x, height - y)).resize((40, 40), Image.Resampling.LANCZOS)
    vector = np.asarray(tile, dtype=np.float32).reshape(-1, 3)
    vector -= vector.mean(axis=0)
    vector = vector.ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def contact_sheet(pairs, rows, path):
    width, height = 1020, 268
    sheet = Image.new("RGB", (width, 74 + height * len(pairs)), "#eef2f7")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=24)
    text = ImageFont.load_default(size=16)
    draw.text((20, 13), "Helmet detection | Similarity review", fill="#182433", font=title)
    draw.text((20, 46), "Original split / filename -> proposed split | Lower hash distance or higher correlation is closer.",
              fill="#314358", font=text)
    for index, pair in enumerate(pairs):
        top = 74 + height * index
        draw.rounded_rectangle((16, top, width - 16, top + height - 10), radius=12, fill="white")
        draw.text((30, top + 8), f"{index + 1:02}  {pair['similarity']}", fill="#182433", font=text)
        for side, key in enumerate((pair["left"], pair["right"])):
            row = rows[key]
            x = 30 + side * 490
            draw.text((x, top + 34), f"{key} -> {row['split']} | {row['group']}", fill="#182433", font=text)
            with Image.open(DATASET / "images" / row["split"] / Path(key).name) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (460, 177))
                size = f"{image.width}x{image.height}"
            sheet.paste(thumb, (x + (460 - thumb.width) // 2, top + 58 + (177 - thumb.height) // 2))
            counts = Counter(b[0] for b in read_boxes(DATASET / "labels" / row["split"] / (Path(key).stem + ".txt"))[0])
            draw.text((x, top + 237), f"{size} | With Helmet {counts[0]} | Without Helmet {counts[1]}",
                      fill="#314358", font=text)
    sheet.save(path)


def main():
    _, _, counts = load_inputs(DATASET, ROOT / "cloud_training/config.yaml", "yolo11n")
    _, _, comparison = load_inputs(DATASET, ROOT / "cloud_training/config.yaml", "yolo11s")
    assert counts == comparison
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((DATASET / "audit.json").read_text(encoding="utf-8"))
    rows = {r["source_image"].removeprefix("images/"): r for r in manifest["samples"] if r["split"]}
    flagged = audit["cpu_baseline"]["near_candidates"]
    assert len(flagged) == 8
    for pair in flagged:
        a, b = rows[pair["left"]], rows[pair["right"]]
        assert (a["split"], a["group"]) == (b["split"], b["group"])
        pair["similarity"] = (f"pHash {pair['phash_distance']} | dHash {pair['dhash_distance']} | "
                              f"mirrored: {pair['mirrored']} | {pair['tier']}")
    known = {frozenset((p["left"], p["right"])) for p in flagged}
    original, alternatives = [], []
    keys = sorted(rows)
    class_counts = {split: Counter() for split in counts}
    for key in keys:
        split = rows[key]["split"]
        name = Path(key).name
        boxes, errors = read_boxes(DATASET / "labels" / split / (Path(name).stem + ".txt"))
        assert boxes and not errors
        class_counts[split].update(b[0] for b in boxes)
        with Image.open(DATASET / "images" / split / name) as source:
            image = source.convert("RGB")
            original.append(descriptor(image, 0))
            alternatives.append([descriptor(view, crop) for view in (image, ImageOps.mirror(image))
                                 for crop in (0, .05, .10)])
    base = np.stack(original)
    # Compare full images against full and center-cropped views in both directions.
    matrix = (base @ np.concatenate(alternatives, axis=0).T).reshape(len(keys), len(keys), 6)
    matches = matrix.max(axis=2)
    matches = np.maximum(matches, matches.T)
    extras = []
    for i, left in enumerate(keys):
        for j in range(i + 1, len(keys)):
            right = keys[j]
            score = float(matches[i, j])
            if score >= .86 and frozenset((left, right)) not in known:
                extras.append({"left": left, "right": right, "score": round(score, 5),
                               "cross_proposed_split": rows[left]["split"] != rows[right]["split"],
                               "similarity": f"RGB correlation {score:.5f} | secondary candidate"})
    extras.sort(key=lambda pair: -pair["score"])
    OUT.mkdir(parents=True, exist_ok=True)
    contact_sheet(flagged, rows, OUT / "flagged-pairs.png")
    if extras:
        contact_sheet(extras[:20], rows, OUT / "secondary-candidates.png")
    result = {"counts": counts, "classes": {k: dict(v) for k, v in class_counts.items()},
              "manifest_status": dict(Counter(r["status"] for r in manifest["samples"])),
              "flagged": flagged, "secondary_threshold": .86, "additional_candidates": extras}
    (OUT / "review.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
