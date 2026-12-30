"""Render original YOLO labels and freeze reviewed representatives in a new split."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps
import yaml

from cloud_training.prepare_dataset import SPLITS, read_boxes
from cloud_training.train import load_inputs

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data/processed/helmet_detection_cloud_v1"
SOURCE = ROOT / "data/processed/helmet_detection"
REVIEW = ROOT / "cloud_training/review"
CONFIG = ROOT / "cloud_training/config.yaml"
V1_HASH = "da1bd51ec00b9b2c9b11898429fb5c3b85f9fa9d2ac6b26cd23393d7986c4b2c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def original_labels(row):
    boxes, errors = read_boxes(SOURCE / row["source_label"])
    if not boxes or errors:
        raise ValueError(f"Invalid original labels: {row['source_label']}")
    return boxes


def render_pairs(pairs, rows):
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=17)
    colors = ["#00ee83", "#ffad35"]
    for batch in range(0, len(pairs), 4):
        subset = pairs[batch:batch + 4]
        sheet = Image.new("RGB", (1310, 56 + 436 * len(subset)), "#eef2f7")
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 14), "Original YOLO overlays | green: With Helmet | orange: Without Helmet",
                  font=font, fill="#162335")
        for i, pair in enumerate(subset, batch + 1):
            top = 56 + 436 * (i - batch - 1)
            draw.text((20, top), f"Pair {i} | pHash {pair['phash_distance']} | dHash {pair['dhash_distance']}",
                      font=font, fill="#162335")
            for side, key in enumerate((pair["left"], pair["right"])):
                row = rows[key]
                with Image.open(SOURCE / row["source_image"]) as source:
                    preview = ImageOps.contain(source.convert("RGB"), (620, 360))
                boxes = original_labels(row)
                overlay = ImageDraw.Draw(preview)
                w, h = preview.size
                for j, (cls, cx, cy, bw, bh) in enumerate(boxes, 1):
                    x1, y1, x2, y2 = ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                      (cx + bw / 2) * w, (cy + bh / 2) * h)
                    overlay.rectangle((x1, y1, x2, y2), outline=colors[cls], width=2)
                    overlay.text((min(w - 24, max(0, x1)), max(0, y1 - 18)), str(j), font=small,
                                 fill=colors[cls], stroke_fill="black", stroke_width=2)
                x = 20 + side * 648
                sheet.paste(preview, (x + (620 - w) // 2, top + 30 + (360 - h) // 2))
                counts = Counter(box[0] for box in boxes)
                draw.text((x, top + 394), f"{key} > {row['split']} | With {counts[0]} / Without {counts[1]}",
                          font=small, fill="#162335")
        filename = REVIEW / f"annotation-overlays-{batch + 1}-{batch + len(subset)}.png"
        with filename.open("xb") as stream:
            sheet.save(stream, format="PNG")


def freeze(output, manifest, pairs, rows, decisions):
    output = output.resolve()
    if output.parent != V1.parent or output == V1:
        raise ValueError("Use a new sibling directory under data/processed")
    pair_keys = {frozenset((pair["left"], pair["right"])) for pair in pairs}
    reviewed, excluded = set(), {}
    for decision in decisions:
        kept, dropped = decision["keep"], decision["exclude"]
        if not dropped or len(dropped) > 2:
            raise ValueError("Expected one representative or exclusion of both uncertain members")
        keys = frozenset(([kept] if kept else []) + dropped)
        if keys not in pair_keys or keys in reviewed or len(keys) != 2:
            raise ValueError(f"Invalid or duplicate decision: {decision}")
        a, b = (rows[key] for key in keys)
        if a["split"] not in ("val", "test") or (a["split"], a["group"]) != (b["split"], b["group"]):
            raise ValueError("Review decisions must stay inside the original evaluation group")
        reviewed.add(keys)
        for key in dropped:
            excluded[key] = decision["reason"]
    if reviewed != pair_keys:
        raise ValueError("Every flagged pair needs an explicit decision")

    load_inputs(V1, CONFIG, "yolo11n")
    output.mkdir(exist_ok=False)
    for kind in ("images", "labels"):
        for split in SPLITS:
            (output / kind / split).mkdir(parents=True)
    counts = {split: Counter() for split in SPLITS}
    for row in manifest["samples"]:
        key = row["source_image"].removeprefix("images/")
        if key in excluded:
            row["reviewed_from_split"] = row["split"]
            row["split"] = None
            row["status"] = "excluded: near-duplicate evaluation review"
            row["review_reason"] = excluded[key]
        if row["split"] is None:
            continue
        split = row["split"]
        for kind in ("image", "label"):
            relative = Path(kind + "s") / split / Path(row[f"source_{kind}"]).name
            shutil.copyfile(V1 / relative, output / relative)
        boxes, errors = read_boxes(output / "labels" / split / Path(row["source_label"]).name)
        if not boxes or errors:
            raise ValueError(f"Invalid label in final dataset: {row['source_label']}")
        counts[split].update({"images": 1, "objects": len(boxes)})
        counts[split].update("with_helmet" if box[0] == 0 else "without_helmet" for box in boxes)
    shutil.copyfile(V1 / "dataset.yaml", output / "dataset.yaml")
    manifest["parent_manifest_sha256"] = V1_HASH
    manifest["evaluation_pair_decisions"] = decisions
    write_json(output / "manifest.json", manifest)
    for architecture in ("yolo11n", "yolo11s"):
        load_inputs(output, CONFIG, architecture)
    audit = read_json(V1 / "audit.json")
    prepared_groups = {row["source_image"].removeprefix("images/"): row for row in manifest["samples"]}
    pairs_checked = audit["cleaned_source"]["near_candidates"]
    crossing = [p for p in pairs_checked if all(prepared_groups[p[k]]["split"] for k in ("left", "right"))
                and prepared_groups[p["left"]]["split"] != prepared_groups[p["right"]]["split"]]
    if crossing:
        raise ValueError(f"Known related pairs cross the final splits: {crossing}")
    result = {"parent_manifest_sha256": V1_HASH, "counts": counts, "review_decisions": decisions,
              "known_near_candidate_pairs_checked": len(pairs_checked),
              "known_related_pairs_crossing_splits": len(crossing),
              "manifest_sha256": sha256((output / "manifest.json").read_bytes()).hexdigest()}
    write_json(output / "audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "review_decisions"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.output) == args.render:
        parser.error("Use either --render or --output")
    if sha256((V1 / "manifest.json").read_bytes()).hexdigest() != V1_HASH:
        raise ValueError("Unexpected v1 manifest checksum")
    manifest = read_json(V1 / "manifest.json")
    rows = {row["source_image"].removeprefix("images/"): row for row in manifest["samples"]}
    pairs = read_json(REVIEW / "review.json")["flagged"]
    if args.render:
        for pair in pairs:
            for side in ("left", "right"):
                row = rows[pair[side]]
                for kind in ("image", "label"):
                    if sha256((SOURCE / row[f"source_{kind}"]).read_bytes()).hexdigest() != row[f"{kind}_sha256"]:
                        raise ValueError(f"Original {kind} checksum differs: {pair[side]}")
        render_pairs(pairs, rows)
    else:
        freeze(args.output, manifest, pairs, rows, read_json(REVIEW / "pair-decisions-v2.json"))
