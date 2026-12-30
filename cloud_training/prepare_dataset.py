"""Audit existing YOLO datasets and stage a separate group-aware cloud split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image
import yaml

SPLITS = ("train", "val", "test")
CLASSES = {0: "With Helmet", 1: "Without Helmet"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass
class Sample:
    split: str
    image: Path
    label: Path
    boxes: list
    pixel_sha: str
    hashes: tuple

    @property
    def key(self):
        return f"{self.split}/{self.image.name}"


def fingerprint(gray):
    pixels = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(pixels)[:8, :8].ravel()[1:]
    diff = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    pack = lambda bits: int.from_bytes(np.packbits(bits).tobytes(), "big")
    return pack(low > np.median(low)), pack(diff[:, 1:] > diff[:, :-1])


def read_boxes(path):
    boxes, errors = [], []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            if len(fields) != 5 or int(fields[0]) not in CLASSES:
                raise ValueError
            cls = int(fields[0])
            x, y, w, h = map(float, fields[1:])
            if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
                raise ValueError
        except ValueError:
            errors.append(("invalid_boxes", line_no))
            continue
        # Labels were rounded to six decimals. Allow round-off at image edges.
        if min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
            errors.append(("out_of_bounds_boxes", line_no))
        boxes.append((cls, x, y, w, h))
    return boxes, errors


def scan(root):
    config = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    samples, summaries, byte_groups, pixels = [], {}, defaultdict(list), defaultdict(list)
    for split in SPLITS:
        images = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        labels = {p.stem: p for p in (root / "labels" / split).glob("*.txt")}
        issues = defaultdict(list)
        classes = Counter()
        for image in images:
            label = labels.get(image.stem)
            if label is None:
                issues["missing_labels"].append(image.name)
                continue
            boxes, errors = read_boxes(label)
            if not boxes and not errors:
                issues["empty_labels"].append(label.name)
            for kind, line in errors:
                issues[kind].append(f"{label.name}:{line}")
            classes.update(box[0] for box in boxes)
            try:
                with Image.open(image) as view:
                    rgb = view.convert("RGB")
                    pixel_sha = sha256(f"{rgb.size}:".encode() + rgb.tobytes()).hexdigest()
                    gray = np.asarray(rgb.convert("L"))
                    hashes = fingerprint(gray), fingerprint(gray[:, ::-1])
            except (OSError, ValueError):
                issues["unreadable_images"].append(image.name)
                continue
            item = Sample(split, image, label, boxes, pixel_sha, hashes)
            samples.append(item)
            pixels[pixel_sha].append(item)
            byte_groups[digest(image)].append(item)
        stems = {image.stem for image in images}
        if len(stems) != len(images):
            issues["ambiguous_image_stems"].append(split)
        issues["missing_images"] = sorted(f"{stem}.txt" for stem in labels.keys() - stems)
        summaries[split] = {
            "images": len(images), "label_files": len(labels), "objects": sum(classes.values()),
            "class_counts": {name: classes[key] for key, name in CLASSES.items()},
            "issues": dict(issues),
        }

    def duplicates(groups):
        return [
            {"members": [m.key for m in members], "cross_split": len({m.split for m in members}) > 1,
             "differing_labels": len({tuple(sorted(m.boxes)) for m in members}) > 1}
            for members in groups.values() if len(members) > 1
        ]

    return samples, {
        "config": config, "classes_match": config["names"] == CLASSES,
        "splits": summaries, "byte_duplicate_groups": duplicates(byte_groups),
        "decoded_pixel_duplicate_groups": duplicates(pixels),
    }


def near_pairs(samples):
    pairs = []
    for left, right in combinations(samples, 2):
        if left.pixel_sha == right.pixel_sha:
            continue
        p, d = left.hashes[0]
        variants = [
            ((p ^ rp).bit_count(), (d ^ rd).bit_count(), mirrored)
            for mirrored, (rp, rd) in enumerate(right.hashes)
        ]
        # A broader review band is grouped too, so uncertain similarities stay in a single split.
        candidates = [(dp, dd, flip) for dp, dd, flip in variants if dp <= 10 and dd <= 12]
        if candidates:
            dp, dd, flip = min(candidates, key=lambda v: (sum(v[:2]), v))
            pairs.append({
                "left": left.key, "right": right.key, "phash_distance": dp, "dhash_distance": dd,
                "mirrored": bool(flip), "cross_original_split": left.split != right.split,
                "tier": "strong candidate" if dp <= 6 and dd <= 8 else "manual review",
            })
    return pairs


def make_groups(samples, pairs, extra_pairs=()):
    parent = {s.key: s.key for s in samples}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    same_pixels = {}
    exact_links = []
    for sample in samples:
        first = same_pixels.setdefault(sample.pixel_sha, sample.key)
        if first != sample.key:
            exact_links.append((first, sample.key))
    for left, right in exact_links + [(p["left"], p["right"]) for p in pairs] + list(extra_pairs):
        a, b = sorted((root(left), root(right)))
        parent[b] = a
    groups = defaultdict(list)
    for sample in samples:
        groups[root(sample.key)].append(sample)
    return list(groups.values())


def group_split(groups, seed):
    ratios = np.array([.70, .15, .15])
    # Optimize image counts and both object class counts together.
    vectors = np.array([[len(g), *(sum(b[0] == c for sample in g for b in sample.boxes) for c in CLASSES)] for g in groups])
    target = ratios[:, None] * vectors.sum(axis=0)
    rng = random.Random(seed)
    best = None
    for _ in range(32):
        order = list(range(len(groups)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(groups[i]), reverse=True)
        counts = np.zeros_like(target)
        assignments = {}
        for index in order:
            errors = []
            for split in range(3):
                before = (counts[split] - target[split]) / np.maximum(target[split], 1)
                after = (counts[split] + vectors[index] - target[split]) / np.maximum(target[split], 1)
                errors.append(float(np.sum(after ** 2 - before ** 2)))
            selected = min(range(3), key=errors.__getitem__)
            counts[selected] += vectors[index]
            assignments[index] = SPLITS[selected]
        if np.any(counts <= 0):
            continue
        score = float(np.sum(((counts - target) / np.maximum(target, 1)) ** 2))
        if best is None or score < best[0]:
            best = (score, assignments, counts.astype(int).tolist())
    if best is None:
        raise ValueError("Unable to represent both classes in every split with these groups")
    return best[1:]


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def prepare(source, baseline, out, seed=42, related=None):
    for original in (source.resolve(), baseline.resolve()):
        if out.resolve() == original or original in out.resolve().parents:
            raise ValueError("The output must be outside the original datasets")
    source_samples, source_audit = scan(source)
    baseline_samples, baseline_audit = scan(baseline)
    for audit in (source_audit, baseline_audit):
        if not audit["classes_match"] or any(any(s["issues"].values()) for s in audit["splits"].values()):
            raise ValueError(f"Resolve dataset integrity errors before splitting: {audit}")
        if any(audit["config"].get(split) != f"images/{split}" for split in SPLITS):
            raise ValueError("Unexpected dataset split configuration")

    exact = Counter(item.pixel_sha for item in source_samples)
    retained = [item for item in source_samples if exact[item.pixel_sha] == 1]
    if {i.key for i in retained} != {i.key for i in baseline_samples}:
        raise ValueError("The CPU baseline differs from the exact-pixel-unique source subset")
    baseline_by_key = {i.key: i for i in baseline_samples}
    if any(digest(i.image) != digest(baseline_by_key[i.key].image)
           or digest(i.label) != digest(baseline_by_key[i.key].label) for i in retained):
        raise ValueError("A CPU baseline image or label differs from its cleaned source")

    source_pairs = near_pairs(source_samples)
    keys = {i.key for i in retained}
    pairs = [p for p in source_pairs if p["left"] in keys and p["right"] in keys]
    manual = json.loads(related.read_text(encoding="utf-8")) if related else []
    # Preserve links through excluded duplicate images by grouping the full candidate graph first.
    by_full_group = make_groups(source_samples, source_pairs, [tuple(p) for p in manual])
    groups = [[item for item in group if item.key in keys] for group in by_full_group]
    groups = [group for group in groups if group]
    assignments, counts = group_split(groups, seed)
    by_key = {item.key: (assignments[i], f"group-{i + 1:04}") for i, group in enumerate(groups) for item in group}
    manifest = []
    source_audit["near_candidates"] = source_pairs
    baseline_audit["near_candidates"] = pairs
    for item in source_samples:
        split, group_id = by_key.get(item.key, (None, None))
        manifest.append({
            "source_image": f"images/{item.key}", "source_label": f"labels/{item.split}/{item.label.name}",
            "source_split": item.split, "split": split, "group": group_id,
            "status": "retained" if split else "excluded: exact decoded-pixel duplicate group",
            "image_sha256": digest(item.image), "label_sha256": digest(item.label), "pixel_sha256": item.pixel_sha,
        })
    for split in SPLITS:
        selected = [item for item in retained if by_key[item.key][0] == split]
        if len({item.image.name for item in selected}) != len(selected):
            raise ValueError(f"Duplicate destination filenames for {split}")

    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
    for item in retained:
        split = by_key[item.key][0]
        shutil.copyfile(item.image, out / "images" / split / item.image.name)
        shutil.copyfile(item.label, out / "labels" / split / item.label.name)
    (out / "dataset.yaml").write_text(yaml.safe_dump({
        **{split: f"images/{split}" for split in SPLITS}, "names": CLASSES,
    }), encoding="utf-8")
    dump_json(out / "manifest.json", {"seed": seed, "samples": manifest, "manual_related_pairs": manual})
    dump_json(out / "audit.json", {
        "cleaned_source": source_audit, "cpu_baseline": baseline_audit,
        "proposed_split": dict(zip(SPLITS, (dict(zip(("images", *CLASSES.values()), row)) for row in counts))),
        "groups": len(groups), "largest_group": max(map(len, groups)),
        "candidate_pairs_crossing_proposed_split": sum(by_key[p["left"]][0] != by_key[p["right"]][0] for p in pairs),
    })
    print(dict(zip(SPLITS, counts)), f"groups={len(groups)} largest={max(map(len, groups))}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed/helmet_detection"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/helmet_demo_bv7emcxe/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--related", type=Path, help="Optional JSON array of additional related image-key pairs")
    args = parser.parse_args()
    prepare(args.source, args.baseline, args.out, args.seed, args.related)
