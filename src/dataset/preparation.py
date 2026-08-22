"""Reproducible dataset preparation pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
import random
import shutil
import zipfile

import yaml

from .conversion import format_yolo_label, voc_box_to_yolo
from .validation import CLASS_MAPPING, EXCLUDED_EMPTY_STEMS, CleanedAnnotation, clean_annotation
from .voc import parse_voc_xml


DEFAULT_RANDOM_SEED = 42
DEFAULT_SPLIT = (0.70, 0.20, 0.10)


@dataclass(frozen=True)
class PreparationPaths:
    project_root: Path
    archive_path: Path
    interim_extract_dir: Path
    processed_dir: Path
    report_path: Path


@dataclass
class PreparationSummary:
    original_image_count: int = 0
    original_annotation_count: int = 0
    original_object_count: int = 0
    original_class_distribution: Counter[str] = field(default_factory=Counter)
    repaired_boxes: int = 0
    excluded_empty_annotations: list[str] = field(default_factory=list)
    resulting_image_count: int = 0
    resulting_object_count: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    split_class_distribution: dict[str, Counter[str]] = field(default_factory=dict)
    missing_pairs: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    conversion_errors: list[str] = field(default_factory=list)
    random_seed: int = DEFAULT_RANDOM_SEED

    def to_jsonable(self) -> dict[str, object]:
        return {
            "original_image_count": self.original_image_count,
            "original_annotation_count": self.original_annotation_count,
            "original_object_count": self.original_object_count,
            "original_class_distribution": dict(self.original_class_distribution),
            "repaired_boxes": self.repaired_boxes,
            "excluded_empty_annotations": self.excluded_empty_annotations,
            "resulting_image_count": self.resulting_image_count,
            "resulting_object_count": self.resulting_object_count,
            "split_counts": self.split_counts,
            "split_class_distribution": {
                split: dict(counter) for split, counter in self.split_class_distribution.items()
            },
            "missing_pairs": self.missing_pairs,
            "validation_errors": self.validation_errors,
            "conversion_errors": self.conversion_errors,
            "random_seed": self.random_seed,
            "class_mapping": CLASS_MAPPING,
            "excluded_empty_stems": sorted(EXCLUDED_EMPTY_STEMS),
        }


def default_paths(project_root: Path | None = None) -> PreparationPaths:
    root = (project_root or Path.cwd()).resolve()
    return PreparationPaths(
        project_root=root,
        archive_path=root / "archive.zip",
        interim_extract_dir=root / "data" / "interim" / "helmet_detection_extracted",
        processed_dir=root / "data" / "processed" / "helmet_detection",
        report_path=root / "docs" / "dataset" / "dataset_preparation_report.md",
    )


def _ensure_within_project(path: Path, project_root: Path) -> None:
    resolved = path.resolve()
    root = project_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to operate outside project root: {resolved}")


def _reset_generated_dir(path: Path, project_root: Path) -> None:
    _ensure_within_project(path, project_root)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def extract_archive(paths: PreparationPaths) -> None:
    if not paths.archive_path.exists():
        raise FileNotFoundError(f"raw archive not found: {paths.archive_path}")
    _reset_generated_dir(paths.interim_extract_dir, paths.project_root)
    with zipfile.ZipFile(paths.archive_path) as zf:
        bad = zf.testzip()
        if bad:
            raise ValueError(f"archive integrity check failed at member: {bad}")
        extract_root = paths.interim_extract_dir.resolve()
        for member in zf.infolist():
            target = (extract_root / member.filename).resolve()
            if target != extract_root and extract_root not in target.parents:
                raise ValueError(f"unsafe archive member path: {member.filename}")
            zf.extract(member, extract_root)


def _find_pairs(extract_dir: Path, summary: PreparationSummary) -> list[tuple[Path, Path]]:
    annotations_dir = extract_dir / "annotations"
    images_dir = extract_dir / "images"
    if not annotations_dir.is_dir() or not images_dir.is_dir():
        raise ValueError("extracted dataset must contain annotations/ and images/")

    xmls = {path.stem: path for path in annotations_dir.glob("*.xml")}
    images = {path.stem: path for path in images_dir.glob("*.png")}
    summary.original_annotation_count = len(xmls)
    summary.original_image_count = len(images)

    missing_images = sorted(set(xmls) - set(images))
    missing_xmls = sorted(set(images) - set(xmls))
    summary.missing_pairs.extend(f"annotation without image: {stem}" for stem in missing_images)
    summary.missing_pairs.extend(f"image without annotation: {stem}" for stem in missing_xmls)
    if summary.missing_pairs:
        raise ValueError("missing image/XML pairs found")

    return [(xmls[stem], images[stem]) for stem in sorted(xmls)]


def load_and_clean_annotations(paths: PreparationPaths, summary: PreparationSummary) -> list[CleanedAnnotation]:
    cleaned: list[CleanedAnnotation] = []
    for xml_path, image_path in _find_pairs(paths.interim_extract_dir, summary):
        annotation = parse_voc_xml(xml_path)
        summary.original_object_count += len(annotation.objects)
        for obj in annotation.objects:
            summary.original_class_distribution[obj.class_name] += 1
        try:
            result = clean_annotation(annotation, image_path)
        except ValueError as exc:
            summary.validation_errors.append(str(exc))
            continue
        if result is None:
            summary.excluded_empty_annotations.append(annotation.stem)
            continue
        summary.repaired_boxes += sum(1 for obj in result.objects if obj.repaired)
        cleaned.append(result)

    if summary.validation_errors:
        raise ValueError("validation failed; see summary.validation_errors")
    return cleaned


def deterministic_split(
    annotations: list[CleanedAnnotation],
    seed: int = DEFAULT_RANDOM_SEED,
    ratios: tuple[float, float, float] = DEFAULT_SPLIT,
) -> dict[str, list[CleanedAnnotation]]:
    if round(sum(ratios), 8) != 1.0:
        raise ValueError(f"split ratios must sum to 1.0: {ratios}")
    ordered = sorted(annotations, key=lambda item: item.stem)
    rng = random.Random(seed)
    shuffled = ordered[:]
    rng.shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(n_total * ratios[0])
    n_val = int(n_total * ratios[1])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _write_dataset_yaml(processed_dir: Path) -> None:
    payload = {
        "path": str(processed_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {value: key for key, value in CLASS_MAPPING.items()},
    }
    with (processed_dir / "dataset.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=False)


def write_processed_dataset(
    paths: PreparationPaths,
    splits: dict[str, list[CleanedAnnotation]],
    summary: PreparationSummary,
) -> None:
    _reset_generated_dir(paths.processed_dir, paths.project_root)
    for split in ("train", "val", "test"):
        (paths.processed_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (paths.processed_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_class_distribution: dict[str, Counter[str]] = {}
    for split, annotations in splits.items():
        split_counter: Counter[str] = Counter()
        for annotation in annotations:
            destination_image = paths.processed_dir / "images" / split / annotation.image_filename
            label_path = paths.processed_dir / "labels" / split / f"{annotation.stem}.txt"
            shutil.copy2(annotation.image_path, destination_image)

            lines: list[str] = []
            for obj in annotation.objects:
                yolo_box = voc_box_to_yolo(obj.bbox, annotation.width, annotation.height)
                try:
                    lines.append(format_yolo_label(obj.class_id, yolo_box))
                except ValueError as exc:
                    summary.conversion_errors.append(f"{annotation.xml_path}: {exc}")
                split_counter[obj.class_name] += 1
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        split_class_distribution[split] = split_counter
        summary.split_counts[split] = len(annotations)

    if summary.conversion_errors:
        raise ValueError("conversion failed; see summary.conversion_errors")

    summary.split_class_distribution = split_class_distribution
    summary.resulting_image_count = sum(summary.split_counts.values())
    summary.resulting_object_count = sum(sum(counter.values()) for counter in split_class_distribution.values())
    _write_dataset_yaml(paths.processed_dir)


def write_reports(paths: PreparationPaths, summary: PreparationSummary) -> None:
    paths.report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = paths.report_path.with_suffix(".json")
    json_path.write_text(json.dumps(summary.to_jsonable(), indent=2), encoding="utf-8")

    lines = [
        "# Dataset Preparation Report",
        "",
        "## Source Dataset",
        "",
        "- Source archive: `archive.zip`",
        "- Source format: Pascal VOC XML annotations with PNG images",
        "- Raw archive policy: immutable source data; not modified by this pipeline",
        f"- Original image count: `{summary.original_image_count}`",
        f"- Original annotation count: `{summary.original_annotation_count}`",
        f"- Original object count: `{summary.original_object_count}`",
        "",
        "## Class Mapping",
        "",
        "- `0 = With Helmet`",
        "- `1 = Without Helmet`",
        "",
        "## Cleaning Rules",
        "",
        "1. Keep already valid Pascal VOC boxes unchanged.",
        "2. Repair only the 17 verified systematic corrupt boxes by dividing `xmin`, `ymin`, `xmax`, and `ymax` by 1000.",
        "3. Validate every repaired box after repair.",
        "4. Exclude `BikesHelmets35`, `BikesHelmets459`, and `BikesHelmets735` because visual inspection showed they are not reliable negative/background samples.",
        "5. Fail the pipeline on any unexpected invalid class, missing pair, invalid box, or conversion error.",
        "",
        "## Results",
        "",
        f"- Repaired boxes: `{summary.repaired_boxes}`",
        f"- Excluded empty annotations: `{len(summary.excluded_empty_annotations)}`",
        f"- Excluded stems: `{', '.join(summary.excluded_empty_annotations)}`",
        f"- Resulting image count: `{summary.resulting_image_count}`",
        f"- Resulting object count: `{summary.resulting_object_count}`",
        f"- Random seed: `{summary.random_seed}`",
        "",
        "## Original Class Distribution",
        "",
    ]
    for class_name in CLASS_MAPPING:
        lines.append(f"- `{class_name}`: `{summary.original_class_distribution[class_name]}`")
    lines.extend(["", "## Split Counts", ""])
    for split in ("train", "val", "test"):
        lines.append(f"- `{split}`: `{summary.split_counts.get(split, 0)}` images")
    lines.extend(["", "## Class Distribution Per Split", ""])
    for split in ("train", "val", "test"):
        counter = summary.split_class_distribution.get(split, Counter())
        lines.append(f"### {split}")
        for class_name in CLASS_MAPPING:
            lines.append(f"- `{class_name}`: `{counter[class_name]}`")
        lines.append("")
    lines.extend(
        [
            "## Validation",
            "",
            f"- Missing image/annotation pairs: `{len(summary.missing_pairs)}`",
            f"- Invalid boxes after repair: `{len(summary.validation_errors)}`",
            f"- Conversion errors: `{len(summary.conversion_errors)}`",
            "",
            "17 boxes were corrected using the verified `/1000` coordinate repair rule.",
            "",
            "3 empty annotation/image pairs were excluded because visual inspection showed they were not reliable negative samples.",
            "",
        ]
    )
    paths.report_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_dataset(project_root: Path | None = None, seed: int = DEFAULT_RANDOM_SEED) -> PreparationSummary:
    paths = default_paths(project_root)
    summary = PreparationSummary(random_seed=seed)
    extract_archive(paths)
    cleaned = load_and_clean_annotations(paths, summary)
    splits = deterministic_split(cleaned, seed=seed)
    write_processed_dataset(paths, splits, summary)
    write_reports(paths, summary)
    return summary
