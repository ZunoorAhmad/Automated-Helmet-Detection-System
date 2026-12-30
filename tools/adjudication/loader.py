"""Load duplicate adjudication manifests and processed YOLO labels."""

from __future__ import annotations

from pathlib import Path
import json
import math

from .models import AnnotationSource, Box, DuplicateGroup


CLASS_NAMES = {0: "With Helmet", 1: "Without Helmet"}


class ManifestError(ValueError):
    """Raised when an adjudication manifest cannot be loaded safely."""


def _read_yolo_label(label_path: Path, image_width: int, image_height: int) -> tuple[Box, ...]:
    boxes: list[Box] = []
    if not label_path.exists():
        raise ManifestError(f"missing label file: {label_path}")
    for line_number, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ManifestError(f"{label_path}:{line_number}: expected 5 YOLO values")
        class_id = int(parts[0])
        if class_id not in CLASS_NAMES:
            raise ManifestError(f"{label_path}:{line_number}: invalid class id {class_id}")
        x_center, y_center, width, height = (float(value) for value in parts[1:])
        values = (x_center, y_center, width, height)
        if any(math.isnan(value) or math.isinf(value) for value in values):
            raise ManifestError(f"{label_path}:{line_number}: NaN/Inf label value")
        xmin = (x_center - width / 2.0) * image_width
        ymin = (y_center - height / 2.0) * image_height
        xmax = (x_center + width / 2.0) * image_width
        ymax = (y_center + height / 2.0) * image_height
        boxes.append(
            Box(
                class_id=class_id,
                class_name=CLASS_NAMES[class_id],
                x_center=x_center,
                y_center=y_center,
                width=width,
                height=height,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
            )
        )
    return tuple(boxes)


def _source_from_payload(project_root: Path, dataset_root: Path, payload: dict[str, object]) -> AnnotationSource:
    filename = str(payload["filename"])
    split = str(payload["split"])
    label_file = str(payload.get("label_file") or f"{Path(filename).stem}.txt")
    image_width, image_height = [int(value) for value in payload["image_dimensions"]]
    image_path = dataset_root / "images" / split / filename
    label_path = dataset_root / "labels" / split / label_file
    if not image_path.exists():
        raise ManifestError(f"missing image file referenced by manifest: {image_path}")
    boxes = _read_yolo_label(label_path, image_width, image_height)
    return AnnotationSource(
        filename=filename,
        split=split,
        label_file=label_file,
        image_path=image_path,
        label_path=label_path,
        image_width=image_width,
        image_height=image_height,
        file_size=int(payload.get("file_size", image_path.stat().st_size)),
        object_count=len(boxes),
        with_helmet_count=sum(1 for box in boxes if box.class_id == 0),
        without_helmet_count=sum(1 for box in boxes if box.class_id == 1),
        boxes=boxes,
    )


def load_groups(
    project_root: Path,
    manifest_path: Path | None = None,
    dataset_root: Path | None = None,
) -> list[DuplicateGroup]:
    """Load all duplicate groups from duplicate_adjudication.json."""
    root = project_root.resolve()
    manifest = manifest_path or root / "docs" / "dataset" / "duplicate_adjudication.json"
    processed = dataset_root or root / "data" / "processed" / "helmet_detection"
    if not manifest.exists():
        raise ManifestError(f"duplicate adjudication manifest not found: {manifest}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    raw_groups = payload.get("groups")
    if not isinstance(raw_groups, list):
        raise ManifestError(f"{manifest}: expected top-level 'groups' list")
    groups: list[DuplicateGroup] = []
    for index, raw in enumerate(raw_groups, start=1):
        copies = raw.get("copies")
        if not isinstance(copies, list) or len(copies) < 2:
            raise ManifestError(f"{manifest}: group {index} must contain at least two copies")
        sources = tuple(_source_from_payload(root, processed, item) for item in copies)
        group_id = str(raw.get("group_id") or f"DUP-{index:03d}")
        sha256 = str(raw.get("sha256") or raw.get("hash") or "")
        if not sha256:
            raise ManifestError(f"{manifest}: group {group_id} missing SHA-256")
        groups.append(
            DuplicateGroup(
                group_id=group_id,
                sha256=sha256,
                classification=str(raw.get("classification", "")),
                class_conflict=bool(raw.get("class_conflict", False)),
                cross_split=len({source.split for source in sources}) > 1,
                recommendation=str(raw.get("recommendation", "")),
                reason=str(raw.get("reason", "")),
                creation_strategy=str(raw.get("creation_strategy", "")),
                difference_appearance=tuple(str(item) for item in raw.get("difference_appearance", [])),
                iou_severity=str(raw.get("iou_severity", "")),
                metrics=dict(raw.get("metrics", {})),
                sources=sources,
                raw=raw,
            )
        )
    return groups


def progress_summary(groups: list[DuplicateGroup], reviewed_hashes: set[str]) -> dict[str, int]:
    reviewed = sum(1 for group in groups if group.sha256 in reviewed_hashes)
    class_conflicts = [group for group in groups if group.class_conflict]
    cross_split = [group for group in groups if group.cross_split]
    return {
        "total": len(groups),
        "reviewed": reviewed,
        "unreviewed": len(groups) - reviewed,
        "class_conflict_total": len(class_conflicts),
        "class_conflict_reviewed": sum(1 for group in class_conflicts if group.sha256 in reviewed_hashes),
        "cross_split_total": len(cross_split),
        "cross_split_reviewed": sum(1 for group in cross_split if group.sha256 in reviewed_hashes),
    }
