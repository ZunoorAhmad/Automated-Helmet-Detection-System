"""Prototype resize, normalization, and augmentation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter
import json
import math
import random
import shutil

import numpy as np
from PIL import Image, ImageEnhance
import yaml


TARGET_SIZE = 640
DEFAULT_SEED = 42
CLASS_NAMES = {0: "With Helmet", 1: "Without Helmet"}


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_xyxy(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        xmin = (self.x_center - self.width / 2.0) * image_width
        ymin = (self.y_center - self.height / 2.0) * image_height
        xmax = (self.x_center + self.width / 2.0) * image_width
        ymax = (self.y_center + self.height / 2.0) * image_height
        return xmin, ymin, xmax, ymax


@dataclass(frozen=True)
class TransformResult:
    image: Image.Image
    boxes: tuple[YoloBox, ...]
    discarded_boxes: int = 0


@dataclass
class PrototypeSummary:
    input_images: dict[str, int] = field(default_factory=dict)
    output_images: dict[str, int] = field(default_factory=dict)
    input_objects: dict[str, int] = field(default_factory=dict)
    output_objects: dict[str, int] = field(default_factory=dict)
    augmented_images: int = 0
    discarded_boxes: int = 0
    class_distribution: Counter[int] = field(default_factory=Counter)
    seed: int = DEFAULT_SEED
    target_size: int = TARGET_SIZE
    augment_variants: int = 1
    validation_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "input_images": self.input_images,
            "output_images": self.output_images,
            "input_objects": self.input_objects,
            "output_objects": self.output_objects,
            "augmented_images": self.augmented_images,
            "discarded_boxes": self.discarded_boxes,
            "class_distribution": {CLASS_NAMES[k]: v for k, v in sorted(self.class_distribution.items())},
            "seed": self.seed,
            "target_size": self.target_size,
            "augment_variants": self.augment_variants,
            "validation_errors": self.validation_errors,
        }


def normalize_pixels(image: Image.Image) -> np.ndarray:
    """Return float32 RGB pixels normalized to [0, 1] for later training/inference."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def read_yolo_labels(path: Path) -> tuple[YoloBox, ...]:
    boxes: list[YoloBox] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 YOLO fields")
        class_id = int(parts[0])
        if class_id not in CLASS_NAMES:
            raise ValueError(f"{path}:{line_number}: invalid class id {class_id}")
        values = [float(value) for value in parts[1:]]
        box = YoloBox(class_id, *values)
        validate_yolo_box(box, source=f"{path}:{line_number}")
        boxes.append(box)
    return tuple(boxes)


def write_yolo_labels(path: Path, boxes: tuple[YoloBox, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{box.class_id} {box.x_center:.6f} {box.y_center:.6f} {box.width:.6f} {box.height:.6f}"
        for box in boxes
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_yolo_box(box: YoloBox, source: str = "box") -> None:
    values = (box.x_center, box.y_center, box.width, box.height)
    if box.class_id not in CLASS_NAMES:
        raise ValueError(f"{source}: class id must be 0 or 1")
    if any(math.isnan(value) or math.isinf(value) for value in values):
        raise ValueError(f"{source}: NaN/Inf coordinate")
    if not (0.0 <= box.x_center <= 1.0 and 0.0 <= box.y_center <= 1.0):
        raise ValueError(f"{source}: center coordinate outside [0, 1]")
    if not (0.0 < box.width <= 1.0 and 0.0 < box.height <= 1.0):
        raise ValueError(f"{source}: width/height outside (0, 1]")
    xmin, ymin, xmax, ymax = box.to_xyxy(1, 1)
    eps = 1e-6
    if xmin < -eps or ymin < -eps or xmax > 1.0 + eps or ymax > 1.0 + eps:
        raise ValueError(f"{source}: reconstructed box outside normalized image")


def _xyxy_to_yolo(
    class_id: int,
    xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> YoloBox | None:
    xmin, ymin, xmax, ymax = xyxy
    xmin = max(0.0, min(float(image_width), xmin))
    ymin = max(0.0, min(float(image_height), ymin))
    xmax = max(0.0, min(float(image_width), xmax))
    ymax = max(0.0, min(float(image_height), ymax))
    if xmax <= xmin or ymax <= ymin:
        return None
    box = YoloBox(
        class_id=class_id,
        x_center=((xmin + xmax) / 2.0) / image_width,
        y_center=((ymin + ymax) / 2.0) / image_height,
        width=(xmax - xmin) / image_width,
        height=(ymax - ymin) / image_height,
    )
    validate_yolo_box(box)
    return box


def letterbox_image_and_boxes(
    image: Image.Image,
    boxes: tuple[YoloBox, ...],
    target_size: int = TARGET_SIZE,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> TransformResult:
    """Resize with preserved aspect ratio and padding, transforming YOLO boxes."""
    image = image.convert("RGB")
    scale = min(target_size / image.width, target_size / image.height)
    resized_width = int(round(image.width * scale))
    resized_height = int(round(image.height * scale))
    pad_x = (target_size - resized_width) // 2
    pad_y = (target_size - resized_height) // 2

    resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    output = Image.new("RGB", (target_size, target_size), pad_color)
    output.paste(resized, (pad_x, pad_y))

    transformed: list[YoloBox] = []
    discarded = 0
    for box in boxes:
        xmin, ymin, xmax, ymax = box.to_xyxy(image.width, image.height)
        new_box = _xyxy_to_yolo(
            box.class_id,
            (xmin * scale + pad_x, ymin * scale + pad_y, xmax * scale + pad_x, ymax * scale + pad_y),
            target_size,
            target_size,
        )
        if new_box is None:
            discarded += 1
        else:
            transformed.append(new_box)
    return TransformResult(output, tuple(transformed), discarded)


def horizontal_flip(image: Image.Image, boxes: tuple[YoloBox, ...]) -> TransformResult:
    flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    new_boxes = tuple(
        YoloBox(box.class_id, 1.0 - box.x_center, box.y_center, box.width, box.height)
        for box in boxes
    )
    for box in new_boxes:
        validate_yolo_box(box)
    return TransformResult(flipped, new_boxes)


def adjust_brightness(image: Image.Image, boxes: tuple[YoloBox, ...], factor: float) -> TransformResult:
    return TransformResult(ImageEnhance.Brightness(image).enhance(factor), boxes)


def rotate_image_and_boxes(image: Image.Image, boxes: tuple[YoloBox, ...], angle_degrees: float) -> TransformResult:
    image = image.convert("RGB")
    width, height = image.size
    rotated = image.rotate(angle_degrees, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(114, 114, 114))
    angle = math.radians(angle_degrees)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    cx, cy = width / 2.0, height / 2.0

    transformed: list[YoloBox] = []
    discarded = 0
    for box in boxes:
        xmin, ymin, xmax, ymax = box.to_xyxy(width, height)
        points = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        rotated_points = []
        for x, y in points:
            dx, dy = x - cx, y - cy
            rx = cos_a * dx - sin_a * dy + cx
            ry = sin_a * dx + cos_a * dy + cy
            rotated_points.append((rx, ry))
        xs = [point[0] for point in rotated_points]
        ys = [point[1] for point in rotated_points]
        new_box = _xyxy_to_yolo(box.class_id, (min(xs), min(ys), max(xs), max(ys)), width, height)
        if new_box is None:
            discarded += 1
        else:
            transformed.append(new_box)
    return TransformResult(rotated, tuple(transformed), discarded)


def scale_image_and_boxes(image: Image.Image, boxes: tuple[YoloBox, ...], factor: float) -> TransformResult:
    image = image.convert("RGB")
    width, height = image.size
    scaled_width = max(1, int(round(width * factor)))
    scaled_height = max(1, int(round(height * factor)))
    scaled = image.resize((scaled_width, scaled_height), Image.Resampling.BICUBIC)
    if factor >= 1.0:
        left = max(0, (scaled_width - width) // 2)
        top = max(0, (scaled_height - height) // 2)
        output = scaled.crop((left, top, left + width, top + height))
    else:
        output = Image.new("RGB", (width, height), (114, 114, 114))
        left = (width - scaled_width) // 2
        top = (height - scaled_height) // 2
        output.paste(scaled, (left, top))

    cx, cy = width / 2.0, height / 2.0
    transformed: list[YoloBox] = []
    discarded = 0
    for box in boxes:
        xmin, ymin, xmax, ymax = box.to_xyxy(width, height)
        new_box = _xyxy_to_yolo(
            box.class_id,
            (
                (xmin - cx) * factor + cx,
                (ymin - cy) * factor + cy,
                (xmax - cx) * factor + cx,
                (ymax - cy) * factor + cy,
            ),
            width,
            height,
        )
        if new_box is None:
            discarded += 1
        else:
            transformed.append(new_box)
    return TransformResult(output, tuple(transformed), discarded)


def augment_image(
    image: Image.Image,
    boxes: tuple[YoloBox, ...],
    rng: random.Random,
    flip_probability: float = 0.5,
    rotation_degrees: tuple[float, float] = (-10.0, 10.0),
    brightness_range: tuple[float, float] = (0.8, 1.2),
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> TransformResult:
    result = TransformResult(image.copy(), boxes)
    discarded = 0
    if rng.random() < flip_probability:
        result = horizontal_flip(result.image, result.boxes)
    result = rotate_image_and_boxes(result.image, result.boxes, rng.uniform(*rotation_degrees))
    discarded += result.discarded_boxes
    result = adjust_brightness(result.image, result.boxes, rng.uniform(*brightness_range))
    result = scale_image_and_boxes(result.image, result.boxes, rng.uniform(*scale_range))
    discarded += result.discarded_boxes
    return TransformResult(result.image, result.boxes, discarded)


def _reset_output_dir(path: Path, project_root: Path) -> None:
    resolved = path.resolve()
    root = project_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to reset path outside project: {resolved}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _write_dataset_yaml(output_dir: Path) -> None:
    payload = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    (output_dir / "dataset.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def prepare_prototype_dataset(
    project_root: Path,
    augment_variants: int = 1,
    seed: int = DEFAULT_SEED,
    target_size: int = TARGET_SIZE,
) -> PrototypeSummary:
    if augment_variants < 0:
        raise ValueError("augment_variants must be non-negative")
    root = project_root.resolve()
    input_dir = root / "data" / "processed" / "helmet_detection"
    output_dir = root / "data" / "processed" / "helmet_detection_prototype"
    report_dir = output_dir / "reports"
    if not input_dir.exists():
        raise FileNotFoundError(f"input cleaned YOLO dataset not found: {input_dir}")
    _reset_output_dir(output_dir, root)
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    summary = PrototypeSummary(seed=seed, target_size=target_size, augment_variants=augment_variants)
    rng = random.Random(seed)

    for split in ("train", "val", "test"):
        image_paths = sorted((input_dir / "images" / split).glob("*.png"))
        summary.input_images[split] = len(image_paths)
        summary.output_images[split] = 0
        summary.input_objects[split] = 0
        summary.output_objects[split] = 0
        for image_path in image_paths:
            label_path = input_dir / "labels" / split / f"{image_path.stem}.txt"
            boxes = read_yolo_labels(label_path)
            summary.input_objects[split] += len(boxes)
            with Image.open(image_path) as image:
                letterboxed = letterbox_image_and_boxes(image, boxes, target_size=target_size)
            out_image = output_dir / "images" / split / image_path.name
            out_label = output_dir / "labels" / split / f"{image_path.stem}.txt"
            letterboxed.image.save(out_image)
            write_yolo_labels(out_label, letterboxed.boxes)
            summary.output_images[split] += 1
            summary.output_objects[split] += len(letterboxed.boxes)
            summary.discarded_boxes += letterboxed.discarded_boxes
            summary.class_distribution.update(box.class_id for box in letterboxed.boxes)

            if split == "train":
                for variant in range(augment_variants):
                    augmented = augment_image(letterboxed.image, letterboxed.boxes, rng)
                    suffix = f"_aug{variant + 1:02d}"
                    aug_image = output_dir / "images" / split / f"{image_path.stem}{suffix}.png"
                    aug_label = output_dir / "labels" / split / f"{image_path.stem}{suffix}.txt"
                    augmented.image.save(aug_image)
                    write_yolo_labels(aug_label, augmented.boxes)
                    summary.output_images[split] += 1
                    summary.output_objects[split] += len(augmented.boxes)
                    summary.augmented_images += 1
                    summary.discarded_boxes += augmented.discarded_boxes
                    summary.class_distribution.update(box.class_id for box in augmented.boxes)

    _write_dataset_yaml(output_dir)
    summary_path = report_dir / "prototype_preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    write_prototype_report(root, input_dir, output_dir, summary)
    return summary


def write_prototype_report(
    project_root: Path,
    input_dir: Path,
    output_dir: Path,
    summary: PrototypeSummary,
) -> None:
    report_path = project_root / "docs" / "dataset" / "prototype_preprocessing_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    total_input_images = sum(summary.input_images.values())
    total_output_images = sum(summary.output_images.values())
    total_input_objects = sum(summary.input_objects.values())
    total_output_objects = sum(summary.output_objects.values())
    lines = [
        "# Prototype Preprocessing Report",
        "",
        "## Input Dataset",
        "",
        f"- Input cleaned YOLO dataset: `{input_dir}`",
        "- Raw source: `archive.zip` kept immutable.",
        "- Original Pascal VOC annotations were converted to YOLO by the existing preparation pipeline.",
        "- Previous cleaning repaired 17 verified `/1000` coordinate-corruption boxes.",
        "- Previous cleaning excluded `BikesHelmets35`, `BikesHelmets459`, and `BikesHelmets735`.",
        "",
        "## Dataset Statistics Before Preprocessing",
        "",
        f"- Images: `{total_input_images}`",
        f"- Objects: `{total_input_objects}`",
        f"- Train/val/test images: `{summary.input_images.get('train', 0)} / {summary.input_images.get('val', 0)} / {summary.input_images.get('test', 0)}`",
        "",
        "## Resize Methodology",
        "",
        f"- Target dimensions: `{summary.target_size}x{summary.target_size}`",
        "- Letterbox resizing preserves aspect ratio by scaling the image to fit inside the target square and padding the remaining area.",
        "- Bounding boxes are transformed using the same scale and padding, then written as normalized YOLO coordinates.",
        "- Source aspect ratio is not distorted.",
        "",
        "## Pixel Normalization",
        "",
        "- Image files remain standard 8-bit RGB PNG images.",
        "- A reusable `normalize_pixels(image)` operation converts pixels to `float32` using `pixel_value / 255.0` for later training or inference.",
        "- Pixel normalization is different from YOLO label-coordinate normalization. Labels are normalized geometry values; image normalization converts RGB intensity values.",
        "- YOLO training pipelines can also normalize pixel values internally.",
        "",
        "## Augmentation",
        "",
        "- Augmentation is applied only to the training split.",
        "- Validation and test images are resized/letterboxed only and remain unaugmented for fair evaluation.",
        "- Methods: horizontal flip, small rotation, brightness adjustment, and scaling/zoom.",
        "- Parameters: horizontal flip probability 0.5; rotation range -10 to +10 degrees; brightness range 0.8x to 1.2x; scaling range 0.8x to 1.2x.",
        f"- Augmented variants per training image: `{summary.augment_variants}`",
        f"- Random seed: `{summary.seed}`",
        "",
        "## Dataset Statistics After Preprocessing",
        "",
        f"- Images: `{total_output_images}`",
        f"- Objects: `{total_output_objects}`",
        f"- Train/val/test images: `{summary.output_images.get('train', 0)} / {summary.output_images.get('val', 0)} / {summary.output_images.get('test', 0)}`",
        f"- Augmented training images created: `{summary.augmented_images}`",
        f"- Boxes discarded because of augmentation clipping/zero-area: `{summary.discarded_boxes}`",
        f"- With Helmet objects: `{summary.class_distribution[0]}`",
        f"- Without Helmet objects: `{summary.class_distribution[1]}`",
        "",
        "## Output Directory",
        "",
        f"- `{output_dir}`",
        "",
        "## Known Limitation",
        "",
        "Duplicate image-content leakage remains unresolved for this prototype dataset and will be addressed before final model evaluation.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")




