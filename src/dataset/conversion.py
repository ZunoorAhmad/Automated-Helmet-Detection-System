"""Conversion helpers from Pascal VOC boxes to YOLO labels."""

from __future__ import annotations

from .voc import BoundingBox


def voc_box_to_yolo(box: BoundingBox, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Convert absolute VOC xyxy coordinates to normalized YOLO xywh."""
    x_center = ((box.xmin + box.xmax) / 2.0) / image_width
    y_center = ((box.ymin + box.ymax) / 2.0) / image_height
    width = (box.xmax - box.xmin) / image_width
    height = (box.ymax - box.ymin) / image_height
    return (x_center, y_center, width, height)


def format_yolo_label(class_id: int, yolo_box: tuple[float, float, float, float]) -> str:
    if class_id not in {0, 1}:
        raise ValueError(f"invalid class id for helmet dataset: {class_id}")
    if any(value < 0 or value > 1 for value in yolo_box):
        raise ValueError(f"YOLO coordinates must be normalized to [0, 1]: {yolo_box}")
    return f"{class_id} " + " ".join(f"{value:.6f}" for value in yolo_box)
