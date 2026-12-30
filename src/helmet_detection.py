"""Shared prediction service for the two-class helmet detector."""

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import os

from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.Image import open as open_pillow_image

from src.dataset.prototype_preprocessing import CLASS_NAMES
from src.model_config import MODELS, DEFAULT_MODEL, spec_for


ROOT = Path(__file__).resolve().parents[1]
FINAL_CHECKPOINT = MODELS[DEFAULT_MODEL]["path"]
FINAL_CHECKPOINT_SHA256 = MODELS[DEFAULT_MODEL]["sha256"]
INFERENCE_SIZE = 640


def resolve_checkpoint(value: str | Path | None = None) -> Path:
    selected=value or os.getenv("HELMET_WEIGHTS")
    if selected is None:
        name=os.getenv("HELMET_MODEL",DEFAULT_MODEL)
        if name not in MODELS:raise ValueError(f"Unknown HELMET_MODEL {name!r}; choose {', '.join(MODELS)}")
        selected=FINAL_CHECKPOINT if name==DEFAULT_MODEL else MODELS[name]["path"]
    path = Path(selected).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    xyxy: tuple[float, float, float, float]


def open_image(path: Path) -> Image.Image:
    # Keep the supported formats fixed when Ultralytics wraps Pillow's global opener.
    with open_pillow_image(path, formats=["PNG", "JPEG", "WEBP", "BMP"]) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Image exceeds the 25-megapixel limit.")
        return ImageOps.exif_transpose(image).convert("RGB")


class HelmetDetector:
    def __init__(self, weights: Path) -> None:
        weights = resolve_checkpoint(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Trained weights missing: {weights}")

        _,spec=spec_for(weights)
        expected=FINAL_CHECKPOINT_SHA256 if weights==FINAL_CHECKPOINT.resolve() else spec["sha256"] if spec else None
        if expected and sha256(weights.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Selected checkpoint SHA-256 mismatch: {weights}")
        self.checkpoint=weights

        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        if self.model.task != "detect" or self.model.names != CLASS_NAMES:
            raise ValueError("Expected a detection checkpoint with 0 = With Helmet and 1 = Without Helmet.")

    def predict(self, image: Image.Image, confidence: float = 0.25, iou: float = 0.45) -> list[Detection]:
        if not (0 < confidence <= 1 and 0 < iou <= 1):
            raise ValueError("Confidence and IoU must be greater than 0 and at most 1.")
        # Ultralytics letterboxes and normalizes the input, then returns boxes in original image pixels.
        result = self.model.predict(image, imgsz=INFERENCE_SIZE, conf=confidence, iou=iou, device="cpu", verbose=False)[0]
        return [
            Detection(int(class_id), score, tuple(box))
            for class_id, score, box in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True
            )
        ]


def annotate(image: Image.Image, detections: list[Detection]) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    font_size = max(12, min(image.width, image.height) // 24)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = (0, 125, 85) if detection.class_id == 0 else (185, 66, 0)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, font_size // 5))
        label = f"{CLASS_NAMES[detection.class_id]} {detection.confidence:.0%}"
        x = max(0, min(int(x1), image.width - int(draw.textlength(label, font=font)) - 4))
        y = max(0, int(y1) - font_size - 5)
        draw.text((x + 2, y + 2), label, font=font, fill="white", stroke_width=2, stroke_fill=color)
    return output
