"""Web upload validation and response formatting for the shared detector."""

from base64 import b64encode
from io import BytesIO
import logging
from threading import Lock
from time import perf_counter

from fastapi import HTTPException
from PIL import Image, ImageOps
from PIL.Image import open as open_pillow_image

from src.helmet_detection import CLASS_NAMES, HelmetDetector, annotate

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
log = logging.getLogger(__name__)


def decode_image(payload: bytes, content_type: str | None) -> Image.Image:
    if not payload:
        raise HTTPException(400, "Select a non-empty image.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image exceeds the 8 MiB upload limit.")
    if content_type not in FORMATS:
        raise HTTPException(415, "Use a JPEG, PNG, or WebP image.")
    try:
        with open_pillow_image(BytesIO(payload), formats=[FORMATS[content_type]]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "The image exceeds the 12 megapixel limit.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "The image exceeds the 12 megapixel limit.") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "The image is damaged or its contents do not match the file type.") from exc


class DetectionService:
    def __init__(self, detector: HelmetDetector) -> None:
        self.detector = detector
        self.lock = Lock()

    def detect(self, payload: bytes, content_type: str | None) -> dict:
        if not self.lock.acquire(blocking=False):
            raise HTTPException(429, "The detector is busy. Try again in a moment.")
        start = perf_counter()
        try:
            image = decode_image(payload, content_type)
            detections = self.detector.predict(image)
            rendered = annotate(image, detections)
            rendered.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            encoded = BytesIO()
            rendered.save(encoded, format="JPEG", quality=85)
            return {
                "width": image.width,
                "height": image.height,
                "total": len(detections),
                "with_helmet": sum(item.class_id == 0 for item in detections),
                "without_helmet": sum(item.class_id == 1 for item in detections),
                "detections": [
                    {
                        "class_id": item.class_id,
                        "class_name": CLASS_NAMES[item.class_id],
                        "confidence": item.confidence,
                        "box": item.xyxy,
                    }
                    for item in detections
                ],
                "annotated_image": "data:image/jpeg;base64," + b64encode(encoded.getvalue()).decode("ascii"),
                "processing_ms": round((perf_counter() - start) * 1000, 1),
            }
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("Helmet inference failed")
            raise HTTPException(500, "Detection failed. Check the backend terminal and try again.") from exc
        finally:
            self.lock.release()
