"""Capture and annotate one webcam frame at a time off the Tkinter thread."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import sys
from threading import Event, Lock, Thread
from time import perf_counter

import cv2
from PIL import Image

from src.helmet_detection import Detection, annotate


def open_default_camera():
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    return cv2.VideoCapture(0, backend)


@dataclass(frozen=True)
class CameraFrame:
    original: Image.Image
    annotated: Image.Image
    detections: list[Detection]
    fps: float | None
    inference_ms: float | None = None


class WebcamSession:
    def __init__(self, predict: Callable[[Image.Image], list[Detection]], interval_ms: int = 100) -> None:
        self._stop = Event()
        self._lock = Lock()
        self._latest = None
        self.error = None
        self._thread = Thread(target=self._run, args=(predict, interval_ms / 1000), name="helmet-camera")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def is_running(self) -> bool:
        return self._thread.is_alive()

    def take_latest(self) -> CameraFrame | None:
        with self._lock:
            frame = self._latest
            self._latest = None
        return frame

    def _run(self, predict, interval: float) -> None:
        camera = None
        phase = "Could not open camera. Check Windows camera permissions and close other camera apps"
        try:
            if self._stop.is_set():
                return
            camera = open_default_camera()
            if not camera.isOpened():
                raise RuntimeError("the default webcam is unavailable, busy, or access was denied")

            timestamps = deque(maxlen=11)
            failures = 0
            while not self._stop.is_set():
                start = perf_counter()
                phase = "Could not read from the webcam"
                ok, bgr = camera.read()
                if self._stop.is_set():
                    break
                if not ok or bgr is None or bgr.size == 0:
                    failures += 1
                    if failures >= 3:
                        raise RuntimeError("no frames received; check for a disconnection or camera access problem")
                    self._stop.wait(0.05)
                    continue

                failures = 0
                frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                phase = "Camera detection failed"
                inference_start = perf_counter()
                detections = predict(frame)
                inference_ms = (perf_counter() - inference_start) * 1000
                if self._stop.is_set():
                    break
                rendered = annotate(frame, detections)
                timestamps.append(perf_counter())
                fps = None
                if len(timestamps) > 1:
                    fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
                with self._lock:
                    self._latest = CameraFrame(frame, rendered, detections, fps, inference_ms)
                self._stop.wait(max(0, interval - (perf_counter() - start)))
        except Exception as exc:
            self.error = f"{phase}: {exc}"
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception as exc:
                    self.error = self.error or f"Could not release the webcam: {exc}"
