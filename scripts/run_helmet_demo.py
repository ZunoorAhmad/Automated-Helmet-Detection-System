"""Open the local image and webcam helmet detection demo."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helmet_detection import Detection, HelmetDetector, annotate, open_image, resolve_checkpoint
from src.webcam import WebcamSession


def detection_summary(detections: list[Detection]) -> str:
    counts = Counter(item.class_id for item in detections)
    summary = f"Total: {len(detections)}   |   With Helmet: {counts[0]}   |   Without Helmet: {counts[1]}"
    return summary if detections else f"No objects detected. {summary}"


class HelmetDemo(ttk.Frame):
    def __init__(self, root: tk.Tk, weights: Path, camera_interval_ms: int = 100) -> None:
        super().__init__(root, padding=14)
        self.pack(fill="both", expand=True)
        self.weights = weights
        self.detector = None
        self.original = None
        self.previews = {}
        self.camera = None
        self.camera_interval_ms = camera_interval_ms
        self.stopping_camera = False
        self.closing = False
        root.protocol("WM_DELETE_WINDOW", self.close)

        controls = ttk.Frame(self)
        controls.pack(fill="x")
        self.open_button = ttk.Button(controls, text="Open Image", command=self.choose_image)
        self.open_button.pack(side="left", padx=(0, 8))
        self.detect_button = ttk.Button(controls, text="Detect Helmets", command=self.detect, state="disabled")
        self.detect_button.pack(side="left", padx=(0, 16))
        self.start_button = ttk.Button(controls, text="Start Camera", command=self.start_camera)
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(controls, text="Stop Camera", command=self.stop_camera, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 16))
        self.confidence = tk.StringVar(value="0.25")
        self.iou = tk.StringVar(value="0.45")
        self.threshold_entries = []
        for name, value in (("Confidence", self.confidence), ("IoU", self.iou)):
            ttk.Label(controls, text=name).pack(side="left")
            entry = ttk.Entry(controls, textvariable=value, width=6)
            entry.pack(side="left", padx=(4, 12))
            self.threshold_entries.append(entry)

        panels = ttk.Frame(self)
        panels.pack(fill="both", expand=True, pady=12)
        panels.columnconfigure((0, 1), weight=1, uniform="previews")
        panels.rowconfigure(0, weight=1)
        self.panels = {}
        self.panel_frames = {}
        for column, (key, title) in enumerate((("original", "Original image"), ("result", "Helmet detections"))):
            panel = ttk.LabelFrame(panels, text=title, padding=8)
            panel.grid(row=0, column=column, padx=4, sticky="nsew")
            label = ttk.Label(panel, anchor="center")
            label.pack(fill="both", expand=True)
            self.panels[key] = label
            self.panel_frames[key] = panel

        self.status = tk.StringVar(value="Open a PNG, JPEG, WebP or BMP image.")
        ttk.Label(self, textvariable=self.status, wraplength=880).pack(anchor="w")
        if not weights.is_file():
            self.status.set(f"Trained weights missing: {weights}. Supply the selected checkpoint or use --weights.")

    def show(self, panel: str, image: Image.Image) -> None:
        preview = image.copy()
        preview.thumbnail((440, 440), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(preview)
        self.previews[panel] = photo
        self.panels[panel].configure(image=photo)

    def choose_image(self) -> None:
        if self.camera is not None:
            return
        path = filedialog.askopenfilename(
            parent=self, filetypes=[("Supported images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*")]
        )
        if path:
            self.load_image(Path(path))

    def load_image(self, path: Path) -> None:
        if self.camera is not None:
            return
        self.original = None
        self.detect_button.configure(state="disabled")
        self.clear_previews()
        try:
            self.original = open_image(path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.status.set(f"Could not open image: {exc}")
            return
        self.show("original", self.original)
        self.detect_button.configure(state="normal")
        self.status.set(f"Loaded {path.name}. Select Detect Helmets to run the model.")

    def clear_previews(self) -> None:
        for panel in self.panels.values():
            panel.configure(image="")
        self.previews.clear()

    def thresholds(self) -> tuple[float, float]:
        try:
            confidence, iou = float(self.confidence.get()), float(self.iou.get())
        except ValueError:
            raise ValueError("Confidence and IoU must be numbers from 0 (exclusive) to 1.") from None
        if not (0 < confidence <= 1 and 0 < iou <= 1):
            raise ValueError("Confidence and IoU must be greater than 0 and at most 1.")
        return confidence, iou

    def predict(self, image: Image.Image, confidence: float, iou: float) -> list[Detection]:
        if self.detector is None:
            self.detector = HelmetDetector(self.weights)
        return self.detector.predict(image, confidence, iou)

    def detect(self) -> None:
        if self.original is None or self.camera is not None:
            return
        self.panels["result"].configure(image="")
        self.status.set("Running helmet detection…")
        self.update_idletasks()
        try:
            detections = self.predict(self.original, *self.thresholds())
            self.show("result", annotate(self.original, detections))
        except Exception as exc:
            self.status.set(f"Detection failed: {exc}")
            return
        self.status.set(detection_summary(detections))

    def start_camera(self) -> None:
        if self.camera is not None:
            return
        try:
            confidence, iou = self.thresholds()
        except ValueError as exc:
            self.status.set(str(exc))
            return

        predict = partial(self.predict, confidence=confidence, iou=iou)
        self.camera = WebcamSession(predict, self.camera_interval_ms)
        try:
            self.camera.start()
        except RuntimeError as exc:
            self.camera = None
            self.status.set(f"Could not start camera: {exc}")
            return
        self.clear_previews()
        self.panel_frames["original"].configure(text="Live camera")
        for control in (self.open_button, self.detect_button, self.start_button, *self.threshold_entries):
            control.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("Starting camera and loading the detector…")
        self.after(30, self.poll_camera)

    def poll_camera(self) -> None:
        session = self.camera
        if session.is_running():
            frame = session.take_latest()
            if frame is not None and not self.stopping_camera:
                self.show("original", frame.original)
                self.show("result", frame.annotated)
                fps = "measuring…" if frame.fps is None else f"{frame.fps:.1f} FPS"
                latency = "" if frame.inference_ms is None else f"   |   Inference: {frame.inference_ms:.1f} ms"
                self.status.set(f"{detection_summary(frame.detections)}   |   Processing: {fps}{latency}")
            self.after(30, self.poll_camera)
            return

        self.camera = None
        self.stopping_camera = False
        if self.closing:
            self.master.destroy()
            return
        self.clear_previews()
        self.panel_frames["original"].configure(text="Original image")
        for control in (self.open_button, self.start_button, *self.threshold_entries):
            control.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self.original is not None:
            self.show("original", self.original)
            self.detect_button.configure(state="normal")
        self.status.set(session.error or "Camera stopped. Open an image or start the camera again.")

    def stop_camera(self) -> None:
        if self.camera is not None:
            self.stopping_camera = True
            self.camera.stop()
            self.stop_button.configure(state="disabled")
            self.status.set("Stopping camera…")

    def close(self) -> None:
        self.closing = True
        if self.camera is None:
            self.master.destroy()
        else:
            self.stop_camera()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=resolve_checkpoint())
    parser.add_argument("--camera-interval-ms", type=int, default=100, help="Minimum time between webcam frames.")
    args = parser.parse_args()
    if args.camera_interval_ms < 0:
        parser.error("--camera-interval-ms must be zero or greater")
    root = tk.Tk()
    root.title("Automated Helmet Detection")
    root.geometry("980x570")
    root.minsize(960, 550)
    HelmetDemo(root, resolve_checkpoint(args.weights), args.camera_interval_ms)
    root.mainloop()


if __name__ == "__main__":
    main()
