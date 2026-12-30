from collections import deque
from threading import Event
from time import monotonic, sleep
import tkinter as tk
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from scripts import run_helmet_demo
from src import webcam
from src.helmet_detection import Detection


class MockCamera:
    def __init__(self, *, opened=True, readable=True):
        self.opened = opened
        self.readable = readable
        self.releases = 0

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.readable:
            return False, None
        return True, np.full((120, 160, 3), (11, 22, 33), dtype=np.uint8)

    def release(self):
        self.releases += 1


def wait_for(condition, pump=lambda: None):
    deadline = monotonic() + 4
    while not condition():
        assert monotonic() < deadline, "Timed out waiting for camera state"
        pump()
        sleep(0.005)


def test_opens_default_device(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(webcam.cv2, "VideoCapture", constructor)
    assert webcam.open_default_camera() is constructor.return_value
    assert constructor.call_args.args[0] == 0


def test_sequential_frames_rgb_boxes_and_measured_fps(monkeypatch):
    camera = MockCamera()
    monkeypatch.setattr(webcam, "open_default_camera", lambda: camera)
    box = Detection(0, 0.9, (20, 30, 80, 100))
    predict = Mock(return_value=[box])
    session = webcam.WebcamSession(predict, interval_ms=25)
    frames = []

    def poll():
        frame = session.take_latest()
        if frame is not None:
            frames.append(frame)

    session.start()
    try:
        wait_for(lambda: any(frame.fps is not None for frame in frames), poll)
        latest = frames[-1]
        assert latest.fps > 0
        assert latest.detections == [box]
        image = predict.call_args.args[0]
        assert image.size == latest.original.size == latest.annotated.size == (160, 120)
        assert image.getpixel((0, 0)) == (33, 22, 11)
        assert latest.annotated.getpixel((20, 75)) == (0, 125, 85)
    finally:
        session.stop()
        wait_for(lambda: not session.is_running())
    assert camera.releases == 1
    assert session.error is None


@pytest.mark.parametrize(
    "camera_options,prediction_error,expected",
    [
        ({"opened": False}, None, "unavailable, busy, or access was denied"),
        ({"readable": False}, None, "no frames received"),
        ({}, OSError("missing model"), "Camera detection failed: missing model"),
        ({}, RuntimeError("inference error"), "Camera detection failed: inference error"),
    ],
)
def test_camera_errors_release_device(monkeypatch, camera_options, prediction_error, expected):
    camera = MockCamera(**camera_options)
    monkeypatch.setattr(webcam, "open_default_camera", lambda: camera)
    session = webcam.WebcamSession(Mock(side_effect=prediction_error))
    session.start()
    wait_for(lambda: not session.is_running())
    assert expected in session.error
    assert camera.releases == 1


def test_permission_error_opening_camera(monkeypatch):
    monkeypatch.setattr(webcam, "open_default_camera", Mock(side_effect=PermissionError("denied")))
    session = webcam.WebcamSession(Mock())
    session.start()
    wait_for(lambda: not session.is_running())
    assert "Check Windows camera permissions" in session.error


def test_desktop_webcam_reuses_detector_and_closes_cleanly(monkeypatch, tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    first, second = MockCamera(), MockCamera()
    devices = deque((first, second))
    monkeypatch.setattr(webcam, "open_default_camera", devices.popleft)
    camera_entered = Event()
    unblock = Event()
    weights = tmp_path / "demo.pt"
    path = tmp_path / "still.png"
    Image.new("RGB", (150, 120), "black").save(path)
    detector = Mock()
    constructor = Mock(return_value=detector)
    monkeypatch.setattr(run_helmet_demo, "HelmetDetector", constructor)

    def predict(image, confidence, iou):
        if image.width == 160 and not camera_entered.is_set():
            camera_entered.set()
            if not unblock.wait(3):
                raise RuntimeError("Test inference was not unblocked")
        return [Detection(1, 0.8, (20, 25, 70, 90))]

    detector.predict.side_effect = predict
    app = run_helmet_demo.HelmetDemo(root, weights, camera_interval_ms=25)
    try:
        app.load_image(path)
        app.detect_button.invoke()
        assert "Without Helmet: 1" in app.status.get()
        app.start_button.invoke()
        wait_for(camera_entered.is_set, root.update)
        assert app.open_button.instate(["disabled"])
        assert app.detect_button.instate(["disabled"])
        processed_ui_events = []
        root.after(0, lambda: processed_ui_events.append(True))
        root.update()
        assert processed_ui_events and not unblock.is_set()
        app.stop_button.invoke()
        assert app.status.get().startswith("Stopping camera")
        assert first.releases == 0
        unblock.set()
        wait_for(lambda: app.camera is None, root.update)
        assert first.releases == 1 and app.detect_button.instate(["!disabled"])
        assert app.original.size == (150, 120)

        app.start_button.invoke()
        wait_for(lambda: " FPS" in app.status.get(), root.update)
        assert "Without Helmet: 1" in app.status.get()
        app.close()
        wait_for(lambda: second.releases == 1 and app.camera is None, root.update)
        constructor.assert_called_once_with(weights)
        assert not devices
    finally:
        unblock.set()
        if app.camera is not None:
            app.close()
            wait_for(lambda: app.camera is None, root.update)
        try:
            root.destroy()
        except tk.TclError:
            pass
