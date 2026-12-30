"""Manual, unlabeled webcam collection; independent of detection and training."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import uuid

import cv2

from src.webcam import open_default_camera

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/webcam_adaptation"

def utc_now():
    return datetime.now(timezone.utc).isoformat()

class CaptureSession:
    def __init__(self, root=DEFAULT_OUTPUT, session_id=None, notes=""):
        self.root = Path(root).resolve()
        self.session_id = session_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.session_id):
            raise ValueError("Session ID must contain only letters, digits, underscore or hyphen")
        self.known = set()
        for manifest in (self.root / "raw_captures").glob("*/manifest.jsonl"):
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.known.add(json.loads(line)["pixel_sha256"])
        self.directory = self.root / "raw_captures" / self.session_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.manifest = self.directory / "manifest.jsonl"
        (self.directory / "session.json").write_text(json.dumps({
            "session_id":self.session_id, "started_at_utc":utc_now(), "notes":notes,
            "annotation_status":"unreviewed", "capture":"camera-delivered BGR pixels saved as lossless PNG; no resize/crop/overlay",
        }, indent=2), encoding="utf-8")
        self.last_saved = float("-inf")
        self.last_capture_key = float("-inf")

    def capture_key(self, frame, now=None):
        now = time.monotonic() if now is None else now
        quiet = now - self.last_capture_key >= .4
        self.last_capture_key = now
        if not quiet or now - self.last_saved < 1.5:
            return None, "Capture ignored: release the key and wait 1.5 seconds between saves"
        if frame is None or frame.size == 0:
            raise ValueError("No camera frame")
        digest = sha256(str((frame.shape, str(frame.dtype))).encode() + frame.tobytes()).hexdigest()
        if digest in self.known:
            return None, "Identical pixels already captured; change pose or scene"
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        payload = encoded.tobytes()
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:8] + ".png"
        path = self.directory / name
        record = {"session_id":self.session_id,"captured_at_utc":utc_now(),
                  "image":path.relative_to(self.root).as_posix(),"width":int(frame.shape[1]),"height":int(frame.shape[0]),
                  "pixel_sha256":digest,"file_sha256":sha256(payload).hexdigest(),
                  "annotation_status":"unreviewed","labels":None}
        with path.open("xb") as output:
            output.write(payload)
        try:
            with self.manifest.open("a",encoding="utf-8") as output:
                output.write(json.dumps(record) + "\n")
                output.flush()
        except Exception:
            path.unlink()  # Only this newly created file, never existing captures.
            raise
        self.known.add(digest)
        self.last_saved = now
        return record, f"Saved {path}"

def run(check_camera=False, notes="", session_id=None, root=DEFAULT_OUTPUT):
    camera = None
    window = "Webcam collection - SPACE/C capture, Q/ESC quit"
    try:
        camera = open_default_camera()
        if not camera.isOpened():
            raise RuntimeError("Webcam unavailable/busy/permission denied. Stop camera in browser/desktop apps first.")
        ok, frame = camera.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("Webcam opened but no image arrived")
        if check_camera:
            print(json.dumps({"camera_available":True,"width":int(frame.shape[1]),"height":int(frame.shape[0]),"saved_images":0}))
            return
        session = CaptureSession(root, session_id, notes)
        print("SPACE or C: save original camera frame. Q or ESC: quit. No labels are generated.")
        print(f"Session: {session.directory}")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            cv2.imshow(window, frame)  # Preview scaling never changes saved pixels.
            key = cv2.waitKey(10) & 0xff
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (32, ord("c"), ord("C")):
                _, message = session.capture_key(frame)
                print(message, flush=True)
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("Camera disconnected or frame read failed; existing captures preserved")
    finally:
        if camera is not None:
            camera.release()
        if not check_camera:
            cv2.destroyAllWindows()
