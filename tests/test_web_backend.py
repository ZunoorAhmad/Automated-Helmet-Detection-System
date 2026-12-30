from base64 import b64decode
from io import BytesIO
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend import main
from backend.detection import MAX_UPLOAD_BYTES
from src.helmet_detection import Detection


def png():
    output = BytesIO()
    Image.new("RGB", (96, 64)).save(output, "PNG")
    return output.getvalue()


@pytest.fixture
def service(monkeypatch):
    detector = Mock()
    detector.predict.return_value = [
        Detection(0, 0.89, (4, 6, 36, 40)), Detection(1, 0.61, (43, 5, 80, 44)),
    ]
    factory = Mock(return_value=detector)
    monkeypatch.setattr(main, "HelmetDetector", factory)
    with TestClient(main.app) as client:
        yield client, detector
        factory.assert_called_once_with(main.CHECKPOINT)


def test_api_loads_once_and_serves_metadata_and_sequential_requests(service):
    client, detector = service
    health = client.get("/api/health").json()
    metadata = client.get("/api/model/info").json()
    assert health["model_loaded"] and health["model"] == metadata["architecture"]
    assert health["classes"] == metadata["classes"] == {"0": "With Helmet", "1": "Without Helmet"}
    assert metadata["training"]["epochs"] == 40
    assert metadata["architecture"] == "Ultralytics YOLOv8s"
    assert metadata["checkpoint_sha256"] == "735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd"
    for mode in ("image", "frame", "image"):
        response = client.post(f"/api/detect/{mode}", files={"file": ("demo.png", png(), "image/png")})
        assert response.status_code == 200
        result = response.json()
        assert (result["total"], result["with_helmet"], result["without_helmet"]) == (2, 1, 1)
        assert result["detections"][1] == {
            "class_id": 1, "class_name": "Without Helmet", "confidence": 0.61, "box": [43, 5, 80, 44],
        }
        assert result["detections"][0]["class_name"] == "With Helmet"
        assert result["processing_ms"] >= 0
        with Image.open(BytesIO(b64decode(result["annotated_image"].split(",", 1)[1]))) as annotated:
            assert annotated.format == "JPEG"
            assert annotated.size == (result["width"], result["height"]) == (96, 64)
    assert detector.predict.call_count == 3


@pytest.mark.parametrize(("payload", "mime", "status"), [
    (b"", "image/png", 400),
    (b"garbage", "image/png", 422),
    (b"text", "text/plain", 415),
    (png(), "image/jpeg", 422),
    (b"x" * (MAX_UPLOAD_BYTES + 1), "image/png", 413),
    (b"x" * (MAX_UPLOAD_BYTES + 65537), "image/png", 413),
])
def test_bad_requests_do_not_infer(service, payload, mime, status):
    client, detector = service
    response = client.post("/api/detect/image", files={"file": ("sample", payload, mime)})
    assert response.status_code == status
    assert response.json()["detail"]
    detector.predict.assert_not_called()


def test_chunked_body_limit(service):
    client, detector = service

    def body():
        yield b"--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.png\"\r\n"
        yield b"Content-Type: image/png\r\n\r\n"
        for _ in range(9):
            yield b"x" * (1024 * 1024)
        yield b"\r\n--test--\r\n"

    response = client.post("/api/detect/frame", content=body(), headers={"content-type": "multipart/form-data; boundary=test"})
    assert response.status_code == 413, response.text
    detector.predict.assert_not_called()


def test_error_and_busy_recovery_then_empty_detections(service):
    client, detector = service
    files = {"file": ("demo.png", png(), "image/png")}
    with main.app.state.detector.lock:
        assert client.post("/api/detect/frame", files=files).status_code == 429
    detector.predict.side_effect = RuntimeError("internal exception")
    response = client.post("/api/detect/image", files=files)
    assert response.status_code == 500
    assert "internal exception" not in response.text
    detector.predict.side_effect = None
    detector.predict.return_value = []
    result = client.post("/api/detect/image", files=files).json()
    assert result["detections"] == []
    assert result["total"] == result["with_helmet"] == result["without_helmet"] == 0


def test_local_cors(service):
    client, _ = service
    headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    allowed = client.options("/api/detect/image", headers=headers)
    assert allowed.headers["access-control-allow-origin"] == headers["Origin"]
    assert client.options("/api/detect/image", headers={**headers, "Origin": "https://example.org"}).status_code == 400


@pytest.mark.skipif(not main.CHECKPOINT.is_file(), reason="Local trained checkpoint is required")
def test_real_checkpoint_image_and_frame():
    sample = main.ROOT / "data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png"
    if not sample.is_file():
        pytest.skip("Local validation image is required")
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["model_loaded"]
        for mode in ("image", "frame"):
            response = client.post(f"/api/detect/{mode}", files={"file": (sample.name, sample.read_bytes(), "image/png")})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["with_helmet"] >= 1 and result["without_helmet"] >= 1
            assert result["total"] == len(result["detections"])
            for item in result["detections"]:
                x1, y1, x2, y2 = item["box"]
                assert 0 <= item["confidence"] <= 1
                assert 0 <= x1 < x2 <= result["width"]
                assert 0 <= y1 < y2 <= result["height"]
