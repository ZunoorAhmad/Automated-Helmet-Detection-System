from pathlib import Path

from PIL import Image, ImageChops
import pytest

from src.helmet_detection import Detection, HelmetDetector, annotate, open_image


def test_image_loading_and_annotation(tmp_path: Path) -> None:
    path = tmp_path / "input.png"
    Image.new("L", (240, 160), 100).save(path)
    image = open_image(path)
    assert image.mode == "RGB"
    assert annotate(image, []).tobytes() == image.tobytes()
    output = annotate(image, [Detection(0, 0.85, (32, 36, 96, 120))])
    assert output.size == image.size
    assert output.getpixel((32, 80)) == (0, 125, 85)
    assert ImageChops.difference(image, output).getbbox()
    assert image.getpixel((32, 80)) == (100, 100, 100)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_rejects_invalid_image(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "invalid.png"
    path.write_bytes(content)
    with pytest.raises(OSError):
        open_image(path)


def test_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Trained weights missing"):
        HelmetDetector(tmp_path / "missing.pt")


def test_checkpoint_resolution_and_hash_guard(tmp_path, monkeypatch):
    from src import helmet_detection as module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HELMET_WEIGHTS", "models/custom.pt")
    assert module.resolve_checkpoint() == module.ROOT / "models/custom.pt"
    assert module.resolve_checkpoint(module.FINAL_CHECKPOINT) == module.FINAL_CHECKPOINT
    forged = tmp_path / "best.pt"
    forged.write_bytes(b"incorrect weights")
    monkeypatch.setattr(module, "FINAL_CHECKPOINT", forged)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        HelmetDetector(forged)
