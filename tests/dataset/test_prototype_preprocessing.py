from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from src.dataset.prototype_preprocessing import (
    TARGET_SIZE,
    YoloBox,
    adjust_brightness,
    horizontal_flip,
    letterbox_image_and_boxes,
    normalize_pixels,
    prepare_prototype_dataset,
    read_yolo_labels,
    rotate_image_and_boxes,
    scale_image_and_boxes,
    validate_yolo_box,
)


def assert_valid_boxes(boxes: tuple[YoloBox, ...]) -> None:
    for box in boxes:
        validate_yolo_box(box)
        assert box.class_id in {0, 1}


def test_letterbox_output_dimensions_are_640() -> None:
    image = Image.new("RGB", (400, 200), "red")
    result = letterbox_image_and_boxes(image, (YoloBox(0, 0.5, 0.5, 0.5, 0.5),))

    assert result.image.size == (640, 640)
    assert_valid_boxes(result.boxes)


def test_letterbox_preserves_aspect_ratio_with_padding() -> None:
    image = Image.new("RGB", (400, 200), "red")
    result = letterbox_image_and_boxes(image, ())

    assert result.image.getpixel((320, 160)) == (255, 0, 0)
    assert result.image.getpixel((320, 159)) == (114, 114, 114)
    assert result.image.getpixel((320, 479)) == (255, 0, 0)
    assert result.image.getpixel((320, 480)) == (114, 114, 114)


def test_letterbox_transforms_bounding_box_correctly() -> None:
    image = Image.new("RGB", (400, 200), "red")
    box = YoloBox(0, 0.5, 0.5, 0.5, 0.5)
    result = letterbox_image_and_boxes(image, (box,))

    transformed = result.boxes[0]
    assert transformed.x_center == pytest.approx(0.5)
    assert transformed.y_center == pytest.approx(0.5)
    assert transformed.width == pytest.approx(0.5)
    assert transformed.height == pytest.approx(0.25)


def test_normalize_pixels_returns_float_range() -> None:
    image = Image.new("RGB", (2, 1), (128, 64, 255))
    normalized = normalize_pixels(image)

    assert normalized.dtype.name == "float32"
    assert normalized.min() >= 0
    assert normalized.max() <= 1
    assert normalized[0, 0, 2] == pytest.approx(1.0)


def test_horizontal_flip_transforms_boxes_correctly() -> None:
    image = Image.new("RGB", (640, 640), "white")
    box = YoloBox(0, 0.25, 0.5, 0.2, 0.1)
    result = horizontal_flip(image, (box,))

    assert result.boxes[0].x_center == pytest.approx(0.75)
    assert result.boxes[0].y_center == pytest.approx(0.5)
    assert result.boxes[0].width == pytest.approx(0.2)
    assert_valid_boxes(result.boxes)


def test_rotation_produces_valid_boxes() -> None:
    image = Image.new("RGB", (640, 640), "white")
    result = rotate_image_and_boxes(image, (YoloBox(1, 0.5, 0.5, 0.2, 0.2),), 8.0)

    assert len(result.boxes) == 1
    assert_valid_boxes(result.boxes)


def test_scaling_produces_valid_boxes() -> None:
    image = Image.new("RGB", (640, 640), "white")
    result = scale_image_and_boxes(image, (YoloBox(1, 0.5, 0.5, 0.2, 0.2),), 1.2)

    assert len(result.boxes) == 1
    assert_valid_boxes(result.boxes)


def test_brightness_does_not_change_boxes() -> None:
    image = Image.new("RGB", (640, 640), "white")
    boxes = (YoloBox(1, 0.5, 0.5, 0.2, 0.2),)
    result = adjust_brightness(image, boxes, 0.8)

    assert result.boxes == boxes


def test_invalid_boxes_are_rejected() -> None:
    with pytest.raises(ValueError):
        validate_yolo_box(YoloBox(0, 1.2, 0.5, 0.2, 0.2))
    with pytest.raises(ValueError):
        validate_yolo_box(YoloBox(2, 0.5, 0.5, 0.2, 0.2))


def make_cleaned_dataset(root: Path) -> None:
    dataset = root / "data" / "processed" / "helmet_detection"
    for split in ("train", "val", "test"):
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    for index in range(2):
        Image.new("RGB", (320, 240), (100 + index, 20, 30)).save(dataset / "images" / "train" / f"train{index}.png")
        (dataset / "labels" / "train" / f"train{index}.txt").write_text(
            "0 0.500000 0.500000 0.250000 0.250000\n",
            encoding="utf-8",
        )
    for split in ("val", "test"):
        Image.new("RGB", (320, 240), "blue").save(dataset / "images" / split / f"{split}0.png")
        (dataset / "labels" / split / f"{split}0.txt").write_text(
            "1 0.500000 0.500000 0.250000 0.250000\n",
            encoding="utf-8",
        )


def test_deterministic_seed_produces_reproducible_output(tmp_path: Path) -> None:
    make_cleaned_dataset(tmp_path)
    prepare_prototype_dataset(tmp_path, augment_variants=1, seed=123)
    first = (tmp_path / "data" / "processed" / "helmet_detection_prototype" / "labels" / "train" / "train0_aug01.txt").read_text(
        encoding="utf-8"
    )
    prepare_prototype_dataset(tmp_path, augment_variants=1, seed=123)
    second = (tmp_path / "data" / "processed" / "helmet_detection_prototype" / "labels" / "train" / "train0_aug01.txt").read_text(
        encoding="utf-8"
    )

    assert first == second


def test_validation_and_test_images_are_not_augmented(tmp_path: Path) -> None:
    make_cleaned_dataset(tmp_path)
    summary = prepare_prototype_dataset(tmp_path, augment_variants=2, seed=123)
    output = tmp_path / "data" / "processed" / "helmet_detection_prototype"

    assert summary.output_images["train"] == 6
    assert summary.output_images["val"] == 1
    assert summary.output_images["test"] == 1
    assert not list((output / "images" / "val").glob("*_aug*.png"))
    assert not list((output / "images" / "test").glob("*_aug*.png"))


def test_every_output_image_has_matching_label_and_labels_are_valid(tmp_path: Path) -> None:
    make_cleaned_dataset(tmp_path)
    prepare_prototype_dataset(tmp_path, augment_variants=1, seed=123)
    output = tmp_path / "data" / "processed" / "helmet_detection_prototype"

    for split in ("train", "val", "test"):
        images = sorted((output / "images" / split).glob("*.png"))
        labels = sorted((output / "labels" / split).glob("*.txt"))
        assert {path.stem for path in images} == {path.stem for path in labels}
        for image_path in images:
            assert Image.open(image_path).size == (TARGET_SIZE, TARGET_SIZE)
            boxes = read_yolo_labels(output / "labels" / split / f"{image_path.stem}.txt")
            assert_valid_boxes(boxes)


