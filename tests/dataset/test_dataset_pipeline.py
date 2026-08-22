from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from src.dataset.conversion import format_yolo_label, voc_box_to_yolo
from src.dataset.preparation import PreparationSummary, _find_pairs, deterministic_split
from src.dataset.validation import CLASS_MAPPING, clean_annotation, validate_box
from src.dataset.voc import BoundingBox, parse_voc_xml


def write_voc_xml(
    path: Path,
    image: str = "sample.png",
    width: int = 400,
    height: int = 300,
    objects: list[tuple[str, tuple[float, float, float, float]]] | None = None,
) -> None:
    object_xml = ""
    for class_name, (xmin, ymin, xmax, ymax) in objects or []:
        object_xml += f"""
    <object>
        <name>{class_name}</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <occluded>0</occluded>
        <difficult>0</difficult>
        <bndbox>
            <xmin>{xmin}</xmin>
            <ymin>{ymin}</ymin>
            <xmax>{xmax}</xmax>
            <ymax>{ymax}</ymax>
        </bndbox>
    </object>"""
    path.write_text(
        f"""
<annotation>
    <folder>images</folder>
    <filename>{image}</filename>
    <size>
        <width>{width}</width>
        <height>{height}</height>
        <depth>3</depth>
    </size>
    <segmented>0</segmented>{object_xml}
</annotation>""",
        encoding="utf-8",
    )


def test_pascal_voc_xml_parsing(tmp_path: Path) -> None:
    xml_path = tmp_path / "sample.xml"
    write_voc_xml(xml_path, objects=[("With Helmet", (10, 20, 50, 80))])

    parsed = parse_voc_xml(xml_path)

    assert parsed.image_filename == "sample.png"
    assert parsed.width == 400
    assert parsed.height == 300
    assert parsed.objects[0].class_name == "With Helmet"
    assert parsed.objects[0].bbox.as_tuple() == (10.0, 20.0, 50.0, 80.0)


def test_class_mapping_is_final_project_mapping() -> None:
    assert CLASS_MAPPING == {"With Helmet": 0, "Without Helmet": 1}


def test_known_divide_by_1000_repair(tmp_path: Path) -> None:
    xml_path = tmp_path / "BikesHelmets103.xml"
    image_path = tmp_path / "BikesHelmets103.png"
    image_path.write_bytes(b"not used")
    write_voc_xml(
        xml_path,
        image="BikesHelmets103.png",
        width=400,
        height=263,
        objects=[("Without Helmet", (149282, 10520, 177697, 32350))],
    )

    cleaned = clean_annotation(parse_voc_xml(xml_path), image_path)

    assert cleaned is not None
    obj = cleaned.objects[0]
    assert obj.repaired is True
    assert obj.bbox.as_tuple() == pytest.approx((149.282, 10.52, 177.697, 32.35))
    assert validate_box(obj.bbox, cleaned.width, cleaned.height) == []


def test_unexpected_invalid_box_fails(tmp_path: Path) -> None:
    xml_path = tmp_path / "sample.xml"
    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"not used")
    write_voc_xml(xml_path, objects=[("With Helmet", (1, 2, 10000, 20))])

    with pytest.raises(ValueError, match="unexpected invalid box"):
        clean_annotation(parse_voc_xml(xml_path), image_path)


def test_yolo_normalization_and_formatting() -> None:
    box = BoundingBox(100, 50, 300, 150)
    yolo = voc_box_to_yolo(box, image_width=400, image_height=200)

    assert yolo == pytest.approx((0.5, 0.5, 0.5, 0.5))
    assert format_yolo_label(1, yolo) == "1 0.500000 0.500000 0.500000 0.500000"


def test_empty_annotation_exclusion(tmp_path: Path) -> None:
    xml_path = tmp_path / "BikesHelmets35.xml"
    image_path = tmp_path / "BikesHelmets35.png"
    image_path.write_bytes(b"not used")
    write_voc_xml(xml_path, image="BikesHelmets35.png", objects=[])

    assert clean_annotation(parse_voc_xml(xml_path), image_path) is None


def test_unexpected_empty_annotation_fails(tmp_path: Path) -> None:
    xml_path = tmp_path / "unexpected.xml"
    image_path = tmp_path / "unexpected.png"
    image_path.write_bytes(b"not used")
    write_voc_xml(xml_path, image="unexpected.png", objects=[])

    with pytest.raises(ValueError, match="empty annotation is not in exclusion list"):
        clean_annotation(parse_voc_xml(xml_path), image_path)


def test_image_xml_pairing(tmp_path: Path) -> None:
    extract_dir = tmp_path / "extract"
    (extract_dir / "annotations").mkdir(parents=True)
    (extract_dir / "images").mkdir()
    write_voc_xml(extract_dir / "annotations" / "a.xml", image="a.png")
    (extract_dir / "images" / "a.png").write_bytes(b"not used")

    summary = PreparationSummary()
    pairs = _find_pairs(extract_dir, summary)

    assert pairs == [(extract_dir / "annotations" / "a.xml", extract_dir / "images" / "a.png")]
    assert summary.original_annotation_count == 1
    assert summary.original_image_count == 1


def test_image_xml_pairing_reports_missing(tmp_path: Path) -> None:
    extract_dir = tmp_path / "extract"
    (extract_dir / "annotations").mkdir(parents=True)
    (extract_dir / "images").mkdir()
    write_voc_xml(extract_dir / "annotations" / "a.xml", image="a.png")

    summary = PreparationSummary()
    with pytest.raises(ValueError, match="missing image/XML pairs"):
        _find_pairs(extract_dir, summary)
    assert summary.missing_pairs == ["annotation without image: a"]


def test_deterministic_split(tmp_path: Path) -> None:
    annotations = []
    for index in range(10):
        xml_path = tmp_path / f"sample{index}.xml"
        image_path = tmp_path / f"sample{index}.png"
        write_voc_xml(xml_path, image=image_path.name, objects=[("With Helmet", (1, 1, 10, 10))])
        image_path.write_bytes(b"not used")
        cleaned = clean_annotation(parse_voc_xml(xml_path), image_path)
        assert cleaned is not None
        annotations.append(cleaned)

    first = deterministic_split(annotations, seed=123)
    second = deterministic_split(annotations, seed=123)

    assert {key: [item.stem for item in value] for key, value in first.items()} == {
        key: [item.stem for item in value] for key, value in second.items()
    }
    assert {key: len(value) for key, value in first.items()} == {"train": 7, "val": 2, "test": 1}


def test_generated_label_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="normalized"):
        format_yolo_label(0, (1.2, 0.5, 0.1, 0.1))
    with pytest.raises(ValueError, match="invalid class id"):
        format_yolo_label(2, (0.5, 0.5, 0.1, 0.1))
