"""Dataset validation and verified cleaning rules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .voc import BoundingBox, VocAnnotation, VocObject


CLASS_MAPPING: dict[str, int] = {
    "With Helmet": 0,
    "Without Helmet": 1,
}

EXCLUDED_EMPTY_STEMS: frozenset[str] = frozenset(
    {"BikesHelmets35", "BikesHelmets459", "BikesHelmets735"}
)

# Exact verified corrupt boxes from the forensic and visual audits.
KNOWN_CORRUPTED_BOXES: frozenset[tuple[str, int, str, tuple[float, float, float, float]]] = frozenset(
    {
        ("BikesHelmets103", 1, "Without Helmet", (149282.0, 10520.0, 177697.0, 32350.0)),
        ("BikesHelmets140", 1, "Without Helmet", (192641.0, 2403.0, 245507.0, 42720.0)),
        ("BikesHelmets205", 1, "With Helmet", (112047.0, 2028.0, 155142.0, 27040.0)),
        ("BikesHelmets279", 1, "With Helmet", (57200.0, 2400.0, 98400.0, 42400.0)),
        ("BikesHelmets326", 1, "With Helmet", (34200.0, 3200.0, 60000.0, 42000.0)),
        ("BikesHelmets343", 1, "With Helmet", (249264.0, 26093.0, 296552.0, 54876.0)),
        ("BikesHelmets441", 1, "Without Helmet", (112000.0, 3000.0, 136400.0, 21900.0)),
        ("BikesHelmets444", 1, "Without Helmet", (52000.0, 1272.0, 67600.0, 13992.0)),
        ("BikesHelmets530", 1, "With Helmet", (104918.0, 4272.0, 145764.0, 35244.0)),
        ("BikesHelmets616", 3, "With Helmet", (214800.0, 50400.0, 235200.0, 68600.0)),
        ("BikesHelmets671", 2, "Without Helmet", (334800.0, 54000.0, 355600.0, 66480.0)),
        ("BikesHelmets706", 2, "Without Helmet", (139600.0, 15000.0, 164000.0, 34500.0)),
        ("BikesHelmets75", 1, "With Helmet", (172000.0, 70800.0, 204800.0, 103500.0)),
        ("BikesHelmets75", 2, "With Helmet", (287600.0, 72900.0, 321200.0, 102000.0)),
        ("BikesHelmets75", 3, "With Helmet", (164800.0, 71400.0, 208400.0, 106800.0)),
        ("BikesHelmets764", 1, "With Helmet", (71600.0, 20000.0, 103600.0, 52800.0)),
        ("BikesHelmets80", 1, "Without Helmet", (155600.0, 896.0, 184000.0, 19488.0)),
    }
)


@dataclass(frozen=True)
class CleanedObject:
    class_name: str
    class_id: int
    bbox: BoundingBox
    source_index: int
    repaired: bool = False
    original_bbox: BoundingBox | None = None


@dataclass(frozen=True)
class CleanedAnnotation:
    stem: str
    xml_path: Path
    image_path: Path
    image_filename: str
    width: int
    height: int
    objects: tuple[CleanedObject, ...]


def validate_class_name(class_name: str) -> None:
    if class_name not in CLASS_MAPPING:
        valid = ", ".join(CLASS_MAPPING)
        raise ValueError(f"unexpected class '{class_name}', expected one of: {valid}")


def validate_box(box: BoundingBox, image_width: int, image_height: int) -> list[str]:
    errors: list[str] = []
    if box.xmin < 0:
        errors.append("xmin < 0")
    if box.ymin < 0:
        errors.append("ymin < 0")
    if box.xmax > image_width:
        errors.append("xmax > image_width")
    if box.ymax > image_height:
        errors.append("ymax > image_height")
    if box.xmin >= box.xmax:
        errors.append("xmin >= xmax")
    if box.ymin >= box.ymax:
        errors.append("ymin >= ymax")
    return errors


def is_known_corrupt(annotation: VocAnnotation, obj: VocObject) -> bool:
    return (
        annotation.stem,
        obj.index,
        obj.class_name,
        obj.bbox.as_tuple(),
    ) in KNOWN_CORRUPTED_BOXES


def repair_known_corrupt_box(box: BoundingBox) -> BoundingBox:
    return BoundingBox(
        xmin=box.xmin / 1000.0,
        ymin=box.ymin / 1000.0,
        xmax=box.xmax / 1000.0,
        ymax=box.ymax / 1000.0,
    )


def clean_annotation(annotation: VocAnnotation, image_path: Path) -> CleanedAnnotation | None:
    """Apply the approved cleaning rules to one annotation.

    Returns None only for the three verified unreliable empty samples.
    """
    if not annotation.objects:
        if annotation.stem in EXCLUDED_EMPTY_STEMS:
            return None
        raise ValueError(f"{annotation.xml_path}: empty annotation is not in exclusion list")

    cleaned: list[CleanedObject] = []
    for obj in annotation.objects:
        validate_class_name(obj.class_name)
        box = obj.bbox
        repaired = False
        original_box: BoundingBox | None = None
        errors = validate_box(box, annotation.width, annotation.height)
        if errors:
            if not is_known_corrupt(annotation, obj):
                joined = "; ".join(errors)
                raise ValueError(
                    f"{annotation.xml_path}: unexpected invalid box at object {obj.index}: {joined}"
                )
            original_box = box
            box = repair_known_corrupt_box(box)
            repaired = True
            errors = validate_box(box, annotation.width, annotation.height)
            if errors:
                joined = "; ".join(errors)
                raise ValueError(
                    f"{annotation.xml_path}: repaired box still invalid at object {obj.index}: {joined}"
                )

        cleaned.append(
            CleanedObject(
                class_name=obj.class_name,
                class_id=CLASS_MAPPING[obj.class_name],
                bbox=box,
                source_index=obj.index,
                repaired=repaired,
                original_bbox=original_box,
            )
        )

    return CleanedAnnotation(
        stem=annotation.stem,
        xml_path=annotation.xml_path,
        image_path=image_path,
        image_filename=annotation.image_filename,
        width=annotation.width,
        height=annotation.height,
        objects=tuple(cleaned),
    )
