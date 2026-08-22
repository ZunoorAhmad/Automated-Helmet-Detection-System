"""Pascal VOC XML parsing for helmet detection annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class BoundingBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)


@dataclass(frozen=True)
class VocObject:
    class_name: str
    bbox: BoundingBox
    index: int


@dataclass(frozen=True)
class VocAnnotation:
    xml_path: Path
    image_filename: str
    width: int
    height: int
    depth: int | None
    objects: tuple[VocObject, ...]

    @property
    def stem(self) -> str:
        return self.xml_path.stem


def _required_text(parent: ET.Element, path: str, source: Path) -> str:
    value = parent.findtext(path)
    if value is None or value.strip() == "":
        raise ValueError(f"{source}: missing required XML field '{path}'")
    return value.strip()


def parse_voc_xml(path: Path) -> VocAnnotation:
    """Parse one Pascal VOC annotation file."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{path}: invalid XML: {exc}") from exc

    if root.tag != "annotation":
        raise ValueError(f"{path}: expected root tag 'annotation', got '{root.tag}'")

    image_filename = _required_text(root, "filename", path)
    width = int(float(_required_text(root, "size/width", path)))
    height = int(float(_required_text(root, "size/height", path)))
    depth_text = root.findtext("size/depth")
    depth = int(float(depth_text.strip())) if depth_text and depth_text.strip() else None

    objects: list[VocObject] = []
    for index, obj in enumerate(root.findall("object"), start=1):
        class_name = _required_text(obj, "name", path)
        bbox = BoundingBox(
            xmin=float(_required_text(obj, "bndbox/xmin", path)),
            ymin=float(_required_text(obj, "bndbox/ymin", path)),
            xmax=float(_required_text(obj, "bndbox/xmax", path)),
            ymax=float(_required_text(obj, "bndbox/ymax", path)),
        )
        objects.append(VocObject(class_name=class_name, bbox=bbox, index=index))

    return VocAnnotation(
        xml_path=path,
        image_filename=image_filename,
        width=width,
        height=height,
        depth=depth,
        objects=tuple(objects),
    )
