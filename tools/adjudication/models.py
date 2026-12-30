"""Data models for duplicate annotation adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


DecisionType = Literal[
    "KEEP_CANONICAL",
    "MERGE_ANNOTATIONS",
    "MANUAL_RESOLUTION",
    "EXCLUDE_GROUP",
]

VALID_DECISIONS: tuple[str, ...] = (
    "KEEP_CANONICAL",
    "MERGE_ANNOTATIONS",
    "MANUAL_RESOLUTION",
    "EXCLUDE_GROUP",
)


@dataclass(frozen=True)
class Box:
    class_id: int
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class AnnotationSource:
    filename: str
    split: str
    label_file: str
    image_path: Path
    label_path: Path
    image_width: int
    image_height: int
    file_size: int
    object_count: int
    with_helmet_count: int
    without_helmet_count: int
    boxes: tuple[Box, ...]

    @property
    def source_id(self) -> str:
        return self.filename


@dataclass(frozen=True)
class DuplicateGroup:
    group_id: str
    sha256: str
    classification: str
    class_conflict: bool
    cross_split: bool
    recommendation: str
    reason: str
    creation_strategy: str
    difference_appearance: tuple[str, ...]
    iou_severity: str
    metrics: dict[str, object]
    sources: tuple[AnnotationSource, ...]
    raw: dict[str, object] = field(repr=False)

    @property
    def splits(self) -> tuple[str, ...]:
        order = {"train": 0, "val": 1, "test": 2}
        return tuple(sorted({source.split for source in self.sources}, key=lambda item: order.get(item, 99)))

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(source.source_id for source in self.sources)


@dataclass
class DecisionRecord:
    decision: str
    canonical_source: str | None
    merge_sources: list[str]
    reason: str
    reviewed: bool = True
    reviewed_at: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision,
            "canonical_source": self.canonical_source,
            "merge_sources": list(self.merge_sources),
            "reason": self.reason,
            "reviewed": self.reviewed,
            "reviewed_at": self.reviewed_at or utc_now_iso(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "DecisionRecord":
        return cls(
            decision=str(payload.get("decision", "")),
            canonical_source=payload.get("canonical_source") if payload.get("canonical_source") else None,
            merge_sources=[str(item) for item in payload.get("merge_sources", [])],
            reason=str(payload.get("reason", "")),
            reviewed=bool(payload.get("reviewed", True)),
            reviewed_at=payload.get("reviewed_at") if payload.get("reviewed_at") else None,
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
