"""Persistent adjudication decision storage."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json

from .loader import progress_summary
from .models import DecisionRecord, VALID_DECISIONS, utc_now_iso


class DecisionValidationError(ValueError):
    """Raised when a decision record is invalid."""


class DecisionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, object] = {"version": 1, "updated_at": utc_now_iso(), "groups": {}}

    @property
    def groups(self) -> dict[str, dict[str, object]]:
        return self.data.setdefault("groups", {})  # type: ignore[return-value]

    def load(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.save()
            return
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.data.setdefault("version", 1)
        self.data.setdefault("updated_at", utc_now_iso())
        self.data.setdefault("groups", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = utc_now_iso()
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def get(self, sha256: str) -> DecisionRecord | None:
        payload = self.groups.get(sha256)
        if not payload:
            return None
        return DecisionRecord.from_dict(payload)

    def set_decision(
        self,
        sha256: str,
        decision: str,
        source_ids: tuple[str, ...],
        canonical_source: str | None = None,
        merge_sources: list[str] | None = None,
        reason: str = "",
    ) -> DecisionRecord:
        record = validate_decision(
            decision=decision,
            source_ids=source_ids,
            canonical_source=canonical_source,
            merge_sources=merge_sources or [],
            reason=reason,
        )
        self.groups[sha256] = record.to_dict()
        self.save()
        return record

    def reviewed_hashes(self) -> set[str]:
        return {sha for sha, payload in self.groups.items() if payload.get("reviewed")}

    def summary(self, groups) -> dict[str, object]:
        decisions = Counter(str(payload.get("decision")) for payload in self.groups.values() if payload.get("reviewed"))
        progress = progress_summary(groups, self.reviewed_hashes())
        return {
            **progress,
            "decision_counts": {decision: decisions[decision] for decision in VALID_DECISIONS},
        }

    def export_summary(self, groups, output_path: Path) -> None:
        summary = self.summary(groups)
        manual = []
        excluded = []
        merges = []
        for group in groups:
            decision = self.get(group.sha256)
            if not decision:
                continue
            if decision.decision == "MANUAL_RESOLUTION":
                manual.append(group.group_id)
            elif decision.decision == "EXCLUDE_GROUP":
                excluded.append(group.group_id)
            elif decision.decision == "MERGE_ANNOTATIONS":
                merges.append(group.group_id)
        lines = [
            "# Adjudication Summary",
            "",
            f"- Updated at: `{utc_now_iso()}`",
            f"- Total groups: `{summary['total']}`",
            f"- Reviewed groups: `{summary['reviewed']}`",
            f"- Unreviewed groups: `{summary['unreviewed']}`",
            f"- Class-conflict groups reviewed: `{summary['class_conflict_reviewed']} / {summary['class_conflict_total']}`",
            f"- Cross-split groups reviewed: `{summary['cross_split_reviewed']} / {summary['cross_split_total']}`",
            "",
            "## Decision Counts",
            "",
        ]
        for decision, count in summary["decision_counts"].items():
            lines.append(f"- `{decision}`: `{count}`")
        lines.extend(
            [
                "",
                "## Groups Requiring Manual Resolution",
                "",
                ", ".join(f"`{item}`" for item in manual) if manual else "None.",
                "",
                "## Excluded Groups",
                "",
                ", ".join(f"`{item}`" for item in excluded) if excluded else "None.",
                "",
                "## Merge Candidates",
                "",
                ", ".join(f"`{item}`" for item in merges) if merges else "None.",
                "",
                "Decisions have not been applied to the dataset.",
            ]
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines), encoding="utf-8")


def validate_decision(
    decision: str,
    source_ids: tuple[str, ...],
    canonical_source: str | None = None,
    merge_sources: list[str] | None = None,
    reason: str = "",
) -> DecisionRecord:
    merge_sources = merge_sources or []
    reason = reason.strip()
    source_set = set(source_ids)
    if decision not in VALID_DECISIONS:
        raise DecisionValidationError(f"invalid decision: {decision}")
    if decision == "KEEP_CANONICAL":
        if not canonical_source or canonical_source not in source_set:
            raise DecisionValidationError("KEEP_CANONICAL requires exactly one valid canonical source")
        if merge_sources:
            raise DecisionValidationError("KEEP_CANONICAL cannot include merge sources")
        if not reason:
            raise DecisionValidationError("KEEP_CANONICAL requires a reason")
    elif decision == "MERGE_ANNOTATIONS":
        if canonical_source:
            raise DecisionValidationError("MERGE_ANNOTATIONS cannot include canonical_source")
        if len(set(merge_sources)) < 2:
            raise DecisionValidationError("MERGE_ANNOTATIONS requires at least two source annotations")
        if any(source not in source_set for source in merge_sources):
            raise DecisionValidationError("MERGE_ANNOTATIONS contains an unknown source")
        if not reason:
            raise DecisionValidationError("MERGE_ANNOTATIONS requires a reason")
    elif decision in {"MANUAL_RESOLUTION", "EXCLUDE_GROUP"}:
        if canonical_source or merge_sources:
            raise DecisionValidationError(f"{decision} cannot include canonical or merge sources")
        if not reason:
            raise DecisionValidationError(f"{decision} requires a reason")
    return DecisionRecord(
        decision=decision,
        canonical_source=canonical_source,
        merge_sources=list(dict.fromkeys(merge_sources)),
        reason=reason,
        reviewed=True,
        reviewed_at=utc_now_iso(),
    )
