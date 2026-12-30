from __future__ import annotations

from pathlib import Path

import pytest

from tools.adjudication.storage import DecisionStore, DecisionValidationError, validate_decision


SOURCES = ("a.png", "b.png", "c.png")


def test_creating_empty_decisions_file(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "adjudication_decisions.json")
    store.load()

    assert store.path.exists()
    assert store.data["version"] == 1
    assert store.groups == {}


def test_save_valid_keep_canonical(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision("hash1", "KEEP_CANONICAL", SOURCES, canonical_source="a.png", reason="B is loose.")

    loaded = DecisionStore(tmp_path / "decisions.json")
    loaded.load()
    record = loaded.get("hash1")
    assert record is not None
    assert record.decision == "KEEP_CANONICAL"
    assert record.canonical_source == "a.png"


def test_save_valid_merge_annotations(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision(
        "hash1",
        "MERGE_ANNOTATIONS",
        SOURCES,
        merge_sources=["a.png", "b.png"],
        reason="Sources are complementary.",
    )

    assert store.get("hash1").merge_sources == ["a.png", "b.png"]


def test_save_valid_manual_resolution(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision("hash1", "MANUAL_RESOLUTION", SOURCES, reason="Class conflict.")

    assert store.get("hash1").decision == "MANUAL_RESOLUTION"


def test_save_valid_exclude_group(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision("hash1", "EXCLUDE_GROUP", SOURCES, reason="Irreconcilable.")

    assert store.get("hash1").decision == "EXCLUDE_GROUP"


@pytest.mark.parametrize(
    "decision, canonical, merges, reason",
    [
        ("KEEP_CANONICAL", None, [], "missing canonical"),
        ("KEEP_CANONICAL", "missing.png", [], "unknown source"),
        ("KEEP_CANONICAL", "a.png", [], ""),
        ("MERGE_ANNOTATIONS", None, ["a.png"], "only one source"),
        ("MERGE_ANNOTATIONS", None, ["a.png", "missing.png"], "unknown source"),
        ("MERGE_ANNOTATIONS", None, ["a.png", "b.png"], ""),
        ("MANUAL_RESOLUTION", None, [], ""),
        ("EXCLUDE_GROUP", None, [], ""),
        ("BAD", None, [], "bad decision"),
    ],
)
def test_reject_invalid_decisions(decision, canonical, merges, reason) -> None:
    with pytest.raises(DecisionValidationError):
        validate_decision(decision, SOURCES, canonical_source=canonical, merge_sources=merges, reason=reason)


def test_preserving_existing_decisions(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision("hash1", "KEEP_CANONICAL", SOURCES, canonical_source="a.png", reason="first")
    store.set_decision("hash2", "EXCLUDE_GROUP", SOURCES, reason="second")

    reloaded = DecisionStore(tmp_path / "decisions.json")
    reloaded.load()
    assert reloaded.get("hash1").decision == "KEEP_CANONICAL"
    assert reloaded.get("hash2").decision == "EXCLUDE_GROUP"


def test_summary_progress(tmp_path: Path) -> None:
    class Group:
        def __init__(self, sha256: str, class_conflict: bool = False, cross_split: bool = False):
            self.sha256 = sha256
            self.class_conflict = class_conflict
            self.cross_split = cross_split

    groups = [Group("hash1", True, True), Group("hash2"), Group("hash3", False, True)]
    store = DecisionStore(tmp_path / "decisions.json")
    store.load()
    store.set_decision("hash1", "KEEP_CANONICAL", SOURCES, canonical_source="a.png", reason="reviewed")

    summary = store.summary(groups)

    assert summary["total"] == 3
    assert summary["reviewed"] == 1
    assert summary["unreviewed"] == 2
    assert summary["class_conflict_reviewed"] == 1
    assert summary["cross_split_reviewed"] == 1
