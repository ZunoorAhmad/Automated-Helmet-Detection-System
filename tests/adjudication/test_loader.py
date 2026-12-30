from __future__ import annotations

from pathlib import Path
import json

from PIL import Image

from tools.adjudication.loader import load_groups


def write_label(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")


def test_load_duplicate_adjudication_manifest(tmp_path: Path) -> None:
    dataset = tmp_path / "data" / "processed" / "helmet_detection"
    for split, filename in [("train", "a.png"), ("val", "b.png")]:
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 80), "white").save(image_dir / filename)
        write_label(label_dir / f"{Path(filename).stem}.txt")

    manifest = tmp_path / "docs" / "dataset" / "duplicate_adjudication.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "groups": [
                    {
                        "group_id": "DUP-001",
                        "sha256": "abc",
                        "classification": "SAME_OBJECT_DIFFERENT_BOX",
                        "class_conflict": False,
                        "recommendation": "MANUAL_REVIEW_REQUIRED",
                        "reason": "test",
                        "creation_strategy": "A",
                        "difference_appearance": ["box tightness"],
                        "iou_severity": "minor/tightness differences",
                        "metrics": {"matched_boxes": 1, "unmatched_boxes": 0, "class_conflicts": 0},
                        "copies": [
                            {
                                "filename": "a.png",
                                "split": "train",
                                "label_file": "a.txt",
                                "image_dimensions": [100, 80],
                                "file_size": 10,
                                "object_count": 1,
                                "with_helmet_count": 1,
                                "without_helmet_count": 0,
                            },
                            {
                                "filename": "b.png",
                                "split": "val",
                                "label_file": "b.txt",
                                "image_dimensions": [100, 80],
                                "file_size": 10,
                                "object_count": 1,
                                "with_helmet_count": 1,
                                "without_helmet_count": 0,
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    groups = load_groups(tmp_path, manifest_path=manifest, dataset_root=dataset)

    assert len(groups) == 1
    assert groups[0].group_id == "DUP-001"
    assert groups[0].cross_split is True
    assert groups[0].sources[0].boxes[0].class_name == "With Helmet"
    assert groups[0].sources[0].boxes[0].xmin == 37.5
