from __future__ import annotations

from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.preparation import DEFAULT_RANDOM_SEED, prepare_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the cleaned YOLO helmet dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Deterministic split seed.")
    args = parser.parse_args()

    summary = prepare_dataset(project_root=PROJECT_ROOT, seed=args.seed)
    print("Dataset preparation complete.")
    print(f"Processed images: {summary.resulting_image_count}")
    print(f"Objects: {summary.resulting_object_count}")
    print(f"Repaired boxes: {summary.repaired_boxes}")
    print(f"Excluded empty annotations: {len(summary.excluded_empty_annotations)}")
    print(f"Split counts: {summary.split_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
