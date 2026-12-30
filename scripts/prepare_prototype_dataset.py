from __future__ import annotations

from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.prototype_preprocessing import DEFAULT_SEED, TARGET_SIZE, prepare_prototype_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare prototype 640x640 letterboxed and augmented dataset.")
    parser.add_argument("--augment-variants", type=int, default=1, help="Augmented variants per training image.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic augmentation seed.")
    parser.add_argument("--size", type=int, default=TARGET_SIZE, help="Square target image size.")
    args = parser.parse_args()
    summary = prepare_prototype_dataset(
        project_root=PROJECT_ROOT,
        augment_variants=args.augment_variants,
        seed=args.seed,
        target_size=args.size,
    )
    print("Prototype preprocessing complete.")
    print(f"Output images: {summary.output_images}")
    print(f"Output objects: {summary.output_objects}")
    print(f"Augmented training images: {summary.augmented_images}")
    print(f"Discarded boxes: {summary.discarded_boxes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
