"""Train a small CPU baseline on the existing cleaned YOLO dataset."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.prototype_preprocessing import CLASS_NAMES, read_yolo_labels


def stage_dataset(source: Path, target: Path) -> Path:
    config = yaml.safe_load((source / "dataset.yaml").read_text(encoding="utf-8"))
    if config.get("names") != CLASS_NAMES:
        raise ValueError(f"Unexpected dataset classes: {config.get('names')}")

    groups = defaultdict(list)
    for split in ("train", "val", "test"):
        paths = sorted((source / "images" / split).glob("*.png"))
        label_dir = source / "labels" / split
        if not paths or {p.stem for p in paths} != {p.stem for p in label_dir.glob("*.txt")}:
            raise ValueError(f"Missing images or unmatched labels in {split}")
        for path in paths:
            label = label_dir / f"{path.stem}.txt"
            if not read_yolo_labels(label):
                raise ValueError(f"Empty cleaned label: {label}")
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                digest = sha256(rgb.tobytes()).digest()
                groups[(rgb.size, digest)].append((split, path, label))

    # Exact duplicates can carry conflicting annotations. Omit all copies for this baseline.
    kept = [items[0] for items in groups.values() if len(items) == 1]
    print(f"Omitted {sum(len(v) for v in groups.values() if len(v) > 1)} duplicate image files", flush=True)
    for split in ("train", "val", "test"):
        count = sum(item[0] == split for item in kept)
        if not count:
            raise ValueError(f"No unique images left in {split}")
        print(f"{split}: {count} images", flush=True)
        (target / "images" / split).mkdir(parents=True)
        (target / "labels" / split).mkdir(parents=True)

    for split, image, label in kept:
        shutil.copy2(image, target / "images" / split / image.name)
        shutil.copy2(label, target / "labels" / split / label.name)

    output = target / "dataset.yaml"
    output.write_text(yaml.safe_dump({
        "path": target.as_posix(), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": CLASS_NAMES,
    }), encoding="utf-8")
    return output


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--base-weights", type=Path, default=ROOT / "models" / "yolo11n.pt")
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) < 1:
        parser.error("epochs, image size and batch size must be positive")

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(6)
    if not args.base_weights.is_file():
        parser.error(f"Missing Ultralytics initialization checkpoint: {args.base_weights}")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    checkpoint = Path(mkdtemp(prefix="helmet_demo_", dir=runs))
    dataset = stage_dataset(ROOT / "data" / "processed" / "helmet_detection", checkpoint / "data")
    model = YOLO(str(args.base_weights.resolve()))
    model.train(
        data=str(dataset), project=str(checkpoint), name="training", epochs=args.epochs,
        imgsz=args.imgsz, batch=args.batch, device="cpu", workers=0, seed=42,
        freeze=10, cache=False, plots=False,
    )
    weights = Path(model.trainer.best)
    if not weights.is_file() or YOLO(str(weights)).names != CLASS_NAMES:
        raise RuntimeError(f"Training did not produce a valid two-class checkpoint: {weights}")
    destination = ROOT / "models" / "helmet_demo.pt"
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        print(f"New checkpoint: {weights}\nExisting default retained: {destination}")
    else:
        shutil.copyfile(weights, destination)
        print(f"Demo weights: {destination}")


if __name__ == "__main__":
    main()
