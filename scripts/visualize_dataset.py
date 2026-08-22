from __future__ import annotations

from pathlib import Path
import argparse
import random
import sys

from PIL import Image, ImageDraw, ImageFont
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _read_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    labels: list[tuple[int, float, float, float, float]] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields")
        class_id = int(parts[0])
        values = tuple(float(value) for value in parts[1:])
        if class_id not in {0, 1} or any(value < 0 or value > 1 for value in values):
            raise ValueError(f"{label_path}:{line_number}: invalid YOLO label")
        labels.append((class_id, *values))
    return labels


def _draw_sample(image_path: Path, label_path: Path, names: dict[int, str], tile_size: tuple[int, int]) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    labels = _read_labels(label_path)
    max_w, max_h = tile_size[0] - 24, tile_size[1] - 90
    scale = min(max_w / image.width, max_h / image.height)
    draw_w, draw_h = int(image.width * scale), int(image.height * scale)
    resized = image.resize((draw_w, draw_h), Image.Resampling.LANCZOS)

    tile = Image.new("RGB", tile_size, "white")
    x0 = (tile_size[0] - draw_w) // 2
    y0 = 12
    tile.paste(resized, (x0, y0))
    draw = ImageDraw.Draw(tile)
    font = _load_font(14)
    color_by_class = {0: "lime", 1: "orange"}
    for class_id, xc, yc, bw, bh in labels:
        xmin = x0 + (xc - bw / 2) * draw_w
        ymin = y0 + (yc - bh / 2) * draw_h
        xmax = x0 + (xc + bw / 2) * draw_w
        ymax = y0 + (yc + bh / 2) * draw_h
        color = color_by_class[class_id]
        draw.rectangle((xmin, ymin, xmax, ymax), outline=color, width=3)
        draw.text((xmin, max(y0, ymin - 16)), names[class_id], fill="black", font=font)

    caption = f"{image_path.name} | objects: {len(labels)}"
    draw.text((12, y0 + draw_h + 12), caption, fill="black", font=font)
    return tile


def visualize(split: str, samples: int, seed: int) -> Path:
    dataset_root = PROJECT_ROOT / "data" / "processed" / "helmet_detection"
    dataset_yaml = dataset_root / "dataset.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"dataset.yaml not found; run scripts/prepare_dataset.py first: {dataset_yaml}")
    payload = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    names = {int(key): value for key, value in payload["names"].items()}

    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        raise ValueError(f"no images found for split '{split}'")

    rng = random.Random(seed)
    selected = rng.sample(image_paths, k=min(samples, len(image_paths)))
    tiles = [
        _draw_sample(image_path, label_dir / f"{image_path.stem}.txt", names, (520, 420))
        for image_path in selected
    ]
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 520, rows * 420), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % cols) * 520, (index // cols) * 420))

    output_dir = dataset_root / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}_samples_{len(tiles)}.png"
    sheet.save(output_path)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize processed YOLO dataset samples.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = visualize(split=args.split, samples=args.samples, seed=args.seed)
    print(f"Visualization written to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
