from __future__ import annotations

from pathlib import Path
import argparse
import sys

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.prototype_preprocessing import (
    CLASS_NAMES,
    TARGET_SIZE,
    adjust_brightness,
    horizontal_flip,
    letterbox_image_and_boxes,
    read_yolo_labels,
    rotate_image_and_boxes,
    scale_image_and_boxes,
)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_tile(image: Image.Image, boxes, title: str, tile_size: tuple[int, int] = (430, 430)) -> Image.Image:
    image = image.convert("RGB")
    tile = Image.new("RGB", tile_size, "white")
    max_w, max_h = tile_size[0] - 24, tile_size[1] - 90
    scale = min(max_w / image.width, max_h / image.height)
    draw_w, draw_h = int(image.width * scale), int(image.height * scale)
    resized = image.resize((draw_w, draw_h), Image.Resampling.LANCZOS)
    x0 = (tile_size[0] - draw_w) // 2
    y0 = 12
    tile.paste(resized, (x0, y0))
    draw = ImageDraw.Draw(tile)
    font = _font(13)
    small = _font(10)
    colors = {0: "lime", 1: "orange"}
    draw.rectangle((x0, y0, x0 + draw_w, y0 + draw_h), outline="black", width=1)
    for box in boxes:
        xmin, ymin, xmax, ymax = box.to_xyxy(image.width, image.height)
        rect = (x0 + xmin * scale, y0 + ymin * scale, x0 + xmax * scale, y0 + ymax * scale)
        color = colors.get(box.class_id, "cyan")
        draw.rectangle(rect, outline=color, width=3)
        draw.text((rect[0], max(y0, rect[1] - 13)), CLASS_NAMES[box.class_id], fill=color, font=small)
    draw.text((12, y0 + draw_h + 12), title, fill="black", font=font)
    draw.text((12, y0 + draw_h + 30), f"size={image.width}x{image.height}, objects={len(boxes)}", fill="black", font=small)
    return tile


def generate_visualization(stem: str | None = None) -> Path:
    input_root = PROJECT_ROOT / "data" / "processed" / "helmet_detection"
    output_root = PROJECT_ROOT / "data" / "processed" / "helmet_detection_prototype"
    train_images = sorted((input_root / "images" / "train").glob("*.png"))
    if not train_images:
        raise FileNotFoundError("no training images found in cleaned YOLO dataset")
    image_path = next((path for path in train_images if path.stem == stem), train_images[0]) if stem else train_images[0]
    boxes = read_yolo_labels(input_root / "labels" / "train" / f"{image_path.stem}.txt")
    with Image.open(image_path) as image:
        original = image.convert("RGB")
    letterboxed = letterbox_image_and_boxes(original, boxes, target_size=TARGET_SIZE)
    flipped = horizontal_flip(letterboxed.image, letterboxed.boxes)
    rotated = rotate_image_and_boxes(letterboxed.image, letterboxed.boxes, 8.0)
    bright = adjust_brightness(letterboxed.image, letterboxed.boxes, 1.2)
    scaled = scale_image_and_boxes(letterboxed.image, letterboxed.boxes, 1.12)

    tiles = [
        _draw_tile(original, boxes, "A. Original cleaned image + boxes"),
        _draw_tile(letterboxed.image, letterboxed.boxes, "B. Letterboxed 640x640"),
        _draw_tile(flipped.image, flipped.boxes, "C. Horizontal flip"),
        _draw_tile(rotated.image, rotated.boxes, "D. Rotation +8 degrees"),
        _draw_tile(bright.image, bright.boxes, "E. Brightness 1.2x"),
        _draw_tile(scaled.image, scaled.boxes, "F. Scaling/zoom 1.12x"),
    ]
    cols = 3
    rows = 2
    sheet = Image.new("RGB", (cols * 430, rows * 430), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % cols) * 430, (index // cols) * 430))
    output_dir = output_root / "visualizations" / "preprocessing_examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_prototype_preprocessing.png"
    sheet.save(output_path)

    aug_dir = output_root / "visualizations" / "augmentation_examples"
    aug_dir.mkdir(parents=True, exist_ok=True)
    aug_sheet = Image.new("RGB", (2 * 430, 2 * 430), "white")
    for index, tile in enumerate(tiles[2:]):
        aug_sheet.paste(tile, ((index % 2) * 430, (index // 2) * 430))
    aug_sheet.save(aug_dir / f"{image_path.stem}_augmentation_examples.png")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize prototype preprocessing transforms.")
    parser.add_argument("--stem", default=None, help="Optional training image stem to visualize.")
    args = parser.parse_args()
    output = generate_visualization(args.stem)
    print(f"Prototype preprocessing visualization written to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
