"""Pillow rendering helpers for duplicate annotation review."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .models import AnnotationSource


CLASS_COLORS = {0: "#21c45a", 1: "#f59f00"}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_source(source: AnnotationSource, max_size: tuple[int, int] = (460, 330)) -> Image.Image:
    """Render one source annotation over its processed image."""
    image = Image.open(source.image_path).convert("RGB")
    max_w, max_h = max_size
    scale = min(max_w / image.width, max_h / image.height)
    draw_w, draw_h = max(1, int(image.width * scale)), max(1, int(image.height * scale))
    rendered = image.resize((draw_w, draw_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (max_w, max_h + 78), "white")
    x0 = (max_w - draw_w) // 2
    y0 = 8
    canvas.paste(rendered, (x0, y0))
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    small = _font(10)
    draw.rectangle((x0, y0, x0 + draw_w, y0 + draw_h), outline="black", width=1)
    for box in source.boxes:
        color = CLASS_COLORS.get(box.class_id, "#00aaff")
        rect = (
            x0 + box.xmin * scale,
            y0 + box.ymin * scale,
            x0 + box.xmax * scale,
            y0 + box.ymax * scale,
        )
        draw.rectangle(rect, outline=color, width=3)
        draw.text((rect[0], max(y0, rect[1] - 14)), box.class_name, fill=color, font=small)
    text_y = y0 + draw_h + 8
    draw.text((8, text_y), f"{source.filename} ({source.split})", fill="black", font=font)
    draw.text(
        (8, text_y + 18),
        f"objects={source.object_count} | With={source.with_helmet_count} | Without={source.without_helmet_count}",
        fill="black",
        font=small,
    )
    return canvas


def save_group_contact_sheet(sources: tuple[AnnotationSource, ...], output_path: Path) -> None:
    """Save a small contact sheet for a duplicate group."""
    tiles = [render_source(source) for source in sources]
    cols = 2 if len(tiles) <= 4 else 3
    tile_w, tile_h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % cols) * tile_w, (index // cols) * tile_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
