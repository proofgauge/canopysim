"""Botanical showcase proof sheet: all six species presets in a clean 3x2 layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canopysim.presets import PRESET_NAMES, get_species
from canopysim.render import RenderSpec, Scene, render_frame, to_uint8

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
)
_ITALIC_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
)


def _font(size: int, italic: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in _ITALIC_CANDIDATES if italic else _FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_sheet(tile_width: int = 480, tile_height: int = 640, seed: int | None = None,
                 t: float = 0.25) -> Image.Image:
    """Render the 3x2 showcase sheet with title band and per-tile captions."""
    cols, rows = 3, 2
    margin = int(tile_width * 0.06)
    gap = int(tile_width * 0.035)
    header = int(tile_height * 0.17)
    caption = int(tile_height * 0.13)
    W = margin * 2 + cols * tile_width + (cols - 1) * gap
    H = header + rows * (tile_height + caption) + (rows - 1) * gap + margin
    bg = (18, 20, 24)
    sheet = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(sheet)

    title_font = _font(int(header * 0.40))
    sub_font = _font(int(header * 0.17), italic=True)
    d.text((margin, int(header * 0.22)), "canopysim", font=title_font, fill=(236, 230, 218))
    d.text((margin + 2, int(header * 0.68)), "Procedural botanical trees & foliage in wind  ·  six seasonal species",
           font=sub_font, fill=(168, 160, 146))
    d.line([(margin, header - int(gap * 0.6)), (W - margin, header - int(gap * 0.6))], fill=(70, 64, 56), width=1)

    name_font = _font(int(caption * 0.30))
    latin_font = _font(int(caption * 0.21), italic=True)
    cap_font = _font(int(caption * 0.19))
    for i, key in enumerate(PRESET_NAMES):
        sp = get_species(key)
        spec = RenderSpec(preset=key, seed=seed, width=tile_width, height=tile_height, fps=12, duration=4.0)
        scene = Scene(spec)
        frames = 48
        motion = scene.solver.simulate(frames, 12)
        idx = int(round(t * (frames - 1)))
        tile = Image.fromarray(to_uint8(render_frame(scene, motion[idx], idx / 12)))
        c, r = i % cols, i // cols
        x = margin + c * (tile_width + gap)
        y = header + r * (tile_height + caption + gap)
        sheet.paste(tile, (x, y))
        d.rectangle([x, y, x + tile_width - 1, y + tile_height - 1], outline=(58, 54, 48), width=1)
        ty = y + tile_height + int(caption * 0.10)
        d.text((x + 2, ty), f"{i + 1:02d}  {sp.title}", font=name_font, fill=(232, 226, 214))
        d.text((x + 2, ty + int(caption * 0.36)), sp.latin, font=latin_font, fill=(176, 160, 132))
        d.text((x + 2, ty + int(caption * 0.64)), sp.caption, font=cap_font, fill=(150, 146, 138))
    _ = np
    return sheet


def save_sheet(output: str | Path, **kwargs) -> Path:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_sheet(**kwargs).save(out)
    return out
