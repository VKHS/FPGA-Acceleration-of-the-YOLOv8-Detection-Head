"""Boxes and names on a photograph, for run.py and the demos."""
from functools import lru_cache
from pathlib import Path

import numpy as np

COLORS = ("#e6550d", "#2171b5", "#238b45", "#6a51a3", "#ce1256", "#8c6d31", "#0f7f8c", "#a63603")


def color(cls):
    """The same class always has the same colour."""
    return COLORS[int(cls) % len(COLORS)]


@lru_cache(maxsize=4)
def font(size):
    from PIL import ImageFont

    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except (ImportError, OSError):
        return ImageFont.load_default()


def draw(rgb, boxes, scores, classes, names, width=3, size=13):
    """An image of the photograph with its boxes. rgb: H x W x 3 bytes."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.ascontiguousarray(rgb))
    d = ImageDraw.Draw(im)
    f = font(size)
    for b, s, c in sorted(zip(boxes, scores, classes), key=lambda x: x[1]):       # the surest object on top
        x1, y1, x2, y2 = (float(v) for v in b)
        d.rectangle([x1, y1, x2, y2], outline=color(c), width=width)
        text = f"{names[c]} {s:.2f}"
        left, top, right, bottom = d.textbbox((0, 0), text, font=f)
        w, h = right - left + 8, bottom - top + 6
        x, y = min(max(0.0, x1), im.width - w), y1 - h if y1 >= h else y1
        d.rectangle([x, y, x + w, y + h], fill=color(c))
        d.text((x + 4 - left, y + 3 - top), text, fill="white", font=f)
    return im
