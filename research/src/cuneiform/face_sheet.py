"""The rows of a face contact sheet (the eye checks of the data rounds: cuneiform.ebl_cdli_photo_pool sheet,
cuneiform.mb_round_build sheet): the photo on the left, its face crop beside it, a caption under the crop."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    import numpy
    import PIL.Image
    import PIL.ImageFont


def sheet_font() -> PIL.ImageFont.FreeTypeFont | PIL.ImageFont.ImageFont:
    """The captions' font: Arial 15, else Pillow's default."""
    from PIL import ImageFont
    try:
        return ImageFont.truetype("arial.ttf", 15)
    except OSError:
        return ImageFont.load_default()


def paste_pair(canvas: PIL.Image.Image, ph: numpy.ndarray, face: Path, y: int, size: tuple[int, int]) -> int:
    """Paste the photo PH (BGR, as cv2 read it) and the face crop FACE side by side in the sheet row at Y (SIZE: the
    sheet's width and row height); returns the x where the face (and its caption) starts."""
    import cv2
    from PIL import Image
    ph = cv2.cvtColor(ph, cv2.COLOR_BGR2RGB)
    sc = min((size[1] - 10) / ph.shape[0], 420 / ph.shape[1])
    th = Image.fromarray(ph).resize((max(1, int(ph.shape[1] * sc)), max(1, int(ph.shape[0] * sc))))
    canvas.paste(th, (5, y + 5))
    fc = Image.open(face).convert("RGB")
    x0 = th.width + 15
    s2 = min((size[1] - 75) / fc.height, (size[0] - x0 - 5) / fc.width)
    fc = fc.resize((max(1, int(fc.width * s2)), max(1, int(fc.height * s2))))
    canvas.paste(fc, (x0, y + 5))
    return x0
