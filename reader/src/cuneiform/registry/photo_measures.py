"""Photo measures (IDEAS I-222), moved here from 4fd99a9e0e:scripts/studies/photo_campaigns.py (IDEAS I-224) so the study and the
registry's photos table use one implementation: the collection prefix of a museum number, a face's gold line count,
the tablet mask, the wedge-scale shading measures, the JPEG quantisation, the photo header (size, dpi, EXIF) and the
layout (photographed views, background grey). `photo_row` is the registry's cheap per-photo summary: a reduced JPEG
decode (never a full-resolution blur, which made I-222's features slow), the stats taken on the obverse view at the
reader's scale (64 px per gold line, as face_infer.py samples a face) when the tablet has gold, else on the view as
decoded."""
from __future__ import annotations

import math
import re
import sys
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Sequence

    from PIL import Image

    from cuneiform import atf as A

READER_PITCH = 64.0     # px per line the reader samples a face at (facectc; photo_campaigns' SHADE_PITCH)
LAYOUT_SIDE = 1200      # long side of the copy views are found on (photo_campaigns._layout)


def collection_of(museum_no: str) -> str:
    """Collection prefix of a CDLI museum number: 'CBS 01234' -> 'CBS', 'UM 29-13-1' -> 'UM', 'N 1234' -> 'N';
    '' when there is none."""
    m = re.match(r"\s*([A-Za-z]+)", museum_no or "")
    return m.group(1) if m else ""


def gold_lines(lines: Sequence[A.Line], face: str) -> int:
    """Physical gold lines on a face (obverse/reverse), as face_infer.py's oracle scale counts them: range labels count
    their span; single-surface gold (`@surface a`, `@face`) counts as the obverse."""
    surfs = {ln.surface for ln in lines}
    want = {face}
    if face == "obverse" and not ({"obverse", "reverse"} & surfs):
        want |= {"surface", "face"}
    return sum(ln.span for ln in lines if ln.surface in want)


def tablet_mask(grey: np.ndarray, bg: float) -> np.ndarray:
    """Boolean mask of the tablet inside a face crop: Otsu on the blurred grey, the class whose mean is farther from
    the background grey `bg`, its largest component, eroded by 2% of the crop's short side."""
    import cv2
    g = cv2.GaussianBlur(grey, (0, 0), max(1.0, min(grey.shape) / 200))
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi, lo = m > 0, m == 0
    mh = g[hi].mean() if hi.any() else bg
    ml = g[lo].mean() if lo.any() else bg
    fg = hi if abs(mh - bg) >= abs(ml - bg) else lo
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        fg = lab == k
    e = max(1, int(0.02 * min(grey.shape)))
    fg = cv2.erode(fg.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
    return fg


def shading(grey: np.ndarray, mask: np.ndarray, pitch: float) -> dict:
    """Wedge-scale shading measures of a face (see 4fd99a9e0e:scripts/studies/photo_campaigns.py): relief, fine, fine_ratio,
    coherence, axis, macro, macro_az. grey: uint8 or float; pitch: px per line."""
    import cv2
    g = grey.astype(np.float32)
    s = lambda sig: cv2.GaussianBlur(g, (0, 0), max(0.5, sig))  # noqa: E731
    lp = np.maximum(s(pitch), 1.0)
    band = (s(pitch / 20) - s(pitch / 4)) / lp
    fine = (s(pitch / 60) - s(pitch / 20)) / lp
    m = mask
    relief = float(band[m].std()) if m.any() else float("nan")
    finev = float(fine[m].std()) if m.any() else float("nan")
    gx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = float((gx[m] ** 2).sum()), float((gy[m] ** 2).sum()), float((gx[m] * gy[m]).sum())
    tr = jxx + jyy
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr if tr > 0 else float("nan")
    axis = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))           # gradient axis, image coordinates
    # macro shading: plane fit to the heavily blurred face (pitch*2), slope per face height relative to the mean
    big = s(2 * pitch)
    ys, xs = np.nonzero(m)
    if len(ys) > 50:
        step = max(1, len(ys) // 20000)
        ys, xs = ys[::step], xs[::step]
        v = big[ys, xs]
        A = np.c_[np.ones_like(xs, dtype=np.float64), xs, ys]
        c, *_ = np.linalg.lstsq(A, v.astype(np.float64), rcond=None)
        H = grey.shape[0]
        bx, by = c[1] * H / max(v.mean(), 1), -c[2] * H / max(v.mean(), 1)     # +by = brighter at the top
        macro, az = float(math.hypot(bx, by)), float(math.degrees(math.atan2(by, bx)))
    else:
        macro, az = float("nan"), float("nan")
    return {"relief": relief, "fine": finev, "fine_ratio": finev / relief if relief > 0 else float("nan"),
            "coherence": coh, "axis": axis, "macro": macro, "macro_az": az}


def jpeg_q0(img: Image.Image) -> float | None:
    """Mean of a PIL JPEG's luminance quantisation table (1 = quality ~100; ~8 = quality ~75); None if not a JPEG."""
    q = getattr(img, "quantization", None)
    if not q:
        return None
    t = q[0] if 0 in q else next(iter(q.values()))
    return float(sum(t)) / len(t)


def photo_meta(path: Path) -> dict:
    """The photo's header: size, file size, dpi, JPEG q0, EXIF software / camera / year (nothing decoded)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None                # our own photos (one OB photo is 180 Mpx); only the header is read
    im = Image.open(path)
    ex = im.getexif()
    dpi = im.info.get("dpi", (None,))[0]
    sw = str(ex.get(305, "")).strip()
    date = str(ex.get(306, "")).strip()
    return {"photo_w": im.size[0], "photo_h": im.size[1], "photo_kb": path.stat().st_size / 1024,
            "dpi": round(float(dpi)) if dpi else None, "q0": jpeg_q0(im), "software": sw,
            "sw_family": re.sub(r"\s*\(.*|\s+(Macintosh|Windows)$", "", sw)[:30],
            "camera": f"{ex.get(271, '')} {ex.get(272, '')}".strip(), "exif_year": date[:4] if date[:4].isdigit() else ""}


def _border_grey(g: np.ndarray) -> float:
    b = max(2, int(0.02 * min(g.shape)))
    return float(np.median(np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])))


def layout(path: Path) -> dict:
    """Photographed views (imaging.segment_views on a 1200-px copy) and the background grey (the copy's border)."""
    import cv2
    from cuneiform import imaging as I
    big = path.stat().st_size > 20e6             # a 600-dpi Penn scan can be 180 Mpx: decode it at half size
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2 if big else cv2.IMREAD_COLOR)
    if im is None:
        sys.exit(f"{path}: unreadable photo")
    s = LAYOUT_SIDE / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    nv = len(I.segment_views(im))
    return {"n_views": nv, "bg_grey": _border_grey(g)}


def reduced_decode(path: Path, w: int, h: int, need: float) -> tuple[np.ndarray, float]:
    """(image, factor) decoded at the coarsest JPEG DCT reduction 1/2^k (k <= 3) that keeps at least `need` of the
    full size (cv2.IMREAD_REDUCED_COLOR_*): a 180-Mpx scan wanted at 1/8 decodes at 1/8 cost. Stops if unreadable."""
    import cv2
    k = 1
    for f in (8, 4, 2):
        if 1 / f >= need and min(w, h) / f >= 32:
            k = f
            break
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
            8: cv2.IMREAD_REDUCED_COLOR_8}[k]
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
    if im is None:
        raise ValueError(f"{path}: unreadable photo")
    return im, w / im.shape[1]


def photo_row(path: Path, obverse_lines: int | None) -> dict:
    """The registry's photos row for one photo (cheap: one reduced decode, everything at <= 1200 px or at the reader's
    scale). photo_meta's header fields; n_views and bg_grey as `layout` (on a copy from a reduced decode, so they can
    differ slightly from photo_campaigns' full decode); the obverse view (imaging.segment_faces on the copy, else the
    largest view) and, inside its tablet mask, exposure (mean grey, p2, p98, clipped shares), saturation and contrast
    (std grey); px_per_line (the view's full-resolution height / obverse_lines, the oracle-scale rule) and, when known,
    the shading measures with the view resampled to READER_PITCH px per line (never upsampled past the decode)."""
    import cv2
    from cuneiform import imaging as I
    meta = photo_meta(path)
    w, h = meta["photo_w"], meta["photo_h"]
    s_lay = min(1.0, LAYOUT_SIDE / max(w, h))
    im, f = reduced_decode(path, w, h, s_lay)
    lay = cv2.resize(im, (max(1, round(w * s_lay)), max(1, round(h * s_lay))), interpolation=cv2.INTER_AREA) \
        if s_lay < 1 / f - 1e-9 else im
    sl = lay.shape[1] / w                                     # layout copy px per full-res px
    g_lay = cv2.cvtColor(lay, cv2.COLOR_BGR2GRAY)
    bg = _border_grey(g_lay)
    views = I.segment_views(lay)
    faces = {fc.name: fc for fc in I.segment_faces(lay)}
    ob = faces.get("obverse") or (max(views, key=lambda v: v.area) if views else None)
    row = {**meta, "n_views": len(views), "bg_grey": bg, "view": "obverse" if "obverse" in faces else
           ("largest" if ob else None)}
    if ob is None:
        return row
    x, y, bw, bh = ob.box
    view_h_full = bh / sl
    row.update(view_w=round(bw / sl), view_h=round(view_h_full))
    ppl = view_h_full / obverse_lines if obverse_lines not in (None, 0) else None
    row["px_per_line"] = ppl
    if ppl:                                                   # the view at the reader's scale, from a fine enough decode
        want = min(1.0, READER_PITCH / ppl)
        if want > 1 / f + 1e-9:
            im, f = reduced_decode(path, w, h, want)
        s = want * f                                          # decoded px -> reader px
        X, Y, BW, BH = (round(v / sl / f) for v in (x, y, bw, bh))
        sub = im[Y:Y + BH, X:X + BW]
        if s < 1:
            sub = cv2.resize(sub, (max(1, round(sub.shape[1] * s)), max(1, round(sub.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
        pitch = ppl * want if want < 1 else ppl / f
        row["scale"] = sub.shape[0] / view_h_full
    else:
        sub = lay[y:y + bh, x:x + bw]
        pitch = None
    grey = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    mask = tablet_mask(grey, bg)
    gm = grey[mask] if mask.any() else grey.ravel()
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    row.update(mask_frac=float(mask.mean()), exp_mean=float(gm.mean()), exp_std=float(gm.std()),
               p2=float(np.percentile(gm, 2)), p98=float(np.percentile(gm, 98)), clip_hi=float((gm >= 250).mean()),
               clip_lo=float((gm <= 5).mean()),
               saturation=float(hsv[..., 1][mask].mean()) if mask.any() else float("nan"))
    if pitch:
        row.update(shading(grey, mask, pitch))
    return row
