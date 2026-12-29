"""Image tools for reading: face segmentation on CDLI fatcross photos, crops,
tiles, and enhancement (CLAHE, unsharp, simulated raking light)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from cuneiform import provenance as PROV

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypedDict

    class ViewOptions(TypedDict, total=False):
        """prepare()'s keyword arguments but the photo and the folder (runs.prepare passes them on)."""
        band_rows: int | None
        upscale_to: int


@dataclass
class Face:
    name: str
    box: tuple[int, int, int, int]  # x, y, w, h
    area: int


def load(path: str | Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot read {path}")
    return im


def load_photo(path: str | Path) -> tuple[np.ndarray, dict[str, str | int]]:
    """A live read's photo, decoded as load() decodes it, and the prediction's "image" record of exactly what was
    read (I-705): the SHA-256 of the file's bytes as read, the very buffer decoded (no second read that could differ,
    and never a path or a name), and the width and height of the decoded image the reader cuts its faces from.
    Overlays and the release place the read's positions only on a photo whose bytes have this hash."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot read {path}")
    return im, {"sha256": hashlib.sha256(buf).hexdigest(), "width": int(im.shape[1]), "height": int(im.shape[0])}


REDUCED_DECODES = ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2))


def reencode(source: bytes, long_side: int, max_side: int, quality: int) -> tuple[bytes, dict] | None:
    """The eBL fetchers' copy of the photo whose bytes, as served, are SOURCE (cuneiform.portable.photos fetch_ebl,
    cuneiform.ebl_photo_fetch; scripts/data/ebl_photos.py before them): decoded at 1/8, 1/4 or 1/2 when the long side
    the caller read from the header, LONG_SIDE (0: unknown, decode in full), stays >= MAX_SIDE there (a ~16k px
    British Museum photo costs over half a GB decoded in full), scaled by MAX_SIDE / its long side (INTER_AREA) when
    that is still above MAX_SIDE, and encoded as JPEG at QUALITY. Returns the encoded bytes, to be written as they are,
    and their provenance TRANSFORM_KEY record (provenance.transform_record, I-705): each step as it ran (the reduction,
    the decode flag's orientation handling, the resize, the encoder), hashes and sizes measured on SOURCE and on those
    bytes. None when OpenCV cannot decode SOURCE; ValueError when it cannot encode the result."""
    f, flag = next(((f, fl) for f, fl in REDUCED_DECODES if long_side // f >= max_side), (1, cv2.IMREAD_COLOR))
    im = cv2.imdecode(np.frombuffer(source, np.uint8), flag)
    if im is None:
        return None
    lib = f"opencv {cv2.__version__}"
    steps: list[dict] = [{"op": "decode", "library": lib, "reduced": f,
                          "orientation": "ignored" if flag & cv2.IMREAD_IGNORE_ORIENTATION else "applied"}]
    s = max_side / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        steps.append({"op": "resize", "method": "INTER_AREA", "long_side": int(max(im.shape[:2]))})
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("OpenCV could not encode the photo as JPEG")
    out = enc.tobytes()
    steps.append({"op": "encode", "format": "jpeg", "quality": quality, "library": lib})
    return out, PROV.transform_record(source, steps, out)


def save(path: str | Path, im: np.ndarray, quality: int = 92) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    buf.tofile(str(path))
    return path


def segment_faces(im: np.ndarray, min_frac: float = 0.004) -> list[Face]:
    """Find tablet views on a dark (or light) background; name them by fatcross
    position. Obverse = largest blob in the upper part; reverse = largest below it."""
    H, W = im.shape[:2]
    blobs = foreground_blobs(im, min_frac)
    if not blobs:
        return [Face("whole", (0, 0, W, H), H * W)]
    return _name_views(blobs)


def segment_views(im: np.ndarray, min_frac: float = 0.004, rel: float = 0.04) -> list[Face]:
    """Every photographed view (same blob detection as segment_faces, without its obverse/reverse naming and its
    adjacency filter), at least `rel` of the largest view's area, in reading order (rows top to bottom, then left to
    right), named view0, view1, ... For photo layouts where the largest views are not the inscribed faces, e.g.
    British Museum six-view photos of thick fragments (IDEAS I-075)."""
    H, W = im.shape[:2]
    blobs = foreground_blobs(im, min_frac)
    if not blobs:
        return [Face("view0", (0, 0, W, H), H * W)]
    big = max(b[4] for b in blobs)
    bl = [b for b in blobs if b[4] >= rel * big]
    med_h = float(np.median([b[3] for b in bl]))
    bl.sort(key=lambda b: (round((b[1] + b[3] / 2) / max(1.0, 0.6 * med_h)), b[0]))
    return [Face(f"view{k}", b[:4], b[4]) for k, b in enumerate(bl)]


def foreground_blobs(im: np.ndarray, min_frac: float) -> list[tuple]:
    """Connected foreground blobs (x, y, w, h, area), largest first, at the threshold that best separates two
    similar, vertically stacked views."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    border = np.concatenate([g[:5].ravel(), g[-5:].ravel(), g[:, :5].ravel(), g[:, -5:].ravel()])
    dark_bg = np.median(border) < 128
    blur = cv2.GaussianBlur(g, (9, 9), 0)
    if dark_bg:
        bg = float(np.percentile(border, 90))
        otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cands = sorted({int(otsu), int(max(bg + 18, 30)), 45, 60, 80, 100})
    else:
        otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        cands = [int(otsu)]
    best, best_score = [], -1.0
    for thr in cands:
        if dark_bg:
            _, m = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)
        else:
            _, m = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY_INV)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, _lab, stats, _ = cv2.connectedComponentsWithStats(m)
        bl = [tuple(int(v) for v in stats[i]) for i in range(1, n) if stats[i][4] >= min_frac * H * W]
        if not bl:
            continue
        bl.sort(key=lambda b: -b[4])
        ratio = (min(bl[0][4], bl[1][4]) / max(bl[0][4], bl[1][4])) if len(bl) > 1 else 0
        # obverse and reverse should be similar in size and stacked vertically
        stacked = 1.0 if len(bl) > 1 and abs((bl[0][0] + bl[0][2] / 2) - (bl[1][0] + bl[1][2] / 2)) < 0.3 * bl[0][2] else 0.0
        sc = ratio + 0.5 * stacked + 0.05 * min(len(bl), 6)
        if sc > best_score:
            best, best_score = bl, sc
    best.sort(key=lambda b: -b[4])
    return best


def _name_views(blobs: list[tuple], n_main: int = 2) -> list[Face]:
    """Name BLOBS (largest first): the first N_MAIN (2: the two largest) are obverse and reverse, the upper one the
    obverse; N_MAIN=1 names the first one the obverse alone (cuneiform.viewfilter v1's face-size rule: no view is
    face-sized beside it). The others are named by their place beside the main views (edges), or dropped (labels,
    logos, scale bars)."""
    faces = []
    big = blobs[:n_main]
    # the two largest blobs are obverse and reverse: upper one is obverse
    big.sort(key=lambda b: b[1])
    names = ["obverse", "reverse"]
    for nm, b in zip(names, big):
        faces.append(Face(nm, b[:4], b[4]))
    obv = faces[0].box
    mains = [f.box for f in faces]

    def adjacent(b: tuple) -> bool:
        x, y, w, h = b[:4]
        for (mx, my, mw, mh) in mains:
            gap_x = max(mx - (x + w), x - (mx + mw), 0)
            gap_y = max(my - (y + h), y - (my + mh), 0)
            ov_x = max(0, min(x + w, mx + mw) - max(x, mx)) / max(1, w)
            ov_y = max(0, min(y + h, my + mh) - max(y, my)) / max(1, h)
            if gap_x <= 0.35 * mw and ov_y >= 0.3:
                return True
            if gap_y <= 0.35 * mh and ov_x >= 0.3:
                return True
        return False

    for b in blobs[n_main:]:
        x, y, w, h, a = b
        if not adjacent(b) or a < 0.04 * faces[0].area:
            continue  # labels, logos, scale bars
        cx, cy = x + w / 2, y + h / 2
        ox, oy, ow, _oh = obv
        if cy < oy:
            nm = "top"
        elif cx < ox:
            nm = "left"
        elif cx > ox + ow:
            nm = "right"
        elif len(faces) > 1 and cy > faces[1].box[1] + faces[1].box[3]:   # below the reverse: the top edge again
            nm = "top_of_reverse"
        else:
            nm = "bottom"
        names_used = [f.name for f in faces]
        if nm in names_used:
            nm = nm + "_2"
        faces.append(Face(nm, b[:4], a))
    return faces


# Edge strips (IDEAS I-071). A CDLI fatcross shows the four edges around the obverse; segment_faces names them by
# position (top, bottom, left, right; top_of_reverse when the top edge is shown below the reverse). Each view maps to
# the ATF surface its text belongs to and to the rotation (degrees counterclockwise) that puts its text in reading
# orientation. Rotations were chosen on 40 Ur III val tablets outside the val read set and test150 per view, read in
# all four rotations by ur3-face-03t and scored against the gold surface the strip continues (matched / predicted
# signs, 2026-11-27): left 90 .67 (0, 180, 270: .03-.06); bottom 0 .28 (180: .15, 90/270 read ~nothing); top 0 .47
# (180 .55 on 11 predicted signs, 90/270 ~nothing); right 0 .35 (others .13-.19). The left edge is written along its
# length, read top to bottom with the sign tops toward the obverse; bottom and top continue the obverse and the
# reverse in their own orientation, so the fatcross shows them upright.
EDGE_VIEWS = {"left": ("left", 90), "bottom": ("bottom", 0), "top": ("top", 0), "top_of_reverse": ("top", 0),
              "right": ("right", 0)}
EDGE_SURFACES = ("left", "bottom", "top", "right")


@dataclass
class EdgeStrip:
    surface: str                     # ATF surface: left, bottom, top or right
    view: str                        # segment_faces view it was cut from
    box: tuple[int, int, int, int]   # x, y, w, h in the photo (before crop()'s 10 px pad)
    rot: int                         # degrees counterclockwise applied to the crop
    image: np.ndarray                # the padded crop, rotated into reading orientation


def rotate(im: np.ndarray, deg: int) -> np.ndarray:
    """Rotate by a multiple of 90 degrees counterclockwise (exact; no resampling)."""
    deg %= 360
    if deg == 0:
        return im
    code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}.get(deg)
    if code is None:
        raise ValueError(f"rotation {deg}: only multiples of 90 degrees")
    return cv2.rotate(im, code)


SIDE_SURFACES = ("left", "right")
SIDE_OVERLAP = 0.3     # a side view beside the obverse: its rows overlap the obverse's by >= .3 of its own height
#                        (_name_views' adjacency rule, .3)


def beside(view: tuple, main: tuple) -> float:
    """The share of VIEW's height (boxes x, y, w, h) that lies in MAIN's rows: how far VIEW stands beside MAIN."""
    _x, y, _w, h = view
    _mx, my, _mw, mh = main
    return max(0, min(y + h, my + mh) - max(y, my)) / max(1, h)


# The face-view guard (IDEAS I-366, edges v2): a view the layout names as an edge is no edge when it is a face. Gold-free,
# from the strip's view (the padded crop in photo orientation, before EDGE_VIEWS' rotation), the obverse crop's size
# and the face crops the read reads beside it, so the same test runs where strips are cut (edge_strips: build_crops,
# face_infer's live cut, scripts/studies/edge_strips_beside.py) and where a saved strip meets the faces read
# (face_infer's saved route, cuneiform.edges.guard_saved). Two tests; either one makes the view a face:
#  * face-shaped: the strip is at least FACE_THICK as thick as the obverse in the same direction (bottom, top: its
#    height over the obverse crop's; left, right: its width over the obverse crop's). Chosen on training photos only
#    (no frozen-set tablet; 400 per period, 2026-12-01, IDEAS I-366): on CDLI fatcross photos the edge views end below
#    .85 (Ur III: none from .8 to 1.0 of 1,549 strips; OB: 3 of 1,382 in .85-.90) and a second mode of face views
#    starts at .90 (OB: 31 at .90-1.05, cones and prisms whose other inscribed sides the layout names top and bottom);
#    .85 is the floor of that valley.
#  * near-identical to a face read: the high-pass normalised correlation (likeness) of the view and a face crop, at the
#    best of the view's four right-angle turns, is at least FACE_LIKE. On the same training sample the views of a photo
#    against its own obverse and reverse (different views by construction) reach at most .77 (cone sides, which the
#    first test removes) and .55 for anything else; a face crop cut from the same view after one JPEG round trip scores
#    about .99. .90 sits between.
FACE_THICK = 0.85
FACE_LIKE = 0.90
LIKE_SIDE = 64          # likeness compares both images resized to LIKE_SIDE x LIKE_SIDE grey levels
LIKE_SIGMA = 3.0        # ... after taking off a Gaussian blur of this sigma (the high-pass: wedges, not silhouettes)
LIKE_ASPECT = 1.25      # a turn whose aspect ratio differs from the face's by more than this factor is not compared
GUARD = "I-366"         # the card named in the reason a guarded view is absent
GUARD_MARK = "a face view, not an edge"   # every reason the guard gives starts with it (a read counts them)


def thickness(surface: str, view_wh: tuple[int, int], obverse_wh: tuple[int, int]) -> float:
    """How thick the strip's view (w, h, photo orientation) is against the obverse crop (w, h) in the same direction:
    bottom and top their heights, left and right their widths."""
    (vw, vh), (ow, oh) = view_wh, obverse_wh
    if surface in ("bottom", "top"):
        return vh / max(1, oh)
    if surface in SIDE_SURFACES:
        return vw / max(1, ow)
    raise ValueError(f"{surface!r}: not an edge surface ({', '.join(EDGE_SURFACES)})")


def _highpass(g: np.ndarray) -> np.ndarray:
    s = cv2.resize(g, (LIKE_SIDE, LIKE_SIDE), interpolation=cv2.INTER_AREA)
    s = s - cv2.GaussianBlur(s, (0, 0), LIKE_SIGMA)
    return s - s.mean()


def likeness(view: np.ndarray, face: np.ndarray) -> float:
    """The face-view guard's pixel test: the normalised correlation of the high-passed grey images (LIKE_SIDE square,
    LIKE_SIGMA), at the best of VIEW's four right-angle turns whose aspect ratio is within LIKE_ASPECT of FACE's;
    -1 when no turn is (a strip of another shape is no copy of the face)."""
    def grey(a: np.ndarray) -> np.ndarray:
        return (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a).astype(np.float32)
    f = grey(face)
    fa = f.shape[0] / max(1, f.shape[1])
    fh = _highpass(f)
    best = -1.0
    for r in (0, 90, 180, 270):
        v = grey(rotate(view, r))
        va = v.shape[0] / max(1, v.shape[1])
        if max(va, fa) / max(1e-9, min(va, fa)) > LIKE_ASPECT:
            continue
        vh = _highpass(v)
        den = float(np.sqrt((vh * vh).sum() * (fh * fh).sum()))
        best = max(best, float((vh * fh).sum()) / den if den > 0 else -1.0)
    return best


def face_view(surface: str, view: np.ndarray, obverse_wh: tuple[int, int] | None,
              faces: dict[str, np.ndarray]) -> str | None:
    """Why the edge view VIEW (the padded crop in photo orientation) of SURFACE is a face and not an edge, or None: the
    guard of IDEAS I-366 (module comment above). OBVERSE_WH: the obverse crop's (w, h); FACES: {name: crop} of the faces
    read beside the strip (obverse, reverse). With no obverse size (None) only the copy test runs: such a strip has no
    scale either, and the reader stops on it (face_infer's edge_n), as before the guard; it is never counted a face."""
    t = None if obverse_wh is None else thickness(surface, (view.shape[1], view.shape[0]), obverse_wh)
    if t is not None and t >= FACE_THICK:
        dim = "height" if surface in ("bottom", "top") else "width"
        return f"{GUARD_MARK} ({GUARD}): {t:.2f} of the obverse's {dim} (face-shaped at >= {FACE_THICK})"
    for name, img in faces.items():
        lk = likeness(view, img)
        if lk >= FACE_LIKE:
            return f"{GUARD_MARK} ({GUARD}): the {name} read again (likeness {lk:.2f} >= {FACE_LIKE})"
    return None


def edge_strips(im: np.ndarray, faces: list[Face] | None = None,
                read: dict[str, np.ndarray] | None = None) -> tuple[dict[str, EdgeStrip], dict[str, str]]:
    """Cut the edge views of a fatcross photo (`faces`: the views as segment_faces names them; computed with
    segment_faces when not given; readers pass the view filter's, cuneiform.viewfilter.faces) and rotate each into
    reading orientation (EDGE_VIEWS). Returns ({surface: strip}, {surface: why there is none}). The top edge is taken
    from the view above the obverse, else from the one below the reverse. The left and right edges are the views
    beside the obverse (IDEAS I-340, rule 8): segment_faces names every view left or right of either main view
    left / right (a second one <side>_2), largest first, so on photos that also show views beside the reverse the
    first 'right' was sometimes the view beside the reverse (P305803, P236234 in ob-val). Of the views named <side> or
    <side>_2, the one whose rows overlap the obverse's most (>= SIDE_OVERLAP of its height; ties: the larger) is cut;
    none beside the obverse leaves the edge absent with its reason. Other second views (bottom_2, ...) are not used.
    segment_faces itself is unchanged.
    The face-view guard (IDEAS I-366, edges v2; face_view): a chosen view that is face-shaped or a copy of a face read
    is no edge; the edge is absent with the guard's reason (no other view is taken in its place). READ: {name: crop} of
    the faces the read reads beside the strips (a crop set's saved obverse and reverse, which view_select may have
    taken from other views); default the obverse and reverse of FACES, cut from IM."""
    faces = segment_faces(im) if faces is None else faces
    found = {}
    for f in faces:                    # the first view of each name (largest first), as segment_faces lists them
        found.setdefault(f.name, f)
    obv = found.get("obverse")
    if read is None:
        read = {nm: crop(im, found[nm].box) for nm in ("obverse", "reverse") if nm in found}
    obv_wh = None
    if obv is not None:
        oh, ow = crop(im, obv.box).shape[:2]
        obv_wh = (ow, oh)
    out: dict[str, EdgeStrip] = {}
    guarded: dict[str, str] = {}
    only_reverse: set[str] = set()
    for view, (surf, rot) in EDGE_VIEWS.items():
        if surf in out or surf in guarded:
            continue
        if surf in SIDE_SURFACES:
            cands = [f for f in faces if f.name in (surf, f"{surf}_2")]
            obv_box = obv.box if obv is not None else None
            near = [f for f in cands if obv_box is not None and beside(f.box, obv_box) >= SIDE_OVERLAP]
            if obv_box is None or not near:
                if cands:
                    only_reverse.add(surf)
                continue
            f = max(near, key=lambda g: (beside(g.box, obv_box), g.area))
            view = f.name
        elif view not in found:
            continue
        else:
            f = found[view]
        c = crop(im, f.box)
        g = face_view(surf, c, obv_wh, read)
        if g is not None:
            guarded[surf] = f"{view}: {g}"
            continue
        out[surf] = EdgeStrip(surf, view, f.box, rot, rotate(c, rot))
    why = "segment_faces found no separate view (the photo is one undivided view)" if "whole" in found else None
    absent = {s: guarded.get(s) or why or (f"segment_faces found a {s} view only beside the reverse, none beside the "
                                           f"obverse" if s in only_reverse else
                                           f"segment_faces found no {s} view next to the obverse")
              for s in EDGE_SURFACES if s not in out}
    return out, absent


def crop(im: np.ndarray, box: Sequence[int], pad: int = 10) -> np.ndarray:
    x, y, w, h = box
    H, W = im.shape[:2]
    return im[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]


def clahe(im: np.ndarray, clip: float = 2.5, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def unsharp(im: np.ndarray, amount: float = 1.2, sigma: float = 2.0) -> np.ndarray:
    b = cv2.GaussianBlur(im, (0, 0), sigma)
    return cv2.addWeighted(im, 1 + amount, b, -amount, 0)


def raking(im: np.ndarray, angle_deg: float = 135, strength: float = 3.0) -> np.ndarray:
    """Simulated raking light: directional derivative of luminance added to a
    flattened grey image, which exaggerates wedge edges facing the light."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    t = np.deg2rad(angle_deg)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d = np.cos(t) * gx + np.sin(t) * gy
    base = cv2.createCLAHE(3.0, (8, 8)).apply(g.clip(0, 255).astype(np.uint8)).astype(np.float32)
    out = 128 + 0.5 * (base - base.mean()) + strength * d / (np.abs(d).std() + 1e-6) * 12
    return cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def upscale(im: np.ndarray, target_long: int = 1600) -> np.ndarray:
    h, w = im.shape[:2]
    s = target_long / max(h, w)
    if s <= 1:
        return im
    return cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)


def tiles(im: np.ndarray, rows: int = 2, cols: int = 1,
          overlap: float = 0.15) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Horizontal bands (cuneiform lines run horizontally) with overlap."""
    H, W = im.shape[:2]
    out = []
    th, tw = H / rows, W / cols
    for r in range(rows):
        for c in range(cols):
            y0 = int(max(0, r * th - overlap * th)); y1 = int(min(H, (r + 1) * th + overlap * th))
            x0 = int(max(0, c * tw - overlap * tw)); x1 = int(min(W, (c + 1) * tw + overlap * tw))
            out.append(((r, c), im[y0:y1, x0:x1]))
    return out


def prepare(photo_path: str | Path, out_dir: str | Path, enhance: Sequence[str] = ("clahe",),
            band_rows: int | None = None, upscale_to: int = 1500) -> dict:
    """Write the reader's view set: overview, each face (enhanced), and band tiles
    for large faces. Returns {name: path}."""
    im = load(photo_path)
    out_dir = Path(out_dir)
    views = {}
    faces = segment_faces(im)
    # overview shows only tablet regions: museum labels/numbers outside are masked
    ov = np.zeros_like(im)
    for f in faces:
        x, y, w_, h_ = f.box
        ov[y:y + h_, x:x + w_] = im[y:y + h_, x:x + w_]
    h, w = ov.shape[:2]
    s = 1200 / max(h, w)
    if s < 1:
        ov = cv2.resize(ov, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    views["overview"] = save(out_dir / "overview.jpg", ov)
    for f in faces:
        c = crop(im, f.box)
        for e in ("raw",) + tuple(enhance):
            v = c if e == "raw" else clahe(c) if e == "clahe" else raking(c) if e == "raking" else unsharp(c)
            v = upscale(v, upscale_to)
            views[f"{f.name}_{e}"] = save(out_dir / f"{f.name}_{e}.jpg", v)
        if f.name in ("obverse", "reverse"):
            rows = band_rows or max(2, min(4, round(c.shape[0] / 450)))
            if rows > 1:
                for (r, _), t in tiles(clahe(c), rows=rows):
                    views[f"{f.name}_band{r+1}of{rows}"] = save(
                        out_dir / f"{f.name}_band{r+1}of{rows}.jpg", upscale(t, upscale_to))
    return {k: str(v) for k, v in views.items()}


def prepare_lineart(path: str | Path, out_dir: str | Path, rows: int | None = None,
                    upscale_to: int = 1600) -> dict:
    """Line art: no segmentation; whole drawing upscaled, plus overlapping bands."""
    im = load(path)
    out_dir = Path(out_dir)
    views = {"full": save(out_dir / "full.jpg", upscale(im, upscale_to))}
    h = im.shape[0]
    rows = rows or max(2, min(6, round(h / 150)))
    for (r, _), t in tiles(im, rows=rows, overlap=0.2):
        views[f"band{r+1}of{rows}"] = save(out_dir / f"band{r+1}of{rows}.jpg", upscale(t, upscale_to))
    return {k: str(v) for k, v in views.items()}


