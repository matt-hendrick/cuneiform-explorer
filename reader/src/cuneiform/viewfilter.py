"""Which photographed views can be a tablet's faces: non-text objects out, the tablet of a tablet-and-envelope photo,
and the fat-cross column of a composite (IDEAS I-330, I-332; VIEW_FILTER=v0, adopted by F-0138 and unconditional since
I-338: every live cut and every crop builder applies it, and a run stamps it; the rules were fixed in the cards before the
sweep and before any re-read).

The layout rule (imaging.segment_faces) names the two largest views of a photo obverse and reverse; view_select.py
keeps the views with the most eBL detector boxes. Both can take a view that is not a face:
  * a non-text object: the British Museum colour chart and scale bar, its logo, a printed label (K.7618 in na-val: the
    read of record's only face is the BM logo, F1 0);
  * the wrong object: a Yale photo of tablet and envelope side by side (P292741 in ob-val), where the envelope's views
    are the largest, so the reader reads the envelope and is scored on the tablet;
  * the wrong views of one object: on CDLI composites of BM fragments (the fat cross: left edge | obverse | right
    edge, the bottom edge, the reverse, the top edge) the side views of a thick fragment can be the largest, so the
    rule names two views of the top row side by side (K.13453, K.18413).

VIEW_FILTER=v0:
  (a) artefact(im, box): a view is a photographic artefact, never a face, when it is
        chart  a colour chart: saturated pixels (S > 100, V > 60 of 255) >= 10% of the foreground, and >= 4 hue bins
               of 15 degrees each holding >= 8% of them;
        print  a printed label or logo: >= 40% of the foreground near-white (V > 215, S < 40), foreground < 50% of
               the box;
        bm_logo  the British Museum logo: binarised correlation >= .40 with BM_LOGO at any quarter turn (aspect of
               the turned crop 1.3-2.6);
        flat   a flat bar: foreground >= 95% of the box and mean |Laplacian| < 5 (F-0039's test), and at least half
               of its foreground saturated or near-white (clarified after the census, before any read of the set it
               touched: a blurred grey photo of a tablet, P229097 in mc-ob-val, passed the first two tests).
      Foreground: the pixels more than 30 grey levels from the crop border's median. Blank clay is not an artefact.
  (a') a face is a view: a blob under segment_views' floor (4% of the largest non-artefact view) is never named
      (clarified before any re-read: with its colour chart out, P403456's next blob was a 25 x 37 px speck).
  (b) two objects: the views (segment_views' 4% floor, artefacts out) are grouped: two views join when the gap
      between them is <= 10% of the larger view's size along that axis and they overlap >= 30% the other way; groups
      that overlap horizontally are one object (clarified before any re-read: P270786's single fat cross, widely
      spaced, fell into groups stacked in one column; two objects stand side by side). A group
      holds a face pair when two of its views are stacked (centres within .3 of the wider's width, one below the
      other) with area ratio >= .5 and both >= .25 of the photo's largest view. Two or more groups with a face pair:
      two objects. If the catalogue object_type names an envelope, the tablet is the group whose largest face pair
      is the smaller (an envelope encloses its tablet), and that pair is named (upper = obverse); otherwise the photo
      is undecided and the layout rule's faces stay.
  (c) side-by-side cut: when the two views the layout rule names are not stacked and the photo holds a stacked pair
      (as in (b)) whose summed area is >= .8 of the named pair's, the stacked pair is named (upper = obverse).
  (d) view_select (eBL photos): artefacts are never candidates (view_select.py applies `artefact`).

VIEW_FILTER=v1 (IDEAS I-330, 2026-12-01: the four defects the eye check of the v0 rebuild of the NA / NB training sets
found; each rule fixed on its example tablets before any census or re-read, its thresholds checked on the 6,487 view
crops of the seven view folders against their detector boxes, 1ade4ae195:scripts/studies/view_filter_v1_calib.py):
  (a1) the face-size rule (I-353's, view_select's since F-0157) in the layout rule too: when the smaller of the two
      views named obverse and reverse has under FACE_AREA (.5) of the larger one's area, it is no face: the larger
      view alone is the obverse (the smaller one is named by its place, as an edge, or dropped). On one-face eBL photos
      with the colour chart out, v0 named the next view the reverse: an edge, the blank back, the museum-number side.
  (a2) one choice for every path: `faces` is the only entry point; given the views' detector scores (view_select)
      it chooses by `select_views` (artefacts out, the same face-size rule), else by the layout rule above.
  (b) two more artefacts: `scale`, the BM two-colour scale bar without the colour row (saturated pixels >= SCALE_SAT
      and near-white ones >= SCALE_WHITE of the foreground; K.21708, BM.44209); and small print, `print` again (near-
      white >= SMALL_WHITE of the foreground, foreground < SMALL_FILL of the crop, mean |Laplacian| >= SMALL_LAP: the
      BM logo text cut off its scale bar, K.5686, and the ERC logo); and a colour chart with three saturated hues
      (saturated >= CHART3_SAT, near-white >= CHART3_WHITE, >= CHART3_HUES hue bins: K.5773's chart, its pale yellow
      patch unsaturated and its navy dark, had three, and v0 named it the reverse; found in the eye check of faces_nb3's
      listed tablets, before any val census or re-read).
  (c1) one view split into pieces: views whose boxes overlap by >= MERGE of the smaller box are one view (their union):
      a dark face that the threshold cut into four blobs, one a sliver above the face (K.14907), was read as two faces.
  (c2) the CENTRE column: a stacked face pair (as in (b)) whose upper view has a view wholly on each side of it in
      its rows (a fat cross: left edge | face | right edge) is a centre column. When the photo holds one and the two
      views the layout rule names are not one, the largest centre column is named instead (upper = obverse; a pair
      whose lower view has a view on each side too comes first: on BM six-view photos both faces are shown between
      their side views, BM.41961, while the edge below a face is not), whatever
      the side views' size; this replaces the side-by-side rule (c), which stays for photos without a centre column.
      v0 took the largest stacked pair, on thick BM fragments a column of two side views (BM.40292, BM.40965,
      BM.53802). On a photo of two objects without an envelope in the catalogue (undecided), the largest centre column
      is named instead of the two largest views (which can mix the objects; K.21708, a BM six-view photo whose right
      column stands apart, was read as two objects and its blank left column named). The envelope rule is v0's (each
      object's pair a centre column where it has one).
WHERE EACH VERSION RUNS (featureflags.BEHAVIOURS["view_filter"], per script): v1 in the face-set builder
(scripts/data/build_face_dataset.py, BUILDER) since 2026-12-01; v0 in the reads (face_infer's live cut, build_crops.py,
view_select.py). v1 was measured on the val reads (F-0159: the 20 val tablets of a read of record it changes, CPU
re-reads with each record's model, pooled d -.0002 [-.0020, +.0015]: not adopted at the adopt-cheap tier, d not above 0;
its losses are multi-view objects, a cone and a cylinder, where the centre-column rule takes small views).
Only a declared legacy override (cuneiform.settings.feature_flags.LEGACY) turns it off, for a paired comparison with an earlier
unfiltered read, or pins another version; none pins it today, so the builder runs v1 and nothing else. v0 stays in
VERSIONS as the reads' version and to read the stamps of the face sets cut under it (the first vf sets). I-330's
i330-view-filter-v0 and i330-view-filter-v1-read (the reads at v1: the measurement's arm) were retired with the card
(I-419, featureflags.RETIRED_LEGACY); I-412's i402-backfill-vf0 (the builder at v0, to re-run the vf sets' cut for the
tablet-drop backfill) was removed when the backfill finished (2026-12-06)."""
from __future__ import annotations

import base64
import re
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from . import imaging as I

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

ENV = "VIEW_FILTER"        # the retired flag's name: crop builders still write "VIEW_FILTER=v0" into faces.json
_BUILT_WITH = re.compile(rf"(?<![A-Za-z0-9_]){ENV}=([A-Za-z0-9_.-]+)")

VERSIONS = ("v0", "v1")
RULE = {"v0": "artefacts out (colour chart, printed label/logo, BM logo template >= .40, flat bar); two objects "
              "(groups with a stacked face pair): with an envelope in the catalogue object_type the smaller pair's "
              "group is the tablet, else unchanged (undecided); side-by-side named pair replaced by a stacked pair of "
              ">= .8 its summed area; view_select never keeps an artefact",
        "v1": "v0, and: the BM scale bar (saturated >= .20 and near-white >= .30 of the foreground), small print "
              "(near-white >= .20, foreground < .40, |Laplacian| >= 25) and a three-hue colour chart (saturated >= "
              ".20, near-white >= .15, >= 3 hue bins) are artefacts; views whose boxes overlap by "
              ">= .25 of the smaller are one view; the largest centre column (a stacked face pair with a view on each "
              "side of its upper view) is named when the layout rule names another pair (also on an undecided "
              "two-object photo); the face-size rule in the layout rule (a reverse under .5 of the obverse's area is "
              "no face); one entry point (faces) for the layout rule and view_select"}


def built_with(builder: str) -> set[str]:
    """The view filter versions a crop or edge set's BUILDER string names, each a whole token (VIEW_FILTER=v1 names
    "v1", never a prefix of "v10"); a builder that copied another names it again, so there may be more than one."""
    return set(_BUILT_WITH.findall(builder))


FG_DIFF = 30                 # foreground: grey level this far from the crop border's median
SAT_S, SAT_V = 100, 60       # a saturated pixel (OpenCV HSV, 0-255)
CHART_SAT = 0.10             # chart: saturated share of the foreground
CHART_HUES, CHART_HUE_SHARE = 4, 0.08
WHITE_V, WHITE_S = 215, 40   # a near-white pixel
PRINT_WHITE, PRINT_FILL = 0.40, 0.50
LOGO_NCC, LOGO_ASPECT = 0.40, (1.3, 2.6)
FLAT_FILL, FLAT_LAP = 0.95, 5.0
FLAT_TONE = 0.50             # a flat bar is a patch of colour or of white, never grey (P229097: a blurred b/w photo)
GAP, OVERLAP = 0.10, 0.30    # grouping views into objects
STACK_DX, PAIR_RATIO, PAIR_MIN = 0.30, 0.50, 0.25
SIDE_GAIN = 0.80             # (c): a stacked pair replaces a side-by-side one when its summed area is >= this share
REL = 0.04                   # segment_views' floor (share of the largest view's area)
# v1 (module doc), fixed on the example tablets and checked on the seven view folders before any census or re-read:
SCALE_SAT, SCALE_WHITE = 0.20, 0.30        # (b) the BM scale bar: blue patches and a white / light-grey band
SMALL_WHITE, SMALL_FILL, SMALL_LAP = 0.20, 0.40, 25.0   # (b) small print: thin white strokes on black
CHART3_SAT, CHART3_WHITE, CHART3_HUES = 0.20, 0.15, 3    # (b) a colour chart whose pale patches are not saturated
MERGE = 0.25                 # (c1) views whose boxes overlap by this share of the smaller box are one view
FLANK = 0.30                 # (c2) a view beside another: its rows overlap the other's by this share of its height
FACE_AREA = 0.50             # select_views' face-size rule (I-353): a second view's area / the best-scoring view's;
#                              the value of view_select.py swap's SWAP_AREA (I-075, fixed there before its grid: BM/CDLI
#                              edges and sides are ~.1-.45 of a face's area), though SWAP_AREA is taken of the largest view

# The British Museum logo ("THE BRITISH MUSEUM", set vertically beside its scale bar), binarised (Otsu) at 48 x 88
# from the logo view of K.19547 (na-val's view crops, data/ext/detr_in/na_val_views/K.19547__v1_o.jpg).
_LOGO_W, _LOGO_H = 48, 88
_LOGO_BITS = ("eNp1kTFOwzAUhv/UQ8LSdGRAtY+QsQMSV4l6AjYYQLIIQh16KCQGLsFgtRfI6KGq+d+zk3appXzD7/eeP8fA7VUFwiTlSQLzrfmofOSXQu2F"
              "UtmgVloIo9CEK8qcFIzy6pAhcehwlOyrRw/sHRzw16EDXp2QK/N5skpH6SLnMdRgl1/cz0yHC0uuDr7cKM0mk49ebyG3wHZJk9Xhgee+/2y6Zvc7jOSA"
              "QH6w4G4nXW3MJuUvAX0dOcW18SXQ2Z/pX/m98tPRn6xC7hKei30jcMKnQNrEGtiT5Gvdbb3Q5EPelIwwReoMq0l+qfESrLXcRmXxDLfe/B/+hXI2")


def _logo() -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(_LOGO_BITS)), np.uint8))
    return bits[:_LOGO_W * _LOGO_H].reshape(_LOGO_H, _LOGO_W).astype(np.float32) * 255


def _unit(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.float32) - b.mean()
    n = float(np.linalg.norm(b))
    return b / n if n else b


BM_LOGO = _unit(_logo())


class ViewFilterError(ValueError):
    """A view-filter input that cannot be read as intended (rule 4: never read on as if there were no filter)."""


BUILDER = "scripts/data/build_face_dataset.py"   # the face-set builder: v1 since 2026-12-01 (featureflags per_script)


def version(env: Mapping[str, str] | None = None, script: str | None = None) -> str | None:
    """The view filter SCRIPT runs (None: the reads', face_infer / build_crops / view_select): the behaviour's version
    for it (featureflags.BEHAVIOURS["view_filter"]: v0 for reads, F-0138; v1 in the face-set builder BUILDER, I-330),
    another one pinned by a declared legacy override (none today), None only under
    a declared legacy override that turns it off (cuneiform.settings.feature_flags.LEGACY, PIPELINE_LEGACY in ENV, default
    os.environ). VIEW_FILTER is a retired flag: featureflags.start stops a script on any value but its accepted ones."""
    from cuneiform.settings import feature_flags as FF
    v = FF.behaviour("view_filter", env, script)
    if v == FF.OFF:
        return None
    if v not in VERSIONS:
        raise ViewFilterError(f"view filter {v!r}: not one of {VERSIONS} (cuneiform.viewfilter)")
    return v


def _version(v: str | None) -> str:
    """V checked, or the reads' version when None (never a silent default: no filter at all stops). The face-set
    builder passes its own (version(script=BUILDER))."""
    v = version() if v is None else v
    if v not in VERSIONS:
        raise ViewFilterError(f"view filter {v!r}: not one of {VERSIONS}; with the filter off (a legacy override) "
                              "the caller cuts with imaging.segment_faces")
    return v


FACE_SIZE_ENV = "VIEW_FACE_SIZE"   # the retired flag's name: view_select writes "VIEW_FACE_SIZE=v0" into faces.json


def face_size_version(env: Mapping[str, str] | None = None) -> str | None:
    """The face-size rule view_select select runs (select_views' AREAS; IDEAS I-353, adopted by F-0157 on 2026-12-01,
    adopt-cheap): the behaviour's version always, None only under a declared legacy override that turns it off (none
    is declared: no paired comparison has needed the views chosen before it)."""
    from cuneiform.settings import feature_flags as FF
    return None if FF.behaviour("view_face_size", env) == FF.OFF else FF.BEHAVIOURS["view_face_size"].version


def logo_score(gray: np.ndarray) -> float:
    """Binarised correlation of GRAY with the BM logo, best of the four quarter turns whose aspect fits (else 0)."""
    best = 0.0
    for k in range(4):
        g = np.rot90(gray, k)
        a = g.shape[0] / max(1, g.shape[1])
        if not LOGO_ASPECT[0] <= a <= LOGO_ASPECT[1]:
            continue
        s = cv2.resize(np.ascontiguousarray(g), (_LOGO_W, _LOGO_H), interpolation=cv2.INTER_AREA)
        _t, b = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        best = max(best, float((_unit(b) * BM_LOGO).sum()))
    return best


def features(crop: np.ndarray, inner: np.ndarray | None = None) -> dict[str, float]:
    """The measures `artefact` tests, of one view's crop (BGR, padded as imaging.crop pads it); INNER, the view's box
    without the pad, gives the flat test's fill and texture (`box_fill`, `box_lap`; the crop's when None)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    border = np.concatenate([g[:4].ravel(), g[-4:].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()])
    fg = np.abs(g.astype(np.int32) - int(np.median(border))) > FG_DIFF
    n = max(1, int(fg.sum()))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = fg & (s > SAT_S) & (v > SAT_V)
    ns = int(sat.sum())
    hues = np.bincount((h[sat] // 15).ravel().astype(np.intp), minlength=12) / max(1, ns)
    white = fg & (v > WHITE_V) & (s < WHITE_S)
    lap = float(np.abs(cv2.Laplacian(g, cv2.CV_32F))[fg].mean()) if fg.any() else 0.0
    out = {"fill": float(fg.mean()), "sat": ns / n, "hues": int((hues >= CHART_HUE_SHARE).sum()) if ns > 50 else 0,
           "white": float(white.sum()) / n, "lap": lap, "logo": logo_score(g)}
    gi = g if inner is None else cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    fi = np.abs(gi.astype(np.int32) - int(np.median(border))) > FG_DIFF
    out["box_fill"] = float(fi.mean())
    out["box_lap"] = float(np.abs(cv2.Laplacian(gi, cv2.CV_32F))[fi].mean()) if fi.any() else 0.0
    return out


def artefact_kind(f: dict[str, float], version: str) -> str | None:
    """The artefact kind of a view with `features` F under view filter VERSION, or None (pure)."""
    if f["sat"] >= CHART_SAT and f["hues"] >= CHART_HUES:
        return "chart"
    if f["white"] >= PRINT_WHITE and f["fill"] < PRINT_FILL:
        return "print"
    if f["logo"] >= LOGO_NCC:
        return "bm_logo"
    if f["box_fill"] >= FLAT_FILL and f["box_lap"] < FLAT_LAP and max(f["sat"], f["white"]) >= FLAT_TONE:
        return "flat"
    if version == "v0":
        return None
    if f["sat"] >= SCALE_SAT and f["white"] >= SCALE_WHITE:
        return "scale"
    if f["sat"] >= CHART3_SAT and f["white"] >= CHART3_WHITE and f["hues"] >= CHART3_HUES:
        return "chart"
    if f["white"] >= SMALL_WHITE and f["fill"] < SMALL_FILL and f["lap"] >= SMALL_LAP:
        return "print"
    return None


def artefact(im: np.ndarray, box: Sequence[int], version: str | None = None) -> str | None:
    """The kind of non-text object the view at BOX of photo IM shows ("chart", "print", "bm_logo", "flat"; v1 also
    "scale"), or None (a view of the object). Measured on the view's crop as imaging.crop cuts it (10 px pad); the flat
    test on the box. VERSION: the view filter's (None: this process's, `version`)."""
    x, y, w, h = box
    return artefact_kind(features(I.crop(im, box), im[y:y + h, x:x + w]), _version(version))


Box = tuple[int, int, int, int]


def stacked(a: Box, b: Box) -> bool:
    """One view below the other: horizontal centres within STACK_DX of the wider's width, vertical centres at least
    half the lower view's height apart."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if abs((ax + aw / 2) - (bx + bw / 2)) >= STACK_DX * max(aw, bw):
        return False
    return abs((ay + ah / 2) - (by + bh / 2)) >= 0.5 * min(ah, bh)


def joined(a: Box, b: Box) -> bool:
    """Two views of one object: the gap between them is at most GAP of the larger one's size along that axis and
    they overlap at least OVERLAP of the smaller one's size the other way."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    gx = max(bx - (ax + aw), ax - (bx + bw), 0)
    gy = max(by - (ay + ah), ay - (by + bh), 0)
    ox = max(0, min(ax + aw, bx + bw) - max(ax, bx)) / max(1, min(aw, bw))
    oy = max(0, min(ay + ah, by + bh) - max(ay, by)) / max(1, min(ah, bh))
    if gy == 0 and gx <= GAP * max(aw, bw) and oy >= OVERLAP:
        return True
    return gx == 0 and gy <= GAP * max(ah, bh) and ox >= OVERLAP


def groups(boxes: list[Box]) -> list[list[int]]:
    """Connected groups of `joined` views (indices into BOXES), each sorted, ordered by their first index."""
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if joined(boxes[i], boxes[j]):
                parent[find(i)] = find(j)
    out: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        out.setdefault(find(i), []).append(i)
    return sorted(out.values(), key=lambda g: g[0])


def columns(boxes: list[Box], gs: list[list[int]]) -> list[list[int]]:
    """GS (groups of indices into BOXES) merged while two of them overlap horizontally: one object's views spread
    down one column even when its gaps split it into several groups (P270786); two objects stand side by side."""
    gs = [sorted(g) for g in gs]
    merged = True
    while merged:
        merged = False
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a0 = min(boxes[k][0] for k in gs[i]); a1 = max(boxes[k][0] + boxes[k][2] for k in gs[i])
                b0 = min(boxes[k][0] for k in gs[j]); b1 = max(boxes[k][0] + boxes[k][2] for k in gs[j])
                if min(a1, b1) > max(a0, b0):
                    gs[i] = sorted(gs[i] + gs.pop(j))
                    merged = True
                    break
            if merged:
                break
    return sorted(gs, key=lambda g: g[0])


def face_pairs(boxes: list[Box], areas: list[int], idx: list[int], big: int) -> list[tuple[int, int]]:
    """Stacked pairs among views IDX with area ratio >= PAIR_RATIO and both >= PAIR_MIN of BIG, largest summed first."""
    out = []
    for n, i in enumerate(idx):
        for j in idx[n + 1:]:
            lo, hi = sorted((areas[i], areas[j]))
            if lo >= PAIR_MIN * big and lo >= PAIR_RATIO * hi and stacked(boxes[i], boxes[j]):
                out.append((i, j))
    return sorted(out, key=lambda p: (-(areas[p[0]] + areas[p[1]]), p))


@dataclass
class Choice:
    """What VIEW_FILTER chose on one photo, and why (recorded per tablet)."""
    faces: list                                                      # imaging.Face, as segment_faces returns them
    artefacts: list[tuple[Box, str]] = field(default_factory=list)   # (box, kind) of every blob taken out
    objects: int = 1                                                 # groups holding a face pair
    rule: str | None = None   # "envelope: tablet = smaller object", "two objects: undecided", "side by side", None
    #                           (v1 joins several with "; ": "overlapping views merged", "face size: one face")
    groups: list[list[Box]] = field(default_factory=list)            # the views of each group holding a face pair
    views: list[int] | None = None   # the scored path (view_select): the chosen views, indices into segment_views
    version: str = "v0"

    def record(self) -> dict[str, Any]:
        return {"artefacts": [[list(b), k] for b, k in self.artefacts], "objects": self.objects, "rule": self.rule,
                **({"version": self.version} if self.version != "v0" else {})}


def _named(blobs: list[tuple[int, ...]], first: tuple[int, int] | None = None) -> list[I.Face]:
    """imaging._name_views on BLOBS (largest first), with the pair FIRST (indices into BLOBS) named obverse / reverse."""
    if first is None:
        return I._name_views(blobs)
    i, j = first
    return I._name_views([blobs[i], blobs[j]] + [b for k, b in enumerate(blobs) if k not in (i, j)])


def merged(blobs: list[tuple[Any, ...]], share: float = MERGE) -> list[tuple[Any, ...]]:
    """BLOBS (x, y, w, h, area; largest first) with every two whose boxes overlap by >= SHARE of the smaller box's
    area joined into one (their union box, summed area), until none do; largest first (v1, (c1))."""
    bl = [tuple(b) for b in blobs]
    again = True
    while again:
        again = False
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                ax, ay, aw, ah, aa = bl[i]
                bx, by, bw, bh, ba = bl[j]
                ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                iy = max(0, min(ay + ah, by + bh) - max(ay, by))
                if ix * iy >= share * min(aw * ah, bw * bh):
                    x0, y0 = min(ax, bx), min(ay, by)
                    u = (x0, y0, max(ax + aw, bx + bw) - x0, max(ay + ah, by + bh) - y0, aa + ba)
                    bl = [b for k, b in enumerate(bl) if k not in (i, j)] + [u]
                    again = True
                    break
            if again:
                break
    return sorted(bl, key=lambda b: -b[4])


def flanked(boxes: list[Box], k: int, others: Iterable[int]) -> bool:
    """View K has a view among OTHERS (indices into BOXES) wholly on its left and one wholly on its right, each in its
    rows (>= FLANK of that view's height: imaging.beside): the centre of a fat cross (v1, (c2))."""
    left, right = _beside_nearest(boxes, k, others)
    return left is not None and right is not None


def _pair(boxes: list[Box], named: list[I.Face]) -> set[int]:
    """The indices (into BOXES) of the views NAMED obverse and reverse."""
    return {boxes.index(tuple(f.box)) for f in named if f.name in ("obverse", "reverse")}


def _upper(boxes: list[Box], pair: tuple[int, int]) -> int:
    return min(pair, key=lambda k: (boxes[k][1], k))


def _beside_nearest(boxes: list[Box], k: int, others: Iterable[int]) -> tuple[int | None, int | None]:
    """The nearest view among OTHERS wholly on K's left and on its right, in K's rows (>= FLANK), or None each."""
    x, _y, w, _h = boxes[k]
    rows = [o for o in others if o != k and I.beside(boxes[o], boxes[k]) >= FLANK]
    left = [o for o in rows if boxes[o][0] + boxes[o][2] <= x]
    right = [o for o in rows if boxes[o][0] >= x + w]
    return (max(left, key=lambda o: boxes[o][0] + boxes[o][2]) if left else None,
            min(right, key=lambda o: boxes[o][0]) if right else None)


def face_sized(best_area: float, area: float, min_area: float = FACE_AREA) -> bool:
    """The face-size rule (I-353; F-0157 in view_select, v1 in the layout rule): a second view is a face only with at
    least MIN_AREA of the first one's area."""
    return area >= min_area * best_area


def _scored(im: np.ndarray, scores: Sequence[float], thr: float | None, version: str, face_size: bool) -> Choice:
    """view_select's path of `faces`: segment_views' views chosen by their scores (select_views)."""
    vs = I.segment_views(im)
    if len(scores) != len(vs):
        raise ViewFilterError(f"{len(scores)} scores for {len(vs)} views (segment_views)")
    if thr is None:
        raise ViewFilterError("scores without a threshold")
    kinds = [artefact(im, v.box, version) for v in vs]
    top = select_views(list(scores), [v.box[1] for v in vs], thr, kinds, [v.area for v in vs] if face_size else None)
    fs = [I.Face(nm, tuple(vs[k].box), vs[k].area) for nm, k in zip(("obverse", "reverse"), top)]
    return Choice(fs, [(tuple(v.box), kd) for v, kd in zip(vs, kinds) if kd], 1, None, views=top, version=version)


def faces(im: np.ndarray, object_type: str | None = None, min_frac: float = 0.004, *, version: str | None = None,
          scores: Sequence[float] | None = None, thr: float | None = None, face_size: bool = True) -> Choice:
    """The view filter's choice of a photo's faces (module doc), the one entry point of every path: the layout rule
    (segment_faces under the filter: the live cut, the crop and face-set builders), or, given SCORES (each
    segment_views view's detector boxes or read confidence) and THR, view_select's choice (select_views; FACE_SIZE:
    its face-size rule, adopted by F-0157). VERSION: the filter's (None: this process's, `version`)."""
    version = _version(version)
    if scores is not None:
        if object_type is not None or min_frac != 0.004:
            raise ViewFilterError("the scored path chooses among segment_views' views: no object type, no min_frac")
        return _scored(im, scores, thr, version, face_size)
    return layout(im, object_type, min_frac, version=version)


def layout(im: np.ndarray, object_type: str | None = None, min_frac: float = 0.004, *, version: str | None = None
           ) -> Choice:
    """The layout rule's choice of a photo's faces (`faces`)."""
    version = _version(version)
    H, W = im.shape[:2]
    blobs = I.foreground_blobs(im, min_frac)
    if not blobs:
        return Choice([I.Face("whole", (0, 0, W, H), H * W)], version=version)
    kinds = [artefact(im, b[:4], version) for b in blobs]
    arts = [(tuple(b[:4]), k) for b, k in zip(blobs, kinds) if k]
    keep = [b for b, k in zip(blobs, kinds) if not k]
    if not keep:                     # nothing but artefacts: the layout rule's faces, the artefacts recorded
        return Choice(I._name_views(blobs), arts, 0, "only artefacts: unchanged", version=version)
    big = keep[0][4]
    keep = [b for b in keep if b[4] >= REL * big]    # a speck under segment_views' floor is no face (P403456)
    notes = []
    if version != "v0":
        m = merged(keep)
        if len(m) < len(keep):
            notes.append("overlapping views merged")
            keep = m
            big = keep[0][4]
    views = list(range(len(keep)))
    boxes = [tuple(b[:4]) for b in keep]
    areas = [b[4] for b in keep]
    gl = columns([boxes[k] for k in views], groups([boxes[k] for k in views]))
    centre = []
    if version != "v0":              # (c2): the centre columns of fat crosses
        centre = [p for p in face_pairs(boxes, areas, views, big) if flanked(boxes, _upper(boxes, p), views)]
        both = {p for p in centre if all(flanked(boxes, k, views) for k in p)}
        centre.sort(key=lambda p: p not in both)   # a pair flanked top and bottom first (BM: both faces have sides)
    with_pair, gboxes = [], []
    for g in gl:
        idx = [views[k] for k in g]
        fp = face_pairs(boxes, areas, idx, big)
        fp = [q for q in fp if q in centre] or fp
        if fp:
            with_pair.append(fp[0])
            gboxes.append([boxes[k] for k in idx])
    n = len(with_pair)

    def done(named: list[I.Face], rule: str | None) -> Choice:
        if version != "v0":
            named, sized = _face_size(keep, named)
            rules = notes + ([rule] if rule else []) + (["face size: one face"] if sized else [])
            rule = "; ".join(rules) or None
        return Choice(named, arts, n, rule, gboxes, version=version)
    if n >= 2:
        if object_type and "envelope" in object_type:
            tab = min(with_pair, key=lambda p: (areas[p[0]] + areas[p[1]], p))
            return done(_named(keep, tab), "envelope: tablet = smaller object")
        if centre and _pair(boxes, _named(keep)) not in [set(q) for q in centre]:   # one object's centre column
            return done(_named(keep, centre[0]), "two objects: undecided; centre column")
        return done(_named(keep), "two objects: undecided")
    named = _named(keep)
    nm = {f.name: f for f in named}
    if centre:                       # (c2): the centre column is the face pair, whatever the side views' size
        if _pair(boxes, named) not in [set(q) for q in centre]:
            return done(_named(keep, centre[0]), "centre column")
    elif "obverse" in nm and "reverse" in nm and not stacked(nm["obverse"].box, nm["reverse"].box):
        cur = nm["obverse"].area + nm["reverse"].area
        fp = face_pairs(boxes, areas, views, big)
        if fp and areas[fp[0][0]] + areas[fp[0][1]] >= SIDE_GAIN * cur:
            return done(_named(keep, fp[0]), "side by side")
    old = {f.name: f.box for f in I._name_views(blobs) if f.name in ("obverse", "reverse")}
    if not arts and not notes and {f.name: f.box for f in named if f.name in ("obverse", "reverse")} != old:
        return done(named, "speck under the 4% floor")   # recorded like every other change
    return done(named, None)


def _face_size(keep: list[tuple[int, ...]], named: list[I.Face]) -> tuple[list[I.Face], bool]:
    """(NAMED, False), or when the smaller of NAMED's obverse and reverse has under FACE_AREA of the larger one's area,
    (the views KEEP renamed with the larger one the obverse alone, True) (v1, (a1))."""
    nm = {f.name: f for f in named}
    if "obverse" not in nm or "reverse" not in nm:
        return named, False
    o, r = nm["obverse"], nm["reverse"]
    big, small = (o, r) if o.area >= r.area else (r, o)
    if face_sized(big.area, small.area):
        return named, False
    i = next(k for k, b in enumerate(keep) if tuple(b[:4]) == tuple(big.box))
    return I._name_views([keep[i]] + [b for k, b in enumerate(keep) if k != i], n_main=1), True


def select_views(scores: Sequence[float], ys: list[int], thr: float, kinds: list[str | None] | None = None,
                 areas: list[int] | None = None, min_area: float = FACE_AREA) -> list[int]:
    """view_select.py select's choice (pure): up to two views scoring >= THR, else the best one, upper = obverse;
    ties go to the later view, as before. KINDS (VIEW_FILTER=v0: `artefact` of each view) takes the artefacts out of
    the candidates first; a photo of artefacts only keeps every view (nothing to choose from). AREAS (each view's
    blob area; the face-size rule, IDEAS I-353, always on in view_select since F-0157): the best-scoring view is kept
    as before, and a second view scoring >= THR must have at least MIN_AREA of its area: an edge with an inked museum
    number, a corner split off by a shadow or a collection logo is no second face however many detector boxes it
    holds. (The rule first written, a floor relative to the largest view scoring >= THR, dropped K.5228's inscribed
    small view for a larger view with 5 boxes on na-val: F-0157.) On a tie of scores the later view is the best, as
    in the ordering above. None: no area test (the choice before I-353)."""
    sc = [(s, k) for k, s in enumerate(scores) if kinds is None or not kinds[k]]
    if not sc:
        sc = [(s, k) for k, s in enumerate(scores)]
    ok = sorted([s for s in sc if s[0] >= thr], reverse=True)
    if areas is not None and ok:      # the face-size rule: the best view stays, a second one must be face-sized
        best = areas[ok[0][1]]
        ok = ok[:1] + [(s, k) for s, k in ok[1:] if face_sized(best, areas[k], min_area)]
    top = ok[:2] or sorted(sc, reverse=True)[:1]
    top.sort(key=lambda s: ys[s[1]])
    return [k for _s, k in top]
