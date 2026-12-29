"""The size rule on face rows (IDEAS I-475, rule 4): which faces of a face set a face model trains and validates on, one
source for train_face.py and every script that replays its rows.

Since the first face trainer (e7979198dd, 2026-11-22) train_face dropped, without a count, a log or a record, every row
whose stored sample is under MIN_SIDE_PX on a side or whose target holds more than MAX_TOKENS tokens (signs and <nl>).
The rule is unchanged (RULE v0): what changed is that it is named here, counted by reason and by period or dir, logged,
and recorded in meta.json "row_filter" with the faces it left out (filter_rows). The copies that replayed it by hand
(batch_memory, average_checkpoints, profile_face, plannedlineage, na_train and the studies) call keeps().

Why the two thresholds:
  MIN_SIDE_PX 32: FaceCTC's grid is H/16 x W/4 cells (facectc.batch, flatten_cells); a side under 32 px gives a grid
    under 2 rows or 8 columns, too few frames to place a face's targets. Such rows are slivers a builder cut badly
    (W's dirs: 8 faces, 105 signs).
  MAX_TOKENS 400: no reason was recorded with it. It is NOT what bounds a step's memory: the builder caps a sample at
    24 gold lines (build_face_dataset.MAX_LINES; longer faces are banded there) and 2,000 px wide (MAX_W), so every
    stored face has at most 96 x 500 = 48,000 cells, and W's dirs train faces of up to 47,328 cells under the cap,
    while the faces it drops have 16,351-45,724 (I-475's census). What grows with the target is the CTC lattice,
    T x (2L + 1) per face: a dropped face's (45,724 cells, ~460 tokens) is ~1.15x a kept 400-token face's of the
    same size, ~0.17 GB in float32 per tensor (alpha, beta, the gradient); and a face of more than 15,000 cells
    (MAX_CELLS 24,000 / the 1.6 jitter allowance) is alone in its batch, long or not (area_batches). So the cap keeps the targets within what the trained distribution
    holds, and the faces it drops are long, dense ones (14-24 lines; W's dirs: 85 faces, 37,596 signs: OB 2.1%, MB
    2.6%, NA 1.7%, NB 1.2% of the period's signs, Ur III none).

LONG FACES (FACE_BANDS=v1, IDEAS I-475, an experiment for the next trunk, I-472; unset: dropped as before). A row over
MAX_TOKENS becomes k bands, k the smallest number (2 <= k <= n / 2) for which every band of equal gold-line shares
(build_face_dataset.band_range: lines [n b / k, n (b + 1) / k)) holds at most MAX_TOKENS tokens; each band is the
horizontal strip of the stored sample between two cuts, its target the band's lines joined by <nl>. The stored sample
is scaled so that its height / n lines is facectc.PITCH (build_face_dataset.sample), so the cut between bands b - 1 and
b is first placed at h x i0 / n (the builder's and the reader's equal-share rule for long faces), then moved within
half a line pitch to the row of least horizontal texture (the mean |d/dx| of the grey sample, smoothed over an eighth of
a pitch): the gap between two written lines, where wedges, which are mostly vertical strokes, are fewest. The half-pitch
window keeps the cut between the same two gold lines. A row that no k fits (a line of more than MAX_TOKENS tokens),
a pseudo-labelled row (its "wild" positions are a whole face's) or one whose <nl> count disagrees with n_lines stops
the run (BandError). Bands are made before the val split, like any row; a tablet whose every face was long joins the
data (and can move a seeded split: band_record counts such tablets)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING
from cuneiform.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

RULE = "v0"                 # the size rule as train_face has run it since e7979198dd (recorded in meta.json)
MIN_SIDE_PX = 32            # a stored sample's height and width, px (the docstring: FaceCTC's H/16 x W/4 grid)
MAX_TOKENS = 400            # a row's target tokens, signs and <nl> (the docstring: no memory reason; long dense faces)
NL = "<nl>"                 # facectc.NL (not imported: this module stays free of torch)
SMALL, LONG = "small", "long"
REASONS = {SMALL: f"h or w < {MIN_SIDE_PX} px", LONG: f"> {MAX_TOKENS} target tokens"}
BANDS = ("v1",)             # FACE_BANDS's versions (featureflags)


class BandError(ValueError):
    """A long row that cannot be banded (rule 4: stop, never drop it quietly)."""


def drop_reason(r: dict) -> str | None:
    """SMALL, LONG or None (the row trains) for a face row of an index.jsonl."""
    if r["h"] < MIN_SIDE_PX or r["w"] < MIN_SIDE_PX:
        return SMALL
    if len(r["signs"]) > MAX_TOKENS:
        return LONG
    return None


def keeps(r: dict) -> bool:
    """True when the v0 rule keeps the row (the replays' test; train_face uses filter_rows)."""
    return drop_reason(r) is None


def _count(r: dict) -> dict:
    return {"faces": 1, "signs": sum(s != NL for s in r["signs"]), "tokens": len(r["signs"])}


def _add(to: dict, r: dict) -> None:
    for k, v in _count(r).items():
        to[k] = to.get(k, 0) + v


def filter_rows(rows: list[dict], group_of: Callable[[dict], str], bands: str | None = None,
                cut: Callable[[dict, list[tuple[int, int]]], list[tuple[int, int]]] | None = None
                ) -> tuple[list[dict], dict]:
    """(rows kept, the record) under the v0 rule. GROUP_OF names a row's group for the counts (its period, else its
    dir). BANDS: FACE_BANDS (None = long rows dropped, v0 as ever; "v1" = banded, band_rows with CUT, the function
    that places the cuts on a row's image: band_cuts on the stored sample). The record (meta.json "row_filter"): the
    rule and thresholds, the rows read, the dropped (and banded) faces' counts by reason and by group, and each
    dropped or banded face (dir group, pid, face, file, reason, tokens)."""
    if bands is not None and bands not in BANDS:
        raise BandError(f"FACE_BANDS={bands!r}: expected one of {BANDS} (or unset)")
    kept: list[dict] = []
    dropped: dict[str, dict] = {}
    by_group: dict[str, dict] = {}
    faces: list[list] = []
    banded = {"faces": 0, "bands": 0, "signs": 0, "tokens": 0}
    banded_by: dict[str, dict] = {}
    for r in rows:
        why = drop_reason(r)
        if why is None:
            kept.append(r)
            continue
        g = group_of(r)
        if why == LONG and bands:
            if cut is None:
                raise BandError("FACE_BANDS: no cut function given")
            parts = band_rows(r, cut)
            kept += parts
            c = _count(r)
            for k in ("signs", "tokens"):
                banded[k] += c[k]
            banded["faces"] += 1; banded["bands"] += len(parts)
            b = banded_by.setdefault(g, {"faces": 0, "bands": 0, "signs": 0})
            b["faces"] += 1; b["bands"] += len(parts); b["signs"] += c["signs"]
            faces.append([g, r["pid"], r.get("face"), r.get("file"), "banded", len(r["signs"]), len(parts)])
            continue
        _add(dropped.setdefault(why, {}), r)
        _add(by_group.setdefault(g, {}).setdefault(why, {}), r)
        faces.append([g, r["pid"], r.get("face"), r.get("file"), why, len(r["signs"])])
    rec = {"rule": RULE, "min_side_px": MIN_SIDE_PX, "max_tokens": MAX_TOKENS, "reasons": REASONS,
           "long_faces": f"banded {bands}" if bands else "dropped", "rows_read": len(rows), "rows_kept": len(kept),
           "dropped": dropped, "by_group": by_group, "faces": faces}
    if bands:
        rec["banded"] = {**banded, "by_group": banded_by}
    return kept, rec


def run_filter(rows: list[dict], dir_names: list[str], periods: list[str] | None, bands: str | None
               ) -> tuple[list[dict], dict]:
    """A training run's size rule (train_face.py, batch_memory.py's replay): filter_rows on rows that carry their
    "dir" index (and "path"), counted by period under PERIODS, else by dir name, logged; (rows, meta.json
    "row_filter"). A long row FACE_BANDS cannot band stops the run (SystemExit, rule 4)."""
    group = (lambda r: periods[r["dir"]]) if periods else (lambda r: dir_names[r["dir"]])  # noqa: E731
    try:
        kept, rec = filter_rows(rows, group, bands, image_cut)
    except BandError as e:
        raise ConfigError(subject="FACE_BANDS", reason=str(e), setting="FACE_BANDS") from None
    rec["grouped_by"] = "period" if periods else "dir"
    print(log_line(rec), flush=True)
    return kept, rec


def unk_record(tr: list[dict], va: list[dict], stoi: dict) -> dict:
    """meta.json "unk_targets" (I-475, rule 8): the target signs (not <nl>) outside the vocabulary STOI, which
    recog.Vocab.encode maps to <unk>, in the training rows and in the val (or selection) rows, with their distinct
    types. A sign seen fewer than 3 times in training has no class (train_face's vocabulary rule), and train_face's
    evaluate() compares <unk> with <unk>, so a val sign outside the vocabulary counts as read where the model emits
    <unk>. Counted, not changed."""
    def one(rows: list[dict]) -> dict:
        miss = Counter(s for r in rows for s in r["signs"] if s != NL and s not in stoi)
        return {"signs": sum(s != NL for r in rows for s in r["signs"]), "unk": sum(miss.values()), "types": len(miss)}
    return {"train": one(tr), "val": one(va)}


def unk_note(rec: dict, held: str) -> str:
    """The "faces train" log line's ending for an unk_record (HELD: what the val rows are, val or selection)."""
    t, v = rec["train"], rec["val"]
    return (f"; <unk> targets: train {t['unk']} of {t['signs']} signs ({t['types']} types), {held} {v['unk']} of "
            f"{v['signs']} ({v['types']} types)")


def log_line(rec: dict) -> str:
    """The run log's line for a filter_rows record."""
    d = rec["dropped"]
    parts = [f"{d[k]['faces']} {REASONS[k]} ({d[k]['signs']} signs)" for k in (SMALL, LONG) if k in d]
    s = (f"row filter {rec['rule']} (cuneiform.facefilter): {rec['rows_read']} rows read, "
         + ("dropped " + ", ".join(parts) if parts else "none dropped"))
    if d:
        s += "; by group: " + "; ".join(
            f"{g} " + ", ".join(f"{k} {v['faces']} ({v['signs']} signs)" for k, v in x.items())
            for g, x in sorted(rec["by_group"].items()))
    if "banded" in rec:
        b = rec["banded"]
        s += (f"; FACE_BANDS {rec['long_faces'].split()[-1]}: {b['faces']} long faces ({b['signs']} signs) trained as "
              f"{b['bands']} bands: " + "; ".join(f"{g} {x['faces']} -> {x['bands']} ({x['signs']} signs)"
                                                  for g, x in sorted(b["by_group"].items())))
    return s


# ---- FACE_BANDS=v1: long faces in line bands ---------------------------------------------------------------------------
def target_lines(signs: list[str]) -> list[list[str]]:
    """A target's lines (split at <nl>; an empty line stays an empty list)."""
    out: list[list[str]] = [[]]
    for s in signs:
        if s == NL:
            out.append([])
        else:
            out[-1].append(s)
    return out


def band_range(n: int, b: int, k: int) -> tuple[int, int]:
    """Gold lines [i0, i1) of band b of k of an n-line face: build_face_dataset.band_range's equal shares (the same
    formula: tests/recog/test_facefilter.py pins them equal)."""
    return n * b // k, n * (b + 1) // k


def band_plan(signs: list[str], max_tokens: int = MAX_TOKENS) -> list[tuple[int, int]] | None:
    """The line ranges of the fewest equal-share bands (2 <= k <= n // 2, so each band has 2 lines or more) whose
    targets each hold at most MAX_TOKENS tokens; None when no k fits."""
    lines = target_lines(signs)
    n = len(lines)
    for k in range(2, n // 2 + 1):
        rs = [band_range(n, b, k) for b in range(k)]
        if all(sum(len(lines[i]) for i in range(i0, i1)) + (i1 - i0 - 1) <= max_tokens for i0, i1 in rs):
            return rs
    return None


def band_target(lines: list[list[str]], i0: int, i1: int) -> list[str]:
    out: list[str] = []
    for i in range(i0, i1):
        out += lines[i] + ([NL] if i < i1 - 1 else [])
    return out


def band_cuts(g: np.ndarray, n: int, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The rows [y0, y1) of each band of the grey sample G (n gold lines; RANGES from band_plan): each inner cut at
    h x i0 / n moved, within half a line pitch, to the row of least horizontal texture (the module docstring)."""
    import cv2
    import numpy as np
    h = g.shape[0]
    pitch = h / n
    prof = np.abs(cv2.Sobel(np.ascontiguousarray(g, dtype=np.float32), cv2.CV_32F, 1, 0, ksize=3)).mean(1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=max(pitch / 8, .5)).ravel()
    ys = [0]
    for i0, _i1 in ranges[1:]:
        y0 = round(h * i0 / n)
        lo, hi = max(ys[-1] + 1, math.ceil(y0 - pitch / 2)), min(h - 1, math.floor(y0 + pitch / 2))
        ys.append(lo + int(np.argmin(prof[lo:hi + 1])) if hi >= lo else y0)
    ys.append(h)
    return [(ys[b], ys[b + 1]) for b in range(len(ranges))]


def image_cut(r: dict, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """band_cuts on the row's stored sample (r["path"])."""
    import cv2
    g = cv2.imread(r["path"], cv2.IMREAD_UNCHANGED)
    if g is None:
        raise BandError(f"{r['path']}: not a readable face image")
    if g.ndim == 3:
        g = g[:, :, 0]
    if g.shape[:2] != (r["h"], r["w"]):
        raise BandError(f"{r['path']}: {g.shape[:2]} px, its row says {(r['h'], r['w'])}")
    return band_cuts(g, len(target_lines(r["signs"])), ranges)


def band_rows(r: dict, cut: Callable[[dict, list[tuple[int, int]]], list[tuple[int, int]]]) -> list[dict]:
    """The band rows of a long row: each the row with its band's target, height and crop ("crop": [y0, y1] of the
    stored sample; "band_of": [b, k]); "n_lines" the band's; the face's "dollars" are not carried (they are the whole
    face's)."""
    if "wild" in r:
        raise BandError(f"{r['pid']} {r.get('face')}: a pseudo-labelled row over {MAX_TOKENS} tokens: its wildcard "
                        "positions are the whole face's (FACE_BANDS does not band pseudo rows)")
    lines = target_lines(r["signs"])
    if r.get("n_lines") is not None and r["n_lines"] != len(lines):
        raise BandError(f"{r['pid']} {r.get('face')}: {len(lines)} lines in its target, n_lines {r['n_lines']}")
    rs = band_plan(r["signs"])
    if rs is None:
        raise BandError(f"{r['pid']} {r.get('face')}: no equal-share banding puts every band within {MAX_TOKENS} "
                        "tokens")
    ys = cut(r, rs)
    out = []
    for b, ((i0, i1), (y0, y1)) in enumerate(zip(rs, ys)):
        row = {k: v for k, v in r.items() if k != "dollars"}
        row.update(signs=band_target(lines, i0, i1), n_lines=i1 - i0, h=y1 - y0, crop=[y0, y1], band_of=[b, len(rs)])
        out.append(row)
    return out


def crop(g: np.ndarray | None, r: dict) -> np.ndarray | None:
    """A row's sample as it trains: the band's rows of the stored sample for a band row, else the sample (None, an
    unreadable image, passes through: the caller stops on it)."""
    c = r.get("crop")
    return g if c is None or g is None else g[c[0]:c[1]]


def n_rows(r: dict, bands: str | None) -> int:
    """How many training rows a face row gives, image-free (plannedlineage's count): 0 dropped, 1 kept, k bands under
    FACE_BANDS (a long row no banding fits stops, as it would stop the run: BandError)."""
    why = drop_reason(r)
    if why is None:
        return 1
    if why == SMALL or not bands:
        return 0
    rs = band_plan(r["signs"])
    if rs is None:
        raise BandError(f"{r['pid']} {r.get('face')}: no equal-share banding puts every band within {MAX_TOKENS} "
                        "tokens")
    return len(rs)


def bands_of(meta: dict) -> str | None:
    """The FACE_BANDS a model trained under, from its meta.json "row_filter" (None: long rows dropped, or a model
    trained before the record, when the rule was v0 with long rows dropped). A record this code cannot read stops."""
    rf = meta.get("row_filter")
    if rf is None:
        return None
    lf = rf.get("long_faces")
    if lf == "dropped":
        return None
    v = str(lf).removeprefix("banded ")
    if v not in BANDS or rf.get("rule") != RULE:
        raise BandError(f"meta.json row_filter {rf.get('rule')!r} / long_faces {lf!r}: not a rule this code replays")
    return v


PERIOD_NAME = re.compile(r"[a-z0-9]+")


def parse_periods(v: str | None, n_dirs: int) -> list[str] | None:
    """PERIODS (I-079): None when unset, else one period name per data dir; anything else stops."""
    if v is None:
        return None
    ps = v.split(",")
    if len(ps) != n_dirs or not all(PERIOD_NAME.fullmatch(p) for p in ps):
        raise ConfigError(subject=f"PERIODS={v!r}", reason=f"expected {n_dirs} comma-separated period names "
                                                           "([a-z0-9]+), one per data dir", setting="PERIODS")
    if len(set(ps)) < 2:
        raise ConfigError(subject=f"PERIODS={v!r}", reason="names a single period; leave PERIODS unset to train one "
                                                           "period", setting="PERIODS")
    return ps
