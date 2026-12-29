"""LINE_CUT (IDEAS I-554, an open experiment; F-0215 and notebook/findings/records/2026-12-11_i537-round3.md section 5):
train the face reader on rows whose ink stops mid-row, so that it learns to read the last signs before something unlike
ink. Off (LINE_CUT unset) nothing here runs and training is unchanged.

Two parts, both in this module so the experiment is removed in one place:

1. THE FORCED ALIGNMENT (scripts/data/align_faces.py): the CTC Viterbi path of each training face's target through
   a model's posteriors (the model the run continues, W). FaceCTC flattens its H/16 x W/4 cell grid row-major into one
   sequence (face_ctc.flatten_cells), so the frame a target token is emitted at is a grid cell (row = t // W', col =
   t % W'). The file holds, per face set row, the cell of every target token (<nl> included) or None when the target
   cannot be aligned in the face's frames; it is stamped with the model's face.pt SHA-256 and each row's target.
2. THE CUT (train_face.py LINE_CUT=p_face=P,p_line=Q,align=FILE): on a training face drawn with probability P, each
   target line of two or more signs is drawn with probability Q and cut after a random sign k (1 <= k < n, among the
   k whose every later sign's aligned column lies right of every kept sign's, so the cut separates the kept ink from
   the dropped: a line the alignment wraps onto a second grid row mostly has no such k): the cut is the midpoint
   between the cell centres of the rightmost kept sign and the leftmost dropped one (signs k and k + 1 on a line
   aligned left to right); from it to the right edge, within the line's BAND (band(): its aligned rows +- BAND_ROWS
   grid rows, clipped so it never reaches another line: it stops short of the midpoint row between this line's rows
   and the nearest other line's aligned row above and below, and keeps at least MARGIN_ROWS beyond the line's own
   rows on each side, an image edge counting as room), the sample is replaced by its own Gaussian blur (sigma PITCH / 2, I-537's erase arm: the surface's shading stays, the signs go);
   the line's targets k + 1 .. n are dropped (its <nl> stays). The cut acts on the stored sample before augment_face,
   so the jitter and warps act on the cut sample too, and it draws from a generator of its own (rng: salted apart from
   every other stream), so every other draw, batch and shape is the run's without it.

What is not cut, and is said: a row the alignment could not align (counted in meta.json "line_cut"), a line of one
sign, a line with no eligible k, a line whose clipped band leaves under MARGIN_ROWS above or below its own rows or
whose own rows hold another line's sign (counted in meta.json "line_cut" "lines_skipped_band") (the record's band is +- 2 rows; the clipping is I-554's deviation, measured by band_stats). A training row missing from the file, a file of another model or another target, a
band row (FACE_BANDS) or a sample whose size differs from the aligned one stops the run (rule 4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from cuneiform.errors import ConfigError, MissingInputError, StaleArtifactError
from cuneiform.reader import face_arrays as FA

if TYPE_CHECKING:
    from collections.abc import Callable

SALT = 0x4C435554               # "LCUT": keeps the cut's stream apart from the masks', the warps' and every other one
KEYS = ("p_face", "p_line", "align")
BAND_ROWS = 2                   # the blurred band: the line's aligned grid rows +- this many (16 px each), clipped
MARGIN_ROWS = 1                 # a clipped band must reach this many rows beyond the line's own on each side, else
#                                 the line is not cut (the cut ink above or below its aligned row would stay visible)
SIGMA = FA.PITCH / 2            # I-537's erase blur
CELL_H, CELL_W = 16, 4          # one grid cell in sample pixels (FaceCTC.grid: H/16 x W/4)
ROW_KEY = "line_cut_cells"      # a training row's aligned cells, attached by attach()
FORMAT = "linecut-align v1"


# ---- the setting -----------------------------------------------------------------------------------------------------
def parse(v: str | None) -> dict[str, Any] | None:
    """LINE_CUT: None when unset (training unchanged), else {"p_face", "p_line", "align", "spec"}. Every key once, as
    "p_face=0.3,p_line=0.5,align=data/derived/x.json"; 0 < p <= 1; an unknown or missing key stops (rule 4)."""
    if v is None:
        return None
    bad = ConfigError(subject=f"LINE_CUT={v!r}", reason="expected p_face=P,p_line=Q,align=FILE (every key once; I-554: "
                                                        "0 < P, Q <= 1, FILE the forced alignment "
                                                        "scripts/data/align_faces.py wrote)", setting="LINE_CUT")
    got: dict[str, Any] = {}
    for part in v.split(","):
        k, eq, x = part.strip().partition("=")
        if not eq or k not in KEYS or k in got or not x.strip():
            raise bad
        if k == "align":
            got[k] = x.strip()
            continue
        try:
            got[k] = float(x)
        except ValueError:
            raise bad from None
    if set(got) != set(KEYS) or not (0 < got["p_face"] <= 1 and 0 < got["p_line"] <= 1):
        raise bad
    got["spec"] = f"p_face={got['p_face']:g},p_line={got['p_line']:g},align={got['align']}"
    return got


def spec(cfg: dict[str, Any] | None) -> str | None:
    """The setting's string as given (state.pt / meta.json "line_cut"); None when off."""
    return str(cfg["spec"]) if cfg is not None else None


def rng(seed: int) -> np.random.Generator:
    """The cut's own generator for a loader process whose torch seed is SEED (as face_ctc.mask_rng)."""
    return np.random.default_rng([SALT, int(seed) % 2 ** 63])


# ---- the forced alignment --------------------------------------------------------------------------------------------
def viterbi(logp: np.ndarray, target: list[int], blank: int = 0) -> list[int] | None:
    """The frame of each target token on the best CTC path of TARGET through LOGP (T x V log-probabilities): the first
    frame of the token's run of frames. None when no path exists (T too short for the target and its forced blanks)."""
    T, L = logp.shape[0], len(target)
    if L == 0:
        return []
    ext = np.full(2 * L + 1, blank, np.int64)
    ext[1::2] = target
    S = len(ext)
    lp = logp[:, ext].astype(np.float64)                      # T x S
    skip = np.zeros(S, bool)                                  # s may come from s - 2: a label unlike the one before
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -np.inf
    a = np.full(S, neg)
    a[0], a[1] = lp[0, 0], lp[0, 1]
    back = np.zeros((T, S), np.int8)                          # 0 stay, 1 from s - 1, 2 from s - 2
    for t in range(1, T):
        s1 = np.concatenate(([neg], a[:-1]))
        s2 = np.where(skip, np.concatenate(([neg, neg], a[:-2])), neg)
        stack = np.stack([a, s1, s2])
        k = np.argmax(stack, 0)
        back[t] = k
        a = stack[k, np.arange(S)] + lp[t]
    ends = [S - 1] + ([S - 2] if S > 1 else [])
    s = max(ends, key=lambda e: a[e])
    if not np.isfinite(a[s]):
        return None
    state = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        state[t] = s
        s -= int(back[t, s])
    if state[0] > 1:                                          # a path must start in state 0 or 1
        return None
    first: dict[int, int] = {}
    for t, s in enumerate(state.tolist()):
        if s % 2 == 1 and s not in first:
            first[s] = t
    if len(first) != L:
        return None
    return [first[2 * i + 1] for i in range(L)]


def cells_of(frames: list[int], w_cells: int) -> list[list[int]]:
    """Row-major frames of a face W_CELLS cells wide -> [row, col] cells."""
    return [[t // w_cells, t % w_cells] for t in frames]


def row_key(dir_name: str, r: dict[str, Any]) -> str:
    """A face set row's key in an alignment file: its set's directory name and its file."""
    return f"{dir_name}/{r['file']}"


def signs_sha1(signs: list[str]) -> str:
    return hashlib.sha1("\x1f".join(signs).encode("utf-8")).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entry(signs: list[str], h: int, w: int, cells: list[list[int]] | None, score: float | None) -> dict[str, Any]:
    """One row's record in the file."""
    return {"h": h, "w": w, "signs_sha1": signs_sha1(signs), "cells": cells,
            "emit_logp": None if score is None else round(score, 4)}


def dose(cfg: dict[str, Any], lines: list[int]) -> float:
    """The expected share of the aligned rows' lines of 2+ signs cut in an epoch: p_face x p_line x the cuttable share
    (exact from the cells; the realised cuts are drawn in the loader's worker processes and not summed)."""
    return float(cfg["p_face"]) * float(cfg["p_line"]) * lines[2] / lines[0] if lines[0] else 0.0


def load(f: Path, init_dir: Path | None) -> tuple[dict[str, Any], str]:
    """The alignment file F's rows and the face init's face.pt SHA-256; stops (SystemExit) on a missing file, a run
    with no face init, another format or another model's alignment."""
    if not f.is_file():
        raise MissingInputError(reason=f"LINE_CUT: the alignment {f} is missing (scripts/data/align_faces.py writes it)",
                                path=str(f))
    if init_dir is None:
        raise ConfigError(subject="LINE_CUT", reason="the run continues no face model (face_init_dir); the alignment is "
                                                     "of the init", setting="LINE_CUT")
    doc = json.loads(f.read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise ConfigError(subject="LINE_CUT", reason=f"{f} is not a {FORMAT} file (format {doc.get('format')!r})",
                          setting="LINE_CUT")
    want = file_sha256(Path(init_dir) / "face.pt")
    if doc.get("model_sha256") != want:
        raise StaleArtifactError(subject="LINE_CUT", reason=f"{f} aligns with face.pt SHA-256 "
                                                            f"{doc.get('model_sha256')}, not the face init {init_dir} "
                                                            f"({want})", path=str(f))
    return doc["rows"], want


def attach(rows: list[dict[str, Any]], dir_names: list[str], cfg: dict[str, Any] | None, init_dir: Path | None,
           ) -> dict[str, Any] | None:
    """Load CFG's alignment file and give every training row in ROWS its aligned cells (ROW_KEY; None: unaligned).
    Stops (SystemExit) on a missing file, a file not of the face init the run continues (its face.pt SHA-256), a
    training row it lacks or whose target differs, and a band row. Prints the counts and returns meta.json's
    "line_cut" record; with CFG None (off) does nothing and returns None."""
    if cfg is None:
        return None
    f = Path(cfg["align"])
    table, want = load(f, init_dir)
    missing, stale, aligned, unaligned, lines = [], [], 0, 0, [0, 0, 0]
    for r in rows:
        if r.get("crop") is not None:
            raise ConfigError(subject="LINE_CUT", reason=f"{r['pid']} {r.get('face')} is a band row (FACE_BANDS): bands "
                                                         "are not aligned", setting="FACE_BANDS", ids=(r["pid"],))
        k = row_key(dir_names[r["dir"]], r)
        e = table.get(k)
        if e is None:
            missing.append(k)
            continue
        if e["signs_sha1"] != signs_sha1(r["signs"]):
            stale.append(k)
            continue
        r[ROW_KEY] = e["cells"]
        r[ROW_KEY + "_hw"] = (e["h"], e["w"])
        aligned += e["cells"] is not None
        unaligned += e["cells"] is None
        lines = [a + b for a, b in zip(lines, band_counts(r["signs"], e["cells"]), strict=True)]
    if missing or stale:
        raise StaleArtifactError(subject=f"LINE_CUT: {f}", reason=f"{len(missing)} training rows missing "
                                                                  f"({', '.join(missing[:3])}), {len(stale)} with "
                                                                  f"another target ({', '.join(stale[:3])}): re-run "
                                                                  "align_faces.py",
                                 path=str(f), ids=tuple(missing) + tuple(stale))
    print(f"LINE_CUT {cfg['spec']}: {aligned} training rows aligned, {unaligned} unaligned (trained uncut); lines "
          f"of 2+ signs {lines[0]}, {lines[1]} never cut for their band, {lines[2]} cuttable; expected share of "
          f"lines cut per epoch {dose(cfg, lines):.3f}; "
          f"alignment of {init_dir} (SHA-256 checked)", flush=True)
    return {"spec": cfg["spec"], "p_face": cfg["p_face"], "p_line": cfg["p_line"], "align": cfg["align"],
            "align_sha256": file_sha256(f), "model_sha256": want, "rows_aligned": aligned,
            "rows_unaligned": unaligned, "lines": lines[0], "lines_skipped_band": lines[1], "lines_cuttable": lines[2],
            "expected_cut_share": round(dose(cfg, lines), 4), "band_rows": BAND_ROWS,
            "sigma": SIGMA,
            "rng": "linecut.rng per loader process (no other draw changes)",
            "rule": "cut after a random sign k of a line drawn with p_line on a face drawn with p_face; blur right of "
                    "the midpoint of sign k and the leftmost later sign within the line's rows +- band_rows, clipped "
                    "short of the midpoint to the next line above and below; under margin_rows beyond the line on a "
                    "side: line not cut; targets k+1..n dropped", "margin_rows": MARGIN_ROWS}


# ---- the cut ---------------------------------------------------------------------------------------------------------
def line_tokens(signs: list[str]) -> list[list[int]]:
    """The target's lines: each line's token indices (no <nl>)."""
    out: list[list[int]] = [[]]
    for i, s in enumerate(signs):
        if s == FA.NL:
            out.append([])
        else:
            out[-1].append(i)
    return out


def band(lines: list[list[int]], cells: list[list[int]], i: int) -> tuple[int, int] | None:
    """Line I's blur band in grid rows (lo, hi, both kept): its aligned rows +- BAND_ROWS, clipped at the other lines
    of LINES (non-empty token lists): it stops short of the midpoint row between its own rows and the nearest other
    line's aligned row above and below (a midpoint row belongs to neither line). None (the line is not cut) when
    another line's sign lies within its own rows or the clipped band leaves under MARGIN_ROWS beyond the line's own
    rows on a side (no line on a side: the full BAND_ROWS, an image edge counting as room)."""
    rows = [cells[t][0] for t in lines[i]]
    r0, r1 = min(rows), max(rows)
    other = [cells[t][0] for k, o in enumerate(lines) if k != i for t in o]
    if any(r0 <= x <= r1 for x in other):
        return None
    above, below = [x for x in other if x < r0], [x for x in other if x > r1]
    lo = max(r0 - BAND_ROWS, (max(above) + r0) // 2 + 1) if above else r0 - BAND_ROWS
    hi = min(r1 + BAND_ROWS, -(-(min(below) + r1) // 2) - 1) if below else r1 + BAND_ROWS
    return (lo, hi) if lo <= r0 - MARGIN_ROWS and hi >= r1 + MARGIN_ROWS else None


def cut_points(toks: list[int], cells: list[list[int]]) -> list[int]:
    """The j a line TOKS may be cut at (kept toks[:j]): every dropped sign's column right of every kept sign's."""
    return [j for j in range(1, len(toks)) if min(cells[t][1] for t in toks[j:]) > max(cells[t][1] for t in toks[:j])]


def band_counts(signs: list[str], cells: list[list[int]] | None) -> tuple[int, int, int]:
    """(lines of 2+ signs, those with no band, those plan() can cut: a band and a cut point) of one row (attach()
    sums them into meta.json); (0, 0, 0) unaligned."""
    if cells is None:
        return 0, 0, 0
    lines = [t for t in line_tokens(signs) if t]
    two = [i for i, t in enumerate(lines) if len(t) >= 2]
    banded = [i for i in two if band(lines, cells, i) is not None]
    return len(two), len(two) - len(banded), sum(bool(cut_points(lines[i], cells)) for i in banded)


def band_stats(signs: list[str], cells: list[list[int]]) -> dict[str, Any]:
    """The bands of one aligned face (align_faces.py sums them): lines of 2+ signs ("lines"), those whose unclipped
    +- BAND_ROWS band holds another line's aligned sign ("unclipped_overlap"), those not cut for their band
    ("skipped"), clipped bands holding another line's sign ("clipped_overlap": 0 by construction), the clipped bands'
    rows ("band_rows"), and the row gaps between consecutive lines' spikes ("gaps": next line's first row - this
    line's last)."""
    lines = [t for t in line_tokens(signs) if t]
    st: dict[str, Any] = {"lines": 0, "unclipped_overlap": 0, "skipped": 0, "clipped_overlap": 0, "band_rows": [],
                          "gaps": [min(cells[t][0] for t in b) - max(cells[t][0] for t in a)
                                   for a, b in zip(lines, lines[1:], strict=False)]}
    for i, toks in enumerate(lines):
        if len(toks) < 2:
            continue
        rows = [cells[t][0] for t in toks]
        other = [cells[t][0] for k, o in enumerate(lines) if k != i for t in o]
        st["lines"] += 1
        st["unclipped_overlap"] += any(min(rows) - BAND_ROWS <= x <= max(rows) + BAND_ROWS for x in other)
        b = band(lines, cells, i)
        if b is None:
            st["skipped"] += 1
            continue
        st["clipped_overlap"] += any(b[0] <= x <= b[1] for x in other)
        st["band_rows"].append(b[1] - b[0] + 1)
    return st


def plan(signs: list[str], cells: list[list[int]], cfg: dict[str, Any], g: np.random.Generator,
         ) -> list[tuple[list[int], int, tuple[int, int]]]:
    """The cuts of one face: (the line's token indices, j, its band) with the line kept up to toks[:j]. A line with
    no band (band()) is passed over before its draw. Draws only from G."""
    if g.random() >= cfg["p_face"]:
        return []
    out = []
    lines = [t for t in line_tokens(signs) if t]
    for i, toks in enumerate(lines):
        b = band(lines, cells, i) if len(toks) >= 2 else None
        if b is None or g.random() >= cfg["p_line"]:
            continue
        ks = cut_points(toks, cells)
        if ks:
            out.append((toks, ks[int(g.integers(len(ks)))], b))
    return out


def cut(img: np.ndarray, signs: list[str], cells: list[list[int]],
        cuts: list[tuple[list[int], int, tuple[int, int]]]) -> tuple[np.ndarray, list[str]]:
    """IMG with each cut's band (grid rows lo..hi) blurred right of its midpoint, and SIGNS without the cut lines'
    dropped targets. IMG is not changed in place."""
    if not cuts:
        return img, signs
    h = img.shape[0]
    blur = cv2.GaussianBlur(img, (0, 0), SIGMA)
    out, drop = img.copy(), set()
    for toks, j, (lo, hi) in cuts:
        y0, y1 = max(0, lo * CELL_H), min(h, (hi + 1) * CELL_H)
        x0 = (max(cells[t][1] for t in toks[:j]) + min(cells[t][1] for t in toks[j:])) * CELL_W // 2 + CELL_W // 2
        out[y0:y1, x0:] = blur[y0:y1, x0:]
        drop.update(toks[j:])
    return out, [s for i, s in enumerate(signs) if i not in drop]


def apply(img: np.ndarray, r: dict[str, Any], cfg: dict[str, Any] | None,
          rng_of: Callable[[Callable[[int], np.random.Generator]], np.random.Generator],
          ) -> tuple[np.ndarray, list[str]]:
    """A row's sample and target under LINE_CUT (the row's cells from attach()); CFG None (off, or a val row): the
    two as they are, no generator made. RNG_OF(rng) gives the loader process's cut generator. An unaligned row is
    returned as it is; a sample not of the aligned size stops (ValueError)."""
    if cfg is None:
        return img, r["signs"]
    if ROW_KEY not in r:
        raise ValueError(f"LINE_CUT: {r.get('pid')} {r.get('face')} has no alignment attached (linecut.attach)")
    cells = r[ROW_KEY]
    if cells is None:
        return img, r["signs"]
    if tuple(img.shape[:2]) != tuple(r[ROW_KEY + "_hw"]):
        raise ValueError(f"LINE_CUT: {r.get('pid')} {r.get('face')}: sample {img.shape[:2]} is not the aligned "
                         f"{tuple(r[ROW_KEY + '_hw'])}")
    return cut(img, r["signs"], cells, plan(r["signs"], cells, cfg, rng_of(rng)))
