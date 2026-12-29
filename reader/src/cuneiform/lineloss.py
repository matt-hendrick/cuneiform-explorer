"""Where a read loses gold lines (IDEAS I-221), per line: the scorer's line pairing, which gold lines are lost, and one
cause per lost line. Moved here from 4fd99a9e0e:scripts/studies/line_deficit.py (IDEAS I-224) so the study and the registry's
line tables (cuneiform.registry.database: gold_lines, gold_faces, pred_lines, line_align, scale) use one implementation; the
study's docstring defines the causes.

A gold line is lost when its line recall (matched visible signs / visible signs, under score.score's own alignment) is
below LOST. Causes are tried in the order of `attribute`; the face-level facts it needs (the scale n the read used, the
gold rows and columns of the face, the predicted lines on it and their vertical extent in the crop) come from the
crops and the DETR boxes (line_deficit.py) or from the registry's scale and pred_lines tables (reg.py lostlines)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from . import atf as A
from . import score as S

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

CAUSES = ("a_excluded", "a_no_output", "a_no_output_scale", "b_merged", "f_misread", "b_columns", "d_small", "d_large",
          "d_large_space", "c_top_cut", "c_top_room", "c_bottom_cut", "c_bottom_room", "c_edge_unsupported", "e_short",
          "e_rows", "f_unpaired")
LOST = 0.5          # a gold line is lost when its line recall is below this
SCALE_OK = (0.75, 1.33)
FACES = ("obverse", "reverse")
SPACE_EXTENTS = ("blank", "broken", "traces")     # `$` lines whose rows the gold's line count leaves out


# ------------------------------------------------------------------ per-line facts (pure)

def face_of(surface: str, single: bool) -> str | None:
    """The reader face a gold surface belongs to: obverse/reverse; a lone `@surface a` / `@face a` counts as the
    obverse (as runs.readable_recall); edges, seals, envelopes: None."""
    if surface in FACES:
        return surface
    if single and surface in ("surface", "face"):
        return "obverse"
    return None


def single_surface(lines: Iterable[A.Line]) -> bool:
    """Gold with neither an obverse nor a reverse line (cones, barrels, `@surface a`): its lone surface is the obverse."""
    return not ({"obverse", "reverse"} & {g.surface for g in lines})


def merges(lost: list[int], gold_keys: dict[int, list[str]], gold_vis: dict[int, list[bool]],
           residual: dict[int, list[str]], face_g: dict[int, str | None], face_p: dict[int, str]) -> dict[int, int]:
    """{lost gold line: predicted line} for lost lines whose visible signs are found (>= half, >= 2) in the unmatched
    remainder of a predicted line on the same face. Greedy in gold order; matched signs leave the remainder."""
    res = {p: list(v) for p, v in residual.items()}
    out = {}
    for gi in lost:
        gk, vis = gold_keys[gi], gold_vis[gi]
        nv = sum(vis)
        if nv < 2 or face_g.get(gi) is None:
            continue
        best, bp, bm = 0, None, None
        for p, r in res.items():
            if face_p.get(p) != face_g[gi] or not r:
                continue
            m = S.align_signs(gk, vis, r)
            hit = sum(1 for g, _ in m if vis[g])
            if hit > best:
                best, bp, bm = hit, p, m
        if bp is not None and bm is not None and best >= max(2, math.ceil(nv / 2)):     # set together
            out[gi] = bp
            used = {j for _, j in bm}
            res[bp] = [s for j, s in enumerate(res[bp]) if j not in used]
    return out


def edge_runs(lines_by_col: dict, lost: set[int]) -> dict[int, str]:
    """{gold line: "top"|"bottom"} for unread lines in the run from the first (to the last) line of their face column,
    when that column also has a line outside the set."""
    out = {}
    for seq in lines_by_col.values():
        if all(g in lost for g in seq):
            continue
        for g in seq:
            if g not in lost:
                break
            out[g] = "top"
        for g in reversed(seq):
            if g not in lost:
                break
            out[g] = "bottom"
    return out


def read_long(line: dict) -> bool:
    """Paired with a predicted line of at least half its visible gold signs: found and read (wrongly, if lost)."""
    return line["paired"] and line["pred_signs"] >= 0.5 * line["gv"]


def edge_cause(edge: str, face: dict) -> str:
    """Cut or room at the face's top or bottom edge: the predicted text within one pitch of the crop border, or not.
    A face with no position in the frame asked for (unsupported, registry.coverage.face_facts, I-610) has neither."""
    if face.get("unsupported"):
        return "c_edge_unsupported"
    pitch = face["H"] / max(1, face["n"])
    if edge == "top":
        return "c_top_cut" if face["y0"] is not None and face["y0"] < pitch else "c_top_room"
    return "c_bottom_cut" if face["y1"] is not None and face["H"] - face["y1"] < pitch else "c_bottom_room"


def attribute(line: dict, face: dict | None) -> str:
    """One cause for a lost gold line. line: shown, merged, edge ("top"/"bottom"/None, over unread lines), paired,
    pred_signs, gv. face: n, rows, pred_lines, y0, y1, H, unsupported (None when the face has no crop; unsupported:
    why the face has no position in the frame asked for, its edge cause then c_edge_unsupported, not cut or room)."""
    if not line["shown"]:
        return "a_excluded"
    if face is None:
        return "a_no_output"
    if face["pred_lines"] == 0:
        r = face["n"] / max(1, face["rows"])
        return "a_no_output_scale" if face["rows"] and not SCALE_OK[0] <= r <= SCALE_OK[1] else "a_no_output"
    if line["merged"]:
        return "b_merged"
    if read_long(line):
        return "f_misread"
    if face.get("gold_cols", 1) > 1:
        return "b_columns"
    r = face["n"] / max(1, face["rows"])
    if r < SCALE_OK[0]:
        return "d_small"
    if r > SCALE_OK[1]:
        return "d_large_space" if face.get("space") else "d_large"
    if line["edge"]:
        return edge_cause(line["edge"], face)
    if line["paired"]:
        return "e_short"
    return "e_rows" if face["pred_lines"] < face["rows"] else "f_unpaired"


# ------------------------------------------------------------------ one tablet

def aligned(gold: A.Text, pred: A.Text, sc: S.Score | None = None) -> dict:
    """The scorer's alignment of one tablet, per line: gold keys, visible and matched flags (score()'s own
    gold_flags), the gold line each predicted line is paired with (score()'s own line_pairs), and each predicted
    line's unmatched remainder. SC: score.score(GOLD, PRED, "sign") when the caller has it (cuneiform.strata), else
    it is scored here."""
    sc = S.score(gold, pred, "sign") if sc is None else sc
    gl, pl = S.ordered(gold), S.ordered(pred)
    gk, gvis, gm = defaultdict(list), defaultdict(list), defaultdict(list)
    for gi, _k, key, vis, m in sc.gold_flags:
        gk[gi].append(key); gvis[gi].append(vis); gm[gi].append(m)
    matched_p = defaultdict(set)
    for pi, j, _key, _c, link in sc.pred_flags:
        if link is not None:
            matched_p[pi].add(j)
    pkeys = {j: [x.sign for x in p.signs if x.reading != "x"] for j, p in enumerate(pl)}
    return {"sc": sc, "gl": gl, "pl": pl, "gk": gk, "gvis": gvis, "gm": gm, "pkeys": pkeys,
            "pair_of": {g: p for g, p, _ in sc.line_pairs if g is not None and p is not None},
            "sim_of": {g: s for g, p, s in sc.line_pairs if g is not None and p is not None},
            "residual": {j: [s for k, s in enumerate(v) if k not in matched_p[j]] for j, v in pkeys.items()}}


def line_facts(al: dict, shown: set[str]) -> list[dict]:
    """Per gold line (score order) of one aligned tablet: the face-independent facts `attribute` needs. gv / mv:
    visible and matched visible signs; face: reader face (face_of) or None; shown: its face was given to the reader
    (runs.shown_surfaces' set, the lone-surface rule as readable_recall); lost: line recall < LOST; merged: the
    predicted line its signs were found in (merges) or None; edge: "top" / "bottom" over the unread lines (lost, not
    merged, not read_long) of its face column (edge_runs over every face; a face without a crop never reaches the edge
    test); pred / sim / pred_signs: the paired predicted line, the pairing's similarity and its scored signs."""
    gl, gk, gvis, gm, pkeys, pair_of = (al[k] for k in ("gl", "gk", "gvis", "gm", "pkeys", "pair_of"))
    single = single_surface(gl)
    face_g = {i: face_of(g.surface, single) for i, g in enumerate(gl)}
    face_p = {j: p.surface for j, p in enumerate(al["pl"])}
    gv = {i: sum(gvis[i]) for i in range(len(gl))}
    mv = {i: sum(1 for v, m in zip(gvis[i], gm[i]) if v and m) for i in range(len(gl))}
    lost = [i for i in range(len(gl)) if gv[i] > 0 and mv[i] / gv[i] < LOST]
    mg = merges(lost, gk, gvis, al["residual"], face_g, face_p)
    by_col = defaultdict(list)
    for i in range(len(gl)):
        if face_g[i] is not None and gv[i] > 0:
            by_col[(face_g[i], gl[i].column)].append(i)
    ps = {i: len(pkeys[pair_of[i]]) if i in pair_of else 0 for i in range(len(gl))}
    unread = {i for i in lost if i not in mg and not read_long({"paired": i in pair_of, "pred_signs": ps[i], "gv": gv[i]})}
    edges = edge_runs(by_col, unread)
    lost_set = set(lost)
    out = []
    for i, g in enumerate(gl):
        nm = face_g[i]
        g_shown = g.surface in shown or (nm == "obverse" and "obverse" in shown and single)
        out.append({"idx": i, "key": g.key, "surface": g.surface, "column": g.column, "label": g.label, "span": g.span,
                    "face": nm, "shown": bool(g_shown and nm is not None), "gv": gv[i], "mv": mv[i],
                    "lost": i in lost_set, "merged": mg.get(i), "edge": edges.get(i) if i in unread else None,
                    "pred": pair_of.get(i), "sim": al["sim_of"].get(i), "pred_signs": ps[i]})
    return out


def gold_faces(gold: A.Text) -> dict[str, dict]:
    """{face: gold_lines, rows, cols, space} of the reader faces of a gold text: physical lines (spans), the most in one
    column (the face's rows), the number of columns, and the `$` lines of blank space, broken or traced lines on it
    (atf.dollar_extent), as line_deficit.py counts them."""
    single = single_surface(gold.lines)
    cols: dict[str, Counter] = defaultdict(Counter)
    for g in gold.lines:
        nm = face_of(g.surface, single)
        if nm is not None:
            cols[nm][g.column] += g.span
    out = {}
    for nm in FACES:
        c = cols.get(nm, Counter())
        out[nm] = {"gold_lines": sum(c.values()), "rows": max(c.values()) if c else 0, "cols": len(c),
                   "space": sum(1 for dl in gold.dollars if face_of(dl.surface, single) == nm
                                and A.dollar_extent(dl.text)[0] in SPACE_EXTENTS)}
    return out


def face_rows(gold: A.Text, face: str) -> int:
    """The rows of the face a read names FACE: the most physical lines (spans) in one of its columns, as gold_faces
    counts them (a lone `@surface a` / `@face a` is the obverse), for any surface a read reads (an envelope's under
    its own name). NSCALE=oracle's line count (face_infer): the face is scaled to its line pitch,
    and with columns side by side that is the tallest column's, not the face's lines added up (I-473); 0 = no lines."""
    single = single_surface(gold.lines)
    c: Counter = Counter()
    for g in gold.lines:
        if g.surface == face or face_of(g.surface, single) == face:
            c[g.column] += g.span
    return max(c.values()) if c else 0


def scale_n(boxes: list, height: int, k: float,
            crop: np.ndarray | Callable[[], np.ndarray] | None = None) -> tuple[int | None, str, int]:
    """(n, source, boxes >= .3) of face_infer._n_for under NSCALE=detr, DETR_FALLBACK=est: facectc.detr_n on the DETR
    boxes, else the heuristic on the crop (lineseg.estimate_n). crop: the image, or a function returning it (called
    only for the heuristic); None leaves n None for a face that needs it."""
    from cuneiform.reader import face_arrays as FA
    nb = sum(1 for b in boxes if b[5] >= 0.3)
    n = FA.detr_n(boxes, height, k)
    if n is not None:
        return n, "detr", nb
    if crop is None:
        return None, "est", nb
    from . import lineseg as L
    im = crop if isinstance(crop, np.ndarray) else crop()
    return max(1, L.estimate_n(L.segment(im)[3])), "est", nb


# ------------------------------------------------------------------ pooling

def per100(tabs: list[dict]) -> dict[str, float]:
    """Lost gold lines per 100 gold lines, by cause (the I-221 review's measure). tabs: {gold_lines, lost: [{cause}]}."""
    c = Counter(r["cause"] for t in tabs for r in t["lost"])
    gl = sum(t["gold_lines"] for t in tabs)
    return {k: 100 * c[k] / gl if gl else 0.0 for k in CAUSES}


def excess(bottom: list[dict], rest: list[dict], n: int, rng: np.random.Generator) -> dict[str, dict]:
    """Per cause: lost lines per 100 gold lines in the bottom quarter, in the rest, and bottom minus rest with a 95%
    tablet bootstrap (each group resampled within itself); also over all tablets (a read-to-read comparison that does
    not depend on which tablets fall in the bottom quarter). `a_no_output_all` pools a_no_output and its _scale
    sub-label."""
    def p(ts: list[dict]) -> dict[str, float]:
        d = per100(ts)
        d["a_no_output_all"] = d["a_no_output"] + d["a_no_output_scale"]
        return d
    pb, pr, pa = p(bottom), p(rest), p(bottom + rest)
    draws = []
    for _ in range(n):
        b = [bottom[i] for i in rng.integers(0, len(bottom), len(bottom))]
        r = [rest[i] for i in rng.integers(0, len(rest), len(rest))]
        db, dr = p(b), p(r)
        draws.append({k: db[k] - dr[k] for k in db})
    return {k: {"bottom": round(pb[k], 1), "rest": round(pr[k], 1), "all": round(pa[k], 1),
                "excess": round(pb[k] - pr[k], 1),
                "excess_ci": [round(float(np.percentile([d[k] for d in draws], q)), 1) for q in (2.5, 97.5)]}
            for k in pb}


def quarters(tabs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(bottom quarter, rest) by F1, as line_deficit.py splits a set: a stable sort on f1, ceil(n / 4) at the bottom."""
    tabs = sorted(tabs, key=lambda t: t["f1"])
    q = math.ceil(len(tabs) / 4)
    return tabs[:q], tabs[q:]
