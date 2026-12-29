"""Per-stratum diagnostics of a scored read (IDEAS I-519): where in the gold a read gains or loses, so that a loss in
one stratum cannot hide behind gains elsewhere in a set's one number. Diagnostics, never a gate: the gate stays on
the headline (paired_ci.py's pooled F1).

Every scored read gets runs/<run>/strata.parquet (FILE), written by runs.score_run beside the per-tablet score cache
from the very Score objects the headline is pooled from (no new scoring rule), or afterwards by
scripts/metrics/add_strata.py RUN (the same function, under the gold parse the run was scored with). Like the score
cache it is derived and not in git. One row per (tablet, control, stratum): the counts of that tablet in that stratum,

  g  gold visible signs        m  of them matched (the scorer's alignment)      d / s  deleted / substituted
  p  predicted signs           mp of them credited as matched (precision's numerator, score._credited)
  num, den                     a rate's numerator and denominator (units given per kind below)

control False is the read itself; True is the wrong-tablet control: each tablet's gold scored against the prediction
of the next tablet in pid order (the last against the first), which says what level a stratum reaches by chance.
The file's footer records VERSION, the run, its period, the score stamp of its sign-level scores (scorestamp: a
strata file whose stamp differs from the summary's is stale) and NOTES: each kind that does not apply to the read,
with the reason (never silently left out).

The kinds (KINDS: the metric each is read by, all pooled over tablets):
  all            the whole read (f1): equal to the headline's pooled counts, checked on every write
  surface        the gold surface (miss: I-542's edge-gold recall, as 1 - recall): obverse, reverse, each edge,
                 envelope surfaces, seals, as the gold names them
  pred_surface   the predicted surface (precision: I-542's edge-line precision): the predicted signs on it credited
                 as matched (the gold they match may be on another surface: a line running onto an edge)
  layout         reader faces (obverse, reverse) written in one column or several (miss)
  position       first K / middle / last K of a gold face line (deletion rate; lineends.line_signs, K = POS_K, lines
                 of 2K + 1 visible signs or more, paired at similarity POS_SIM or more: F-0197's population)
  damage         clean, damaged (#), beside a break (next to a gap, an x or a restored sign) (miss;
                 lineends.damage_flags)
  lost_lines     gold lines lost (lineloss.line_facts: line recall < .5), by cause (share: num = the lost lines'
                 visible gold signs, den = the tablet's visible gold signs). Causes, in order: not_read (its surface
                 was given to the reader as no image), empty_surface (read, no predicted line on it), merged (found in
                 another predicted line, lineloss.merges), misread (paired with a line of >= half its signs), other
                 (scale, a cut crop, short or unpaired lines: `reg.py lostlines` splits these with face geometry)
  empty_read     surfaces read (faces_read, edges_read: the guard passed and a scale was set; envelope) whose gold
                 has text, with no predicted line (rate: num = such surfaces, den = read surfaces with gold text;
                 I-542's empty strip)
  unmatched_lines  predicted lines none of whose signs matches gold, by mean sign confidence band (rate: num =
                 lines, den = the tablet's gold lines)
  low_conf_lines predicted lines of mean sign confidence below JUNK_CONF, by predicted surface (obverse, reverse,
                 edge, other: LINE_CLASSES) (rate as above; I-542's junk line)
  frequency      common (the signs that make up COMMON_SHARE of the period's CDLI corpus sign tokens), rare (the
                 rest), outside_vocab (no class of the read's model writes it) (miss; membership by the model's own
                 vocabulary: two models with different vocabularies differ in it)
  face_rows      reader faces by their gold row count (miss)
  line_count     reader faces by predicted lines / gold rows (miss; membership by the read: I-473's scale errors)
  boxes          reader faces by their eBL-DETR boxes >= .3 (miss; fewer than 3: no detector scale, the
                 reader fell back: I-473's few-box faces), for reads at NSCALE=detr

Partial views (a crop showing part of a face) are not a kind: no read records them (I-473 counted them by hand)."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import atf as A
from .paths import script_modules as SM
from . import lineends as LE
from . import lineloss as LL
from .ondisk_vocab import VocabFile
from . import score as S

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

VERSION = "strata-v1"
FILE = "strata.parquet"
SCRIPT = "scripts/metrics/add_strata.py"
FACE_READER = "face_infer.py"     # the reader whose model must have a class vocabulary (vocab.json)
POS_K, POS_SIM = 2, 0.3           # F-0197's line-end population: the last 2 signs, lines paired at >= .3
JUNK_CONF = 0.3                   # I-542's junk line: mean sign confidence below this
CONF_BANDS = ((0.0, 0.3, "<.3"), (0.3, 0.5, ".3-.5"), (0.5, 0.8, ".5-.8"), (0.8, 2.0, ">=.8"))
COMMON_SHARE = 0.9
ROW_BANDS = ((1, 5, "1-5"), (6, 15, "6-15"), (16, 30, "16-30"), (31, 10 ** 6, "31+"))
RATIO_BANDS = ((0.0, 0.7, "under <.7"), (0.7, 1.3, "near .7-1.3"), (1.3, 1e9, "over >1.3"))
BOX_BANDS = ((0, 2, "<3 (no detector scale)"), (3, 19, "3-19"), (20, 10 ** 9, "20+"))
DETR_MIN_SCORE = 0.3
LOST_CAUSES = ("not_read", "empty_surface", "merged", "misread", "other")
EDGES = ("top", "bottom", "left", "right")
LINE_CLASSES = ("obverse", "reverse", "edge", "other")     # low_conf_lines' predicted surfaces


def line_class(surface: str) -> str:
    """low_conf_lines' class of a predicted line's SURFACE: obverse, reverse, edge (top, bottom, left, right), other."""
    return surface if surface in LL.FACES else "edge" if surface in EDGES else "other"
COUNTS = ("g", "m", "d", "s", "p", "mp", "num", "den")
SCHEMA = (("pid", "string"), ("control", "bool_"), ("kind", "string"), ("value", "string"),
          *((c, "int64") for c in COUNTS))
# kind -> metric: f1, precision (higher is better), miss (1 - m / g), deletion (d / g), rate / share (num / den; lower is better)
KINDS = {"all": "f1", "surface": "miss", "pred_surface": "precision", "layout": "miss", "position": "deletion", "damage": "miss",
         "lost_lines": "share", "empty_read": "rate", "unmatched_lines": "rate", "low_conf_lines": "rate",
         "frequency": "miss", "face_rows": "miss", "line_count": "miss", "boxes": "miss"}
# what a stratum's size counts: gold signs, predicted signs, or the rate's units
UNIT = {"f1": "g", "miss": "g", "deletion": "g", "precision": "p", "rate": "den", "share": "den"}
# kinds whose membership depends on the read, not only on the gold: two reads' strata of these hold different signs
BY_READ = {"line_count": "a face's band is its predicted line count over its gold rows",
           "frequency": "outside_vocab is by each read's model vocabulary",
           "boxes": "a face's band is the detector boxes of the read's DETR inputs"}
# kinds the wrong-tablet control is read for (the matching ones; the line and surface counts are not chance levels)
CONTROLLED = ("all", "surface", "pred_surface", "layout", "position", "damage", "frequency", "face_rows")


class StrataError(SystemExit):
    """What stops a strata computation or comparison: a missing input (rule 4), said in plain words."""


# ------------------------------------------------------------------ the inputs of one read

@dataclass
class Context:
    """What the strata of one read need beyond its gold and predictions: the sign sets of the frequency bands (None:
    not applicable, NOTES says why), the DETR box counts per (pid, face) (None: not applicable), and the notes."""
    vocab: frozenset[str] | None = None
    common: frozenset[str] | None = None
    boxes: dict[tuple[str, str], int | None] | None = None
    notes: dict[str, str] = field(default_factory=dict)
    period: str | None = None


def band(x: float, bands: Sequence[tuple[float, float, str]]) -> str:
    """The label of the first of BANDS (lo, hi, label) with lo <= x < hi (the integer bands: lo <= x <= hi)."""
    for lo, hi, lab in bands:
        if lo <= x < hi or (isinstance(lo, int) and isinstance(hi, int) and lo <= x <= hi):
            return lab
    raise ValueError(f"{x} is in no band of {bands}")


def read_surfaces(pred: dict[str, Any], shown: set[str]) -> set[str]:
    """The surfaces a reader was given an image of: SHOWN (runs.shown_surfaces: the faces), the edge strips it read
    (edges_read: the guard passed and a scale was set) and the envelope surfaces it read."""
    env = pred.get("envelope") or {}
    return {str(s) for s in (*shown, *(pred.get("edges_read") or ()), *(env.get("read") or ()))}


def model_signs(vocab_tokens: Iterable[str], parse: Callable[[dict[str, Any]], A.Text]) -> frozenset[str]:
    """The gold sign names a model can write: each class token of its vocabulary parsed as the scorer parses a
    predicted line (PARSE: RunGold.prediction)."""
    from . import writing as WR
    toks = [WR.class_token(t) for t in vocab_tokens if t and not t.startswith("<")]
    lines = [{"surface": "obverse", "column": "0", "label": str(i), "atf": t, "conf": 1.0} for i, t in enumerate(toks)]
    t = parse({"pid": "P000000", "lines": lines})
    return frozenset(x.sign for ln in t.lines for x in ln.signs)


# ------------------------------------------------------------------ one tablet

G, M, D, SUB, P, MP, NUM, DEN = range(len(COUNTS))
Counts = dict[tuple[str, str], np.ndarray]
Item = tuple[str, A.Text, A.Text, S.Score, set[str]]      # (pid, gold, prediction, its sign-level Score, read surfaces)


def _mean_conf(ln: A.Line) -> float:
    cs = [x.conf for x in ln.signs if x.reading != "x" and x.conf is not None]
    if cs:
        return sum(cs) / len(cs)
    if ln.conf is None:
        raise StrataError(f"predicted line {ln.key} has no confidence: the strata need one (score.load_prediction)")
    return ln.conf


@dataclass
class _Tablet:
    """One tablet's lines in the scorer's order and the facts the kinds share."""
    gold: A.Text
    pred: A.Text
    sc: S.Score
    gl: list[A.Line] = field(init=False)
    pl: list[A.Line] = field(init=False)
    single: bool = field(init=False)
    face_of: list[str | None] = field(init=False)
    pred_on: Counter[str] = field(init=False)
    face_pred: dict[str, int] = field(init=False)
    bands: dict[str, dict[str, str]] = field(default_factory=dict)     # _face_bands, set by _gold_side
    dmg: dict[int, list[bool]] = field(default_factory=dict)           # lineends.damage_flags per gold line

    def __post_init__(self) -> None:
        self.gl, self.pl = S.ordered(self.gold), S.ordered(self.pred)
        self.single = LL.single_surface(self.gl)
        self.face_of = [LL.face_of(g.surface, self.single) for g in self.gl]
        self.pred_on = Counter(p.surface for p in self.pl)
        self.face_pred = {nm: self.pred_on.get(nm, 0) for nm in LL.FACES}
        if self.single:
            self.face_pred["obverse"] = sum(self.pred_on.get(s, 0) for s in ("obverse", "surface", "face"))


def _face_bands(t: _Tablet, ctx: Context, pid: str) -> dict[str, dict[str, str]]:
    """{reader face: {kind: band}} of the face kinds: layout, face_rows, line_count, boxes (with ctx.boxes)."""
    cols: dict[str, set[str]] = defaultdict(set)
    for nm, g in zip(t.face_of, t.gl):
        if nm is not None:
            cols[nm].add(g.column)
    out: dict[str, dict[str, str]] = {}
    for nm, f in LL.gold_faces(t.gold).items():
        if not f["rows"]:
            continue
        out[nm] = {"face_rows": band(f["rows"], ROW_BANDS), "line_count": band(t.face_pred[nm] / f["rows"], RATIO_BANDS),
                   "layout": "multi_column" if len(cols[nm]) > 1 else "single_column"}
        if ctx.boxes is not None:
            nb = ctx.boxes.get((pid, nm))
            out[nm]["boxes"] = "no DETR file" if nb is None else band(nb, BOX_BANDS)
    return out


def _sign_keys(t: _Tablet, ctx: Context, gi: int, k: int, key: str) -> list[tuple[str, str]]:
    """The strata one visible gold sign (line GI, scored sign K, sign name KEY) counts in."""
    g = t.gl[gi]
    x = LE.scored_signs(g)[k]
    keys = [("all", "all"), ("surface", g.surface),
            ("damage", "damaged" if x.status == "damaged" else "beside_break" if t.dmg[gi][k] else "clean")]
    if ctx.vocab is not None and ctx.common is not None:
        keys.append(("frequency", "outside_vocab" if key not in ctx.vocab else
                     "common" if key in ctx.common else "rare"))
    nm = t.face_of[gi]
    return keys + ([(kind, b) for kind, b in t.bands.get(nm, {}).items()] if nm is not None else [])


def _gold_side(out: Counts, t: _Tablet, ctx: Context, pid: str) -> None:
    """Every visible gold sign (score.gold_flags: (gold line, sign index, sign, visible, matched)) into its strata."""
    t.bands = _face_bands(t, ctx, pid)
    t.dmg = {i: LE.damage_flags(g) for i, g in enumerate(t.gl)}
    for gi, k, key, vis, mt in t.sc.gold_flags:
        if gi is None or not vis:
            continue
        for kv in _sign_keys(t, ctx, gi, k, key):
            out[kv][G] += 1
            out[kv][M] += mt


def _pred_side(out: Counts, t: _Tablet) -> Counter[int]:
    """Precision's counts (score.pred_flags: (pred line, sign index, sign, conf, gold link)) by predicted surface;
    returns the matched signs per predicted line."""
    vis_of = {(gi, k): vis for gi, k, _key, vis, _m in t.sc.gold_flags}
    matched: Counter[int] = Counter()
    for pi, _j, _key, _c, link in t.sc.pred_flags:
        credited = link is not None and (S.PRECISION_CREDITS_RESTORED or vis_of[link])
        for kv in (("all", "all"), ("pred_surface", t.pl[pi].surface)):
            out[kv][P] += 1
            out[kv][MP] += credited
        matched[pi] += link is not None
    return matched


def _check_totals(out: Counts, sc: S.Score, pid: str) -> None:
    got = out[("all", "all")][[G, M, P, MP]].tolist()
    if got != [sc.gold_visible, sc.matched_visible, sc.pred_signs, sc.matched_pred]:
        raise AssertionError(f"{pid}: strata totals {got} differ from the score's "
                             f"{[sc.gold_visible, sc.matched_visible, sc.pred_signs, sc.matched_pred]}")


def _pred_lines(out: Counts, t: _Tablet, matched: Counter[int]) -> None:
    """Predicted lines: unmatched (no sign matched) by confidence band; low confidence by surface class. Every tablet
    carries the denominator (its gold lines), lines or none."""
    for pi, ln in enumerate(t.pl):
        c = _mean_conf(ln)
        if matched[pi] == 0:
            out[("unmatched_lines", band(c, CONF_BANDS))][NUM] += 1
        if c < JUNK_CONF:
            out[("low_conf_lines", line_class(ln.surface))][NUM] += 1
    for kind, vals in (("unmatched_lines", [b[2] for b in CONF_BANDS]), ("low_conf_lines", LINE_CLASSES)):
        for v in vals:
            out[(kind, v)][DEN] = len(t.gl)


def _positions(out: Counts, t: _Tablet) -> None:
    """Position in the line: paired gold face lines at similarity >= POS_SIM, 2K + 1 visible signs or more."""
    for gi, pi, sim in t.sc.line_pairs:
        if gi is None or pi is None or sim < POS_SIM or t.face_of[gi] is None:
            continue
        for x in LE.line_signs(t.gl[gi], t.pl[pi]):
            pos = LE.position(x.index, x.n, POS_K)
            if pos is None:
                break
            r = out[("position", pos)]
            r[G] += 1
            r[M] += x.op == "M"
            r[D] += x.op == "D"
            r[SUB] += x.op == "S"


def _empty_reads(out: Counts, t: _Tablet, read: set[str]) -> None:
    """Read surfaces whose gold has text, and those of them with no predicted line."""
    gold_vis: Counter[str] = Counter()
    for gi, _k, _key, vis, _m in t.sc.gold_flags:
        if gi is not None and vis:
            gold_vis[t.gl[gi].surface] += 1
    for surf in sorted(read):
        if surf == "obverse" and t.single:
            has = sum(n for s, n in gold_vis.items() if LL.face_of(s, True) == "obverse")
            n_pred = t.face_pred["obverse"]
        else:
            has, n_pred = gold_vis.get(surf, 0), t.pred_on.get(surf, 0)
        if has:
            out[("empty_read", surf)][DEN] += 1
            out[("empty_read", surf)][NUM] += n_pred == 0


def _lost_lines(out: Counts, t: _Tablet, read: set[str]) -> None:
    """Whole gold lines lost (lineloss.line_facts), their visible signs by cause (LOST_CAUSES). Every tablet carries
    the denominator (its visible gold signs), lost lines or none."""
    for f in LL.line_facts(LL.aligned(t.gold, t.pred, t.sc), read):
        if not f["lost"]:
            continue
        shown = f["shown"] or (f["face"] is None and f["surface"] in read)
        on_surface = t.face_pred[f["face"]] if f["face"] is not None else t.pred_on.get(f["surface"], 0)
        long_read = LL.read_long({**f, "paired": f["pred"] is not None})
        cause = ("not_read" if not shown else "empty_surface" if on_surface == 0 else
                 "merged" if f["merged"] is not None else "misread" if long_read else "other")
        out[("lost_lines", cause)][NUM] += f["gv"]
    for cause in LOST_CAUSES:
        out[("lost_lines", cause)][DEN] = t.sc.gold_visible


def tablet_rows(item: Item, ctx: Context, control: bool = False) -> Counts:
    """{(kind, value): counts (COUNTS' order)} of one tablet, ITEM (pid, gold, prediction, its Score from
    score.score at the sign level, the surfaces the reader was given: read_surfaces): the Score's alignment is
    reused, nothing is scored again. CTX: the read's context. CONTROL: a wrong-tablet pairing (the prediction and
    read surfaces of another tablet), counted for the CONTROLLED kinds only (the lost lines cost the most)."""
    pid, gold, pred, sc, read = item
    out: Counts = defaultdict(lambda: np.zeros(len(COUNTS), np.int64))
    t = _Tablet(gold, pred, sc)
    _gold_side(out, t, ctx, pid)
    matched = _pred_side(out, t)
    _check_totals(out, sc, pid)
    _positions(out, t)
    if control:
        return {k: v for k, v in out.items() if k[0] in CONTROLLED}
    _pred_lines(out, t, matched)
    _empty_reads(out, t, read)
    _lost_lines(out, t, read)
    return dict(out)


# ------------------------------------------------------------------ one read

def run_rows(items: Sequence[Item], ctx: Context,
             score: Callable[[A.Text, A.Text], S.Score] = lambda g, p: S.score(g, p, "sign")) -> list[tuple[Any, ...]]:
    """The rows of one read: ITEMS (pid, gold, prediction, its sign-level Score, read surfaces) in any order; the
    wrong-tablet control scores each gold against the next tablet's prediction in pid order (SCORE)."""
    items = sorted(items, key=lambda t: t[0])
    rows: list[tuple[Any, ...]] = []
    for i, (pid, gold, pred, sc, read) in enumerate(items):
        pairs: list[tuple[bool, Item]] = [(False, (pid, gold, pred, sc, read))]
        if len(items) > 1:
            _p, _g, p2, _sc, read2 = items[(i + 1) % len(items)]
            pairs.append((True, (pid, gold, p2, score(gold, p2), read2)))
        for control, it in pairs:
            for (kind, value), c in tablet_rows(it, ctx, control).items():
                rows.append((pid, control, kind, value, *map(int, c)))
    return rows


def write_scored(rd: Path | None, scored: dict[tuple[str, str], tuple[A.Text, A.Text, S.Score, dict[str, Any]]],
                 shown: Callable[[str, dict[str, Any]], set[str]], out: dict[str, Any],
                 under: tuple[str, str, str | None]) -> None:
    """runs.score_run's call: the strata file of the read in RD from the Scores score_run pooled (SCORED: {(level,
    pid): (gold, prediction, Score, the raw prediction)}; the sign level's are used; SHOWN(pid, raw):
    runs.shown_surfaces), stamped with the sign level's score stamp (OUT: score_run's summary; UNDER: the gold parse,
    gold revision and gold set). Nothing when RD is None (score_run wrote no files) or no sign level was scored."""
    from . import scorestamp as STP
    if rd is None or "sign" not in out:
        return
    items = [(pid, g, p, sc, read_surfaces(raw, shown(pid, raw)))
             for (lvl, pid), (g, p, sc, raw) in scored.items() if lvl == "sign"]
    ctx = context(rd, [it[0] for it in items], lambda d: S.load_prediction(d, under[0]))
    write(rd, run_rows(items, ctx), footer(ctx, STP.score_stamp(*under, out["sign"]["per_tablet"])))


def write(run_dir: Path, rows: list[tuple[Any, ...]], meta: dict[str, Any]) -> Path:
    """ROWS as RUN_DIR/strata.parquet (atomic), META in its footer (with VERSION)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    f = Path(run_dir) / FILE
    cols = list(zip(*rows)) if rows else [[] for _ in SCHEMA]
    tab = pa.table({n: pa.array(list(v), type=getattr(pa, t)()) for (n, t), v in zip(SCHEMA, cols)})
    md = {"version": VERSION, **{k: json.dumps(v) for k, v in meta.items()}}
    tab = tab.replace_schema_metadata(md)
    tmp = f.with_name(f"{f.name}.tmp{os.getpid()}")
    pq.write_table(tab, tmp, compression="zstd")
    tmp.replace(f)
    return f


def read(run_dir: Path) -> tuple[Any, dict[str, Any]] | None:
    """(the rows as a DataFrame, the footer's metadata) of RUN_DIR's strata file; None when there is none."""
    import pyarrow.parquet as pq
    f = Path(run_dir) / FILE
    if not f.is_file():
        return None
    t = pq.read_table(f)
    md = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
    meta = {k: (v if k == "version" else json.loads(v)) for k, v in md.items()}
    return t.to_pandas(), meta


# ------------------------------------------------------------------ the run's context

def sign_counts(period: str) -> tuple[Counter[str], dict[str, Any]]:
    """The visible sign counts of PERIOD's texts in the CDLI corpus (cuneiform.corpus, the default snapshot; the
    period's catalogue names, cuneiform.periods), parsed under the current gold parse, cached in
    <data>/derived/strata_sign_counts.json per (period, snapshot, gold parse); (counts, what they were counted from)."""
    from . import corpus as C, periods as PE
    from .evalsets import data_dir
    snap = C.snapshot_name()
    key = f"{period}|{snap}|{A.GOLD_PARSE}"
    f = data_dir() / "derived" / "strata_sign_counts.json"
    have = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if key not in have:
        names = set(PE.get(period).cdli)
        cat, tx = C.catalogue(), C.texts()
        c: Counter[str] = Counter()
        n = 0
        opts = A.gold_parse_options(A.GOLD_PARSE)
        for p, text in tx.items():
            if cat.get(p, {}).get("period") not in names:
                continue
            n += 1
            for ln in A.parse(text, p, **opts).lines:
                c.update(x.sign for x in ln.signs if x.visible and x.reading != "x")
        have = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}    # another process may have added
        have[key] = {"period": period, "snapshot": snap, "gold_parse": A.GOLD_PARSE, "texts": n, "counts": dict(c)}
        tmp = f.with_name(f"{f.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(have, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(f)
    rec = have[key]
    return Counter(rec["counts"]), {k: rec[k] for k in ("period", "snapshot", "gold_parse", "texts")}


def common_signs(counts: Counter[str], share: float = COMMON_SHARE) -> frozenset[str]:
    """The most frequent signs of COUNTS that together make up SHARE of its tokens (the sign that crosses it
    included)."""
    total, run, out = sum(counts.values()), 0, set()
    for s, n in counts.most_common():
        if run >= share * total:
            break
        out.add(s)
        run += n
    return frozenset(out)


def context(run_dir: Path, pids: Sequence[str], parse: Callable[[dict[str, Any]], A.Text]) -> Context:
    """The Context of the read in RUN_DIR (its config.json: the model, the DETR inputs; its set: the period). A
    recorded input that is missing stops (the model's vocab.json, the DETR_DIR); what a read does not have (no model
    recorded, no period, not read at NSCALE=detr) makes its kind not applicable, with the reason in the notes."""
    from . import ondisk as OD, runwords as RW
    from .evalsets import repo_path
    cf = Path(run_dir) / "config.json"
    cfg = OD.RunConfig.read(cf).as_dict() if cf.is_file() else {}
    ctx = Context()
    model = cfg.get("model")
    period, how = RW.period_of_run(Path(run_dir)) if model else (None, "no model")
    ctx.period = period
    if not model:
        ctx.notes["frequency"] = "not applicable: the read records no model (config.json), so no vocabulary"
    elif period is None:
        ctx.notes["frequency"] = f"not applicable: the read's period is not known ({how})"
    else:
        vf = repo_path(str(model)) / "vocab.json"
        script = str(cfg.get("script") or "")
        if not vf.is_file() and not SM.script_of(script).endswith(FACE_READER):
            ctx.notes["frequency"] = (f"not applicable: a read by {script or 'an unrecorded script'} of {model}, "
                                      "which has no class vocabulary (vocab.json)")
        elif not vf.is_file():
            raise StrataError(f"{Path(run_dir).name}: its model {model} has no {vf} (the frequency bands' vocabulary): "
                              "restore the model folder")
        else:
            ctx.vocab = model_signs(VocabFile.read(vf), parse)
            counts, src = sign_counts(period)
            ctx.common = common_signs(counts)
            ctx.notes["frequency_source"] = (f"common: the {len(ctx.common)} signs making up {COMMON_SHARE:.0%} of "
                                             f"the {src['texts']} {period} texts' sign tokens (CDLI {src['snapshot']},"
                                             f" gold parse {src['gold_parse']}); vocabulary {model}")
    env = cfg.get("env") or {}
    if cfg.get("scale") != "detr" or not env.get("DETR_DIR"):
        ctx.notes["boxes"] = "not applicable: not read at NSCALE=detr (no detector boxes)"
    else:
        dd = repo_path(env["DETR_DIR"])
        if not dd.is_dir():
            raise StrataError(f"{Path(run_dir).name}: DETR_DIR {env['DETR_DIR']} is not on disk ({dd}): the few-box "
                              "strata need it")
        ctx.boxes = {}
        for pid in pids:
            for nm in LL.FACES:
                jf = dd / f"{pid}_{nm[0]}.json"
                ctx.boxes[(pid, nm)] = (sum(1 for b in json.loads(jf.read_text(encoding="utf-8"))["boxes"]
                                            if b[5] >= DETR_MIN_SCORE) if jf.is_file() else None)
    ctx.notes["partial_views"] = "not a kind: no read records a partial view of a face (I-473 counted them by hand)"
    return ctx


def footer(ctx: Context, stamp: str) -> dict[str, Any]:
    return {"period": ctx.period, "scored_sign": stamp, "notes": ctx.notes,
            "pos_k": POS_K, "pos_sim": POS_SIM, "junk_conf": JUNK_CONF}
