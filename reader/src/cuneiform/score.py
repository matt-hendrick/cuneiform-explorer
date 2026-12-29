"""Scoring harness: machine reading vs expert gold.

Prediction format (JSON), one per tablet:
{
  "pid": "P123456",
  "reader": "...",                          # the reader that wrote it (names an exception below)
  "lines": [
     {"surface": "obverse", "column": "0", "label": "1",   # surface required
      "atf": "1(disz) udu niga x [...]",   # C-ATF; '?' marks uncertain sign, '#' damaged
      "conf": 0.8,                          # line confidence (required)
      "sign_conf": [0.9, 0.9, 0.6, ...]     # optional, one per non-gap sign
     }, ...]
}
Strict by default (IDEAS I-459, rule 4): a line with no surface or no confidence stops load_prediction; the
exceptions are named, each with its reason (NO_LINE_CONF_READERS). Sign confidence if not given: the line's
confidence, times 0.5 for a '?' sign, times 0.85 for '#'.

Metrics (all at two levels: 'sign' = OSL sign identity, 'reading' = value as written):
  precision  matched pred signs / pred signs (x and gaps excluded); a pred sign that
             matches a *restored* gold sign counts as correct (PRECISION_CREDITS_RESTORED: the
             measurement of record's definition until the next measurement revision)
  recall     matched gold-visible signs / gold-visible signs
  cer        char edit distance / gold length on visible-text strings
  chrf       sacrebleu chrF on line-joined strings
  fabrication_rate  confident (>=0.5) pred lines whose best gold counterpart has
             sign similarity < 0.25, / confident pred lines
  calibration precision at coverage 10..100% when keeping highest-confidence signs
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from rapidfuzz.distance import Levenshtein
from sacrebleu.metrics import CHRF

from . import atf as A

SURFACE_ORDER = ["obverse", "bottom", "reverse", "top", "left", "right"]

# The scorer's named exceptions (IDEAS I-459, rule 4: no silent default), each with its reason.
#
# Readers whose predictions carry no line confidence (by the prediction's "reader" field). Their lines take
# ASSUMED_LINE_CONF, which moves only the confidence measures (calibration, fabrication's confident lines, confident
# wrong signs), never precision, recall or F1. Any other prediction with a line missing its confidence stops.
NO_LINE_CONF_READERS: dict[str, str] = {
    "nabuocr": "NabuOCR, a third-party reader (scripts/ext/nabuocr_to_run.py), outputs no confidence at all; its runs "
               "of record (ur3-t150, mb-test, ob-genres, ob-tierb .nabuocr.default) are scored with the line "
               "confidence they were recorded under",
    "traccerr-v3": "TRACCERR, a third-party vision-language reader (scripts/ext/traccerr_to_run.py), answers with text "
                   "only, no confidence",
    "composite-pseudo": "scripts/data/composite_pseudo.py scores composite pseudo-label targets (pred_of), text "
                        "that has no confidence; it reads only the sign counts",
}
ASSUMED_LINE_CONF = 0.7         # the line confidence of a NO_LINE_CONF_READERS line (the scorer's value since 2026-11)

# Precision credits a predicted sign aligned to a gold sign the editor restored ([...]) as correct: the definition of
# every recorded number. The strict definition (only matches to visible gold signs count; sign F1 -.001 to -.002 on
# the reads of record) waits for the next measurement revision (the set catalogue's open revision rev1; IDEAS I-448:
# one revision per release, never mid-stream; I-459). The flip is this constant, stamped with the revision.
PRECISION_CREDITS_RESTORED: bool = True


class PredictionError(ValueError):
    """A prediction the strict scorer refuses (load_prediction): a line with no surface or no confidence."""


def conf_of(x: A.Sign, pid: str, key: str) -> float:
    """Predicted sign X's confidence (line KEY of tablet PID). A sign without one (a Text not read by load_prediction)
    stops: the scorer assumes no confidence (I-459)."""
    if x.conf is None:
        raise PredictionError(f"{pid}: a sign of predicted line {key} has no confidence (score a prediction read by "
                              "load_prediction; I-459)")
    return x.conf


# ------------------------------------------------------------------ loading

def load_prediction(d: dict | str, gold_parse: str, *, require_sign_conf: bool = False) -> A.Text:
    """The prediction D (a pred.json dict or its JSON text) parsed for scoring. Every line must name its surface and
    its confidence ("conf"); a line missing either raises PredictionError (IDEAS I-459), except the line confidence of
    a reader in NO_LINE_CONF_READERS, which takes ASSUMED_LINE_CONF. GOLD_PARSE (required, no default: rule 4): the
    gold parse whose tokenize options read the lines, the version the gold it is scored against is read under
    (runs.RunGold.version, or RunGold.prediction), so a run scored under v4 re-scores the same under v4: its
    predictions' `35(disz)` stays one sign (IDEAS I-524). A prediction scored against today's gold passes
    atf.GOLD_PARSE. Calibration requires the reader's sign confidences. Ordinary scoring can estimate them from
    the line when they are absent or misaligned."""
    if isinstance(d, str):
        d = json.loads(d)
    opts = token_options(gold_parse)
    t = A.Text(pid=d.get("pid", ""))
    reader = d.get("reader")
    for i, L in enumerate(d.get("lines", [])):
        raw = L.get("atf", "")
        toks = A.tokenize(raw, **opts)
        surface = L.get("surface")
        if not isinstance(surface, str) or not surface.strip():
            raise PredictionError(f"{t.pid or 'prediction'} line {i} ({raw[:40]!r}): no surface ({surface!r}); the "
                                  "scorer orders and pairs lines by surface and assumes none (I-459)")
        lc = L.get("conf")
        if lc is None:
            if reader not in NO_LINE_CONF_READERS:
                raise PredictionError(
                    f"{t.pid or 'prediction'} line {i} ({raw[:40]!r}): no line confidence (\"conf\"), and reader "
                    f"{reader!r} is not one of score.NO_LINE_CONF_READERS ({', '.join(NO_LINE_CONF_READERS)}) (I-459)")
            lc = ASSUMED_LINE_CONF
        lc = float(lc)
        sc = L.get("sign_conf")
        # recover per-token uncertainty markers from the raw string
        marks = _marks(raw, opts)
        signs = [tok for tok in toks if isinstance(tok, A.Sign)]
        required_for = f"{t.pid or 'prediction'} line {i}" if require_sign_conf and signs else None
        per_sign = _confs_per_sign(raw, sc, len(signs), opts, required_for)
        for si, tok in enumerate(signs):
            if per_sign is not None:
                tok.conf = per_sign[si]
            else:
                m = marks[si] if si < len(marks) else ""
                tok.conf = lc * (0.5 if "?" in m else 1.0) * (0.85 if "#" in m else 1.0)
        t.lines.append(A.Line(surface, str(L.get("column", "0")),
                              str(L.get("label", "")), raw, toks, lc))
    return t


CONF_MISMATCH: list[str] = []   # predicted lines whose sign_conf fits neither their tokens nor their signs


def token_options(gold_parse: str) -> dict[str, bool]:
    """atf.tokenize's options of gold parse GOLD_PARSE (atf.GOLD_PARSES less parse's own dollar_surfaces; an unknown
    version stops)."""
    opts = A.gold_parse_options(gold_parse)
    opts.pop("dollar_surfaces")
    return opts


def _confs_per_sign(raw: str, sc: list | None, n_signs: int, opts: dict[str, bool],
                    required_for: str | None) -> list[float] | None:
    """One confidence per sign of a predicted line. Readers write one confidence per space-separated token; a token
    the tokenizer drops (e.g. a lexical marker `&` or `=` emitted by a model trained on old targets) takes its
    confidence with it, and a token that yields several signs gives each the same confidence. A list that fits
    neither the tokens nor the signs (old VLM-era runs mixed conventions) gets the line-level estimate instead, and
    the line is recorded in CONF_MISMATCH, which score_run reports (rule 4: never silently misaligned). OPTS: the
    tokenize options the line was read with (token_options)."""
    if required_for is not None and (not isinstance(sc, list) or not sc or
                                     any(type(c) not in (int, float) or not 0 <= c <= 1 for c in sc)):
        raise PredictionError(f"{required_for}: missing or invalid sign_conf for calibration")
    if sc is None or not sc:
        return None
    words = raw.split()
    if len(sc) == len(words):
        out = []
        for w, c in zip(words, sc):
            out += [float(c)] * sum(isinstance(t, A.Sign) for t in A.tokenize(w, **opts))
        if len(out) == n_signs:
            return out
    if len(sc) == n_signs:
        return [float(c) for c in sc]
    if required_for is not None:
        raise PredictionError(f"{required_for}: sign_conf fits neither tokens nor signs")
    CONF_MISMATCH.append(raw)       # counted and reported by runs.score_run (never silent, rule 4)
    return None


def _marks(raw: str, opts: dict[str, bool]) -> list[str]:
    """Damage/uncertainty marks per sign, in the same order tokenize() emits signs under OPTS (token_options)."""
    # '#' survives tokenize() as status 'damaged'; '?' is dropped, so detect it with a letters-only
    # sentinel ('_' would be stripped as a logogram marker). If the sentinel pass ever disagrees with
    # the plain pass on sign count, return no marks rather than misaligned ones.
    plain = [t for t in A.tokenize(raw, **opts) if isinstance(t, A.Sign)]
    sent = [t for t in A.tokenize(raw.replace("?", "QQQ"), **opts) if isinstance(t, A.Sign)]
    if len(sent) != len(plain):
        return []
    return [("?" if "qqq" in s.reading.lower() else "") + ("#" if p.status == "damaged" else "")
            for p, s in zip(plain, sent)]


# ------------------------------------------------------------------ alignment

def _seq(line: A.Line, level: str) -> list[str]:
    out = []
    for s in line.signs:
        if s.status == "omitted":
            continue
        if s.reading == "x":
            continue
        out.append(s.sign if level == "sign" else s.reading)
    return out


def _sim(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 1.0
    return 1 - Levenshtein.distance(a, b) / max(len(a), len(b))


def ordered(t: A.Text) -> list[A.Line]:
    """A text's lines in the scorer's surface order: the lists Score.line_pairs' indices refer to (for studies that
    read the scorer's alignment line by line)."""
    def k(iL: tuple[int, A.Line]) -> tuple[int, int]:
        i, L = iL
        if not L.surface or not L.surface.strip():      # gold always has one (atf.parse), a loaded prediction too
            raise PredictionError(f"{t.pid}: line {L.label!r} ({L.raw[:40]!r}) has no surface to order by (I-459)")
        s = L.surface.split()[0]
        return (SURFACE_ORDER.index(s) if s in SURFACE_ORDER else 9, i)
    return [L for _, L in sorted(enumerate(t.lines), key=k)]


def align_lines(gold: list[A.Line], pred: list[A.Line], level: str = "sign",
                gap: float = 0.0) -> list[tuple[int | None, int | None, float]]:
    """Needleman-Wunsch over lines; returns list of (gi|None, pi|None, sim)."""
    G = [_seq(l, level) for l in gold]
    P = [_seq(l, level) for l in pred]
    n, m = len(G), len(P)
    sim = [[_sim(G[i], P[j]) for j in range(m)] for i in range(n)]
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        B[i][0] = 1
    for j in range(1, m + 1):
        B[0][j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (S[i - 1][j - 1] + sim[i - 1][j - 1], S[i - 1][j] + gap, S[i][j - 1] + gap)
            b = max(range(3), key=lambda k: opts[k])
            S[i][j], B[i][j] = opts[b], b
    i, j, out = n, m, []
    while i or j:
        b = B[i][j]
        if b == 0:
            out.append((i - 1, j - 1, sim[i - 1][j - 1])); i -= 1; j -= 1
        elif b == 1:
            out.append((i - 1, None, 0.0)); i -= 1
        else:
            out.append((None, j - 1, 0.0)); j -= 1
    out.reverse()
    # a pairing with zero similarity is really two gaps
    fixed = []
    for g, p, s in out:
        if g is not None and p is not None and s <= 0.0:
            fixed += [(g, None, 0.0), (None, p, 0.0)]
        else:
            fixed.append((g, p, s))
    return fixed


def align_ops(g: list[str], vis: list[bool], p: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Weighted edit alignment of gold signs G (VIS: visible, not restored) to predicted signs P, as an edit script
    in line order: [(op, gold index | None, pred index | None)], op M (match), S (substitution), D (a gold sign
    skipped) or I (a predicted sign inserted). Restored gold signs are cheap to skip and slightly dearer to match
    than visible ones. Among equal-cost alignments the one with the most matches wins (two substitutions and
    delete+match+insert both cost 2; the latter matches a sign shifted by one place). The scorer reads its matches
    (align_signs); the misread census (4fd99a9e0e:scripts/studies/misread_census.py) the whole script."""
    n, m = len(g), len(p)
    INF = (1e9, 0)
    D = [[INF] * (m + 1) for _ in range(n + 1)]     # (cost, -matches), compared lexicographically
    B = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = (0.0, 0)
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, b = INF, 0
            if i and j:
                hit = g[i - 1] == p[j - 1]
                c = (0.0 if vis[i - 1] else 0.05) if hit else 1.0
                d = D[i - 1][j - 1]; cand = (round(d[0] + c, 6), d[1] - hit)
                if cand < best:
                    best, b = cand, 0
            if i:
                c = 1.0 if vis[i - 1] else 0.2
                d = D[i - 1][j]; cand = (round(d[0] + c, 6), d[1])
                if cand < best:
                    best, b = cand, 1
            if j:
                d = D[i][j - 1]; cand = (round(d[0] + 1.0, 6), d[1])
                if cand < best:
                    best, b = cand, 2
            D[i][j], B[i][j] = best, b
    i, j, out = n, m, []
    while i or j:
        b = B[i][j]
        if b == 0:
            out.append(("M" if g[i - 1] == p[j - 1] else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif b == 1:
            out.append(("D", i - 1, None)); i -= 1
        else:
            out.append(("I", None, j - 1)); j -= 1
    out.reverse()
    return out


def align_signs(g: list[str], vis: list[bool], p: list[str]) -> list[tuple[int, int]]:
    """The matched (gold_idx, pred_idx) pairs of align_ops, last first (the traceback's order)."""
    return [(i, j) for op, i, j in reversed(align_ops(g, vis, p)) if op == "M" and i is not None and j is not None]


def agreement(a: A.Text, b: A.Text, level: str = "sign") -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Signs two predictions agree on (I-200), with no gold involved: B's lines are aligned to A's exactly as score()
    aligns predicted lines to gold (align_lines, surface order), and within each paired line the signs are aligned by
    align_signs with every sign counted as visible; an agreement is an identical sign at aligned positions. Returns
    [((A line, A sign index), (B line, B sign index))] with the indices score() uses in Score.pred_flags."""
    la, lb = ordered(a), ordered(b)
    out = []
    for ia, ib, _ in align_lines(la, lb, level):
        if ia is None or ib is None:
            continue
        ka = [x.sign if level == "sign" else x.reading for x in la[ia].signs if x.reading != "x"]
        kb = [x.sign if level == "sign" else x.reading for x in lb[ib].signs if x.reading != "x"]
        if ka and kb:
            out += [((ia, i), (ib, j)) for i, j in sorted(align_signs(ka, [True] * len(ka), kb))]
    return out


# ------------------------------------------------------------------ scoring

@dataclass
class Score:
    pid: str = ""
    level: str = "sign"
    n_gold_lines: int = 0
    n_pred_lines: int = 0
    pred_signs: int = 0
    gold_visible: int = 0
    matched_pred: int = 0
    matched_visible: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    cer: float = 0.0
    chrf: float = 0.0
    line_alignment: float = 0.0     # fraction of gold lines paired with a pred line
    confident_lines: int = 0
    fabricated_lines: int = 0
    fabrication_rate: float = 0.0
    confident_wrong_signs: int = 0  # conf >= 0.8 and unmatched
    calibration: list = field(default_factory=list)  # [(coverage, precision)]
    by_surface: dict = field(default_factory=dict)   # gold surface -> [gold_visible, matched_visible] (§86)
    hits: list = field(default_factory=list)         # [(conf, matched, pred line key, sign index)]; not saved
    # per-sign match flags from the same alignment as the counts (I-200); not saved. Line indices are positions in
    # the scorer's surface order (_order), sign indices count the signs score() keeps on that line.
    gold_flags: list = field(default_factory=list)   # [(gold line, sign index, sign, visible, matched)]
    pred_flags: list = field(default_factory=list)   # [(pred line, sign index, sign, conf, (gold line, idx)|None)]
    pairs: list = field(default_factory=list)
    line_pairs: list = field(default_factory=list)   # align_lines' (gold line, pred line, sim) as scored; not saved


def _credited(matched_p: list[bool], link_p: list, g_signs: list[A.Sign]) -> int:
    """The predicted signs of a line precision counts as correct: every matched one while PRECISION_CREDITS_RESTORED
    (the measurement of record), else only those matched to a visible gold sign."""
    if PRECISION_CREDITS_RESTORED:
        return sum(matched_p)
    return sum(lk is not None and g_signs[lk[1]].visible for lk in link_p)


def _tally_pred_line(sc: Score, pi: int | None, pl: A.Line, signs: list[tuple], fab_thr: float) -> None:
    """Add predicted line PL's signs to SC: SIGNS (not empty) is [(sign, key, matched, gold link)] in line order; their
    hits, flags and confident wrong signs, and the line to the confident and fabricated lines. A line or sign without a
    confidence stops (I-459: no default)."""
    if pl.conf is None:
        raise PredictionError(f"{sc.pid}: predicted line {pl.key} has no confidence (score a prediction read by "
                              "load_prediction; I-459)")
    for j, (x, k, ok, link) in enumerate(signs):
        c = conf_of(x, sc.pid, pl.key)
        sc.hits.append((c, ok, pl.key, j))
        sc.pred_flags.append((pi, j, k, c, link))
        if c >= 0.8 and not ok:
            sc.confident_wrong_signs += 1
    if pl.conf >= 0.5:
        sc.confident_lines += 1
        if sum(ok for _, _, ok, _ in signs) / len(signs) < fab_thr:
            sc.fabricated_lines += 1


def score(gold: A.Text, pred: A.Text, level: str = "sign", fab_thr: float = 0.25) -> Score:
    g_lines, p_lines = ordered(gold), ordered(pred)
    pairs = align_lines(g_lines, p_lines, level)
    sc = Score(pid=gold.pid or pred.pid, level=level,
               n_gold_lines=len(g_lines), n_pred_lines=len(p_lines), line_pairs=pairs)
    g_text, p_text = [], []
    for gi, pi, s in pairs:
        gl = g_lines[gi] if gi is not None else None
        pl = p_lines[pi] if pi is not None else None
        g_signs = [x for x in gl.signs if x.status != "omitted" and x.reading != "x"] if gl else []
        p_signs = [x for x in pl.signs if x.reading != "x"] if pl else []
        gkey = [x.sign if level == "sign" else x.reading for x in g_signs]
        pkey = [x.sign if level == "sign" else x.reading for x in p_signs]
        matched_p = [False] * len(p_signs)
        link_p: list = [None] * len(p_signs)
        matched_g = [False] * len(g_signs)
        mv = 0
        if g_signs and p_signs:
            for gi_, pj_ in align_signs(gkey, [x.visible for x in g_signs], pkey):
                matched_p[pj_] = True
                link_p[pj_] = (gi, gi_)
                matched_g[gi_] = True
                if g_signs[gi_].visible:
                    mv += 1
        for k, x in enumerate(g_signs):
            sc.gold_flags.append((gi, k, gkey[k], x.visible, matched_g[k]))
        gv = sum(1 for x in g_signs if x.visible)
        sc.matched_visible += mv
        sc.gold_visible += gv
        if gl:
            bs = sc.by_surface.setdefault(gl.surface, [0, 0]); bs[0] += gv; bs[1] += mv
        sc.pred_signs += len(p_signs)
        sc.matched_pred += _credited(matched_p, link_p, g_signs)
        if pl is not None and p_signs:
            _tally_pred_line(sc, pi, pl, list(zip(p_signs, pkey, matched_p, link_p)), fab_thr)
        if gl:
            g_text.append(" ".join(x.sign if level == "sign" else x.reading
                                   for x in gl.signs if x.visible))
        if pl:
            p_text.append(" ".join(pkey))
        sc.pairs.append({"gold": gl.key if gl else None, "pred": pl.key if pl else None,
                         "sim": round(s, 3),
                         "g": " ".join(gkey), "p": " ".join(pkey)})
    sc.precision = sc.matched_pred / sc.pred_signs if sc.pred_signs else 0.0
    sc.recall = sc.matched_visible / sc.gold_visible if sc.gold_visible else 0.0
    sc.f1 = (2 * sc.precision * sc.recall / (sc.precision + sc.recall)
             if sc.precision + sc.recall else 0.0)
    gs, ps = "\n".join(g_text), "\n".join(p_text)
    sc.cer = Levenshtein.distance(gs, ps) / max(1, len(gs))
    sc.chrf = CHRF().sentence_score(ps, [gs]).score if gs else 0.0
    sc.line_alignment = (sum(1 for g, p, _ in pairs if g is not None and p is not None)
                         / max(1, len(g_lines)))
    sc.fabrication_rate = sc.fabricated_lines / sc.confident_lines if sc.confident_lines else 0.0
    sc.calibration = calibration([h[:2] for h in sc.hits])
    return sc


def calibration_hits(gold: A.Text, raw: dict, gold_parse: str) -> list:
    """Score the reader's own sign confidences for both the public map and portable doubt rule."""
    return score(gold, load_prediction(raw, gold_parse, require_sign_conf=True), "sign").hits


def calibration(hits: list[tuple[float, bool]], steps: int = 10) -> list[tuple[float, float]]:
    if not hits:
        return []
    h = sorted(hits, key=lambda x: -x[0])
    out = []
    for k in range(1, steps + 1):
        n = max(1, round(len(h) * k / steps))
        out.append((k / steps, sum(ok for _, ok in h[:n]) / n))
    return out


def aggregate(scores: list[Score]) -> dict:
    """Micro-averaged corpus metrics."""
    P = sum(s.pred_signs for s in scores)
    G = sum(s.gold_visible for s in scores)
    mp = sum(s.matched_pred for s in scores)
    mv = sum(s.matched_visible for s in scores)
    p = mp / P if P else 0
    r = mv / G if G else 0
    cl = sum(s.confident_lines for s in scores)
    fl = sum(s.fabricated_lines for s in scores)
    n = max(1, len(scores))
    return {
        "n_tablets": len(scores), "pred_signs": P, "gold_visible": G,
        "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0,
        "mean_cer": round(sum(s.cer for s in scores) / n, 4),
        "mean_chrf": round(sum(s.chrf for s in scores) / n, 2),
        "mean_line_alignment": round(sum(s.line_alignment for s in scores) / n, 3),
        "fabrication_rate": round(fl / cl, 4) if cl else 0,
        "confident_wrong_signs": sum(s.confident_wrong_signs for s in scores),
    }


def score_dict(s: Score, with_pairs: bool = False) -> dict:
    d = asdict(s)
    for k in ("hits", "gold_flags", "pred_flags", "line_pairs"):
        d.pop(k)
    if not with_pairs:
        d.pop("pairs")
    return d
