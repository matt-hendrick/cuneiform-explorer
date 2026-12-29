"""The line rules of the transcription scorecard (IDEAS I-627, I-527): one tablet's line, sign and numeral counts
(I-612's rates, F-0270: tally, measure) with I-591's line causes of false signs (line_cause), the retained lines of a
confidence cutoff (select) and the paired tablet-bootstrap intervals over tablets (summarize). From
scripts/studies/publication_risk.py, precision_budget.py and sign_classes.py; the first two use them from here, as do
python -m cuneiform.scorecard_report (cuneiform.scorecard_report) and the studies that count numerals."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

import numpy as np
from rapidfuzz.distance import Levenshtein

from cuneiform import atf as A, pooled, reading, score as S, ser
from cuneiform.release.measures import kept_lines
from cuneiform.scorecard import LINE_RATES

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator, Mapping, Sequence

    import pandas as pd
NUM = re.compile(r"^\d+(/\d+)?\((.+)\)$")


def numeral_unit(sign: str) -> str | None:
    """The unit of a numeral sign N(UNIT), or None for any other sign."""
    m = NUM.match(sign)
    return str(m.group(2)) if m is not None else None


# the drafts' line cutoff (releases/v0.2.json line_threshold, every period): the false signs on lines at or above it
# are the ones the drafts keep (added after the first numbers)
DRAFT_LINE_CONF = 0.6
REAL_SHARE = 0.25          # the scorer's fabrication threshold (score.score's fab_thr)
ELSE_MIN, ELSE_SHARE = 2, 0.5
EDGES = ("top", "bottom", "left", "right")


# fixed from F-0234's census before any number (the record says why each is a gold fault for precision)
GOLD_FAULT = {("nb-cdli-val", "P248409"): "excerpt gold: 5 lines of a fully inscribed tablet",
              ("nb-cdli-val", "P480535"): "the gold writes nearly every sign as x",
              ("nb-cdli-val", "P258043"): "40 obverse col. ii lines filed under @bottom",
              ("ob-genres-valv3", "P227856"): "nine columns of both faces under @obverse"}


def gold_signs(line: A.Line) -> list[A.Sign]:
    """The gold signs the scorer aligns on LINE (score.score's g_signs)."""
    return [x for x in line.signs if x.status != "omitted" and x.reading != "x"]


def best_elsewhere(pkey: list[str], gl: list[A.Line], skip: int | None) -> tuple[int | None, int]:
    """The gold line (index) of GL other than SKIP that matches most of PKEY (align_ops' M count), and that count."""
    best, bm = None, 0
    ps = set(pkey)
    for gi, line in enumerate(gl):
        if gi == skip:
            continue
        g = gold_signs(line)
        if len(ps & {x.sign for x in g}) < ELSE_MIN:
            continue
        m = sum(op == "M" for op, _, _ in S.align_ops([x.sign for x in g], [x.visible for x in g], pkey))
        if m > bm:
            best, bm = gi, m
    return best, bm


@dataclass(frozen=True)
class Gold:
    """What the line rules read of a tablet's gold: its lines in the scorer's order, the surfaces they are on, and
    whether the tablet is a GOLD_FAULT tablet."""
    lines: list[A.Line]
    surfaces: frozenset[str]
    fault: bool


def line_cause(pl: A.Line, pkey: list[str], gold: Gold, paired: int | None,
               matched: int) -> tuple[str, str, int | None] | None:
    """The cause, sub-count and best gold line elsewhere (wrong_view and seal only) of every false sign of a
    predicted line that is not real, or None for a real line (its signs take substitution or insertion one by one)."""
    if paired is not None and matched >= REAL_SHARE * len(pkey):
        return None
    if gold.fault:
        return "gold_fault", "", None
    gi, m = best_elsewhere(pkey, gold.lines, paired)
    if gi is not None and m >= ELSE_MIN and m >= ELSE_SHARE * len(pkey):
        gs = gold.lines[gi].surface
        return ("seal", "", gi) if "seal" in gs else ("wrong_view", "wv_same" if gs == pl.surface else "wv_other", gi)
    return unmatched_cause(pl.surface, gold.surfaces, paired)


def unmatched_cause(surface: str, gold_surfaces: frozenset[str], paired: int | None) -> tuple[str, str, None]:
    """The cause of a line that is not real and matches nothing elsewhere: edge text, or an invented line."""
    if surface.split()[0] in EDGES:
        return "edge", "", None
    if surface not in gold_surfaces:
        return "invented", "inv_nogold", None
    return "invented", "inv_unpaired" if paired is None else "inv_low", None


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """A permutation of range(N) with no fixed point."""
    if n < 2:
        raise ValueError("a wrong-tablet control needs at least two tablets")
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def select(raw: Mapping[str, Any], threshold: float,
           scores: Sequence[float] | Mapping[int, float] | None = None) -> tuple[Any, ...]:
    """Return original line indices, keeping ties. Never alter confidences used for scoring."""
    lines = [{**line, "index": i, "conf": scores[i] if scores is not None else line.get("conf")}
             for i, line in enumerate(raw["lines"])]
    chosen = kept_lines("I-612", {**raw, "lines": lines}, threshold)
    if any(not np.isfinite(line["conf"]) for line in lines):
        raise ValueError("nonfinite line confidence")
    return tuple(x["index"] for x in chosen)


def recovery(line: A.Line, pred: list[str]) -> tuple[list[str], Counter[str]] | None:
    """Eligible as specified by I-612. Gaps and labels covering multiple rows get separate flags."""
    g = line.signs
    if len(g) < 4 or any(not x.visible or x.reading == "x" for x in g):
        return None
    size = "4-6" if len(g) <= 6 else "7-10" if len(g) <= 10 else "11+"
    damage = "damaged" if any(x.status == "damaged" for x in g) else "clean"
    dist = Levenshtein.distance([x.sign for x in g], pred)
    exact, one = int(dist == 0), int(dist == 1)
    counts = Counter(eligible=1, exact=exact, one=one, missing=int(not pred), eligible_signs=len(g),
                     exact_signs=exact * len(g), one_signs=one * len(g))
    if one:
        counts[{1: "insertion", 0: "substitution", -1: "deletion"}[len(pred) - len(g)]] = 1
    groups = [size, damage]
    if line.span > 1:
        groups.append("range")
    if any(isinstance(t, A.Gap) for t in line.tokens):
        groups.append("gap")
    return groups, counts


def sign_counts(sc: S.Score) -> tuple[defaultdict[int, list[str]], Counter[int], Counter[str]]:
    signs: defaultdict[int, list[str]] = defaultdict(list)
    matched: Counter[int] = Counter()
    n = Counter(lines=sc.n_pred_lines, signs=sc.pred_signs, wrong=sc.pred_signs - sc.matched_pred,
                visible=sc.gold_visible, recovered=sc.matched_visible, refs=sc.n_gold_lines)
    for pi, _, key, _, link in sc.pred_flags:
        signs[pi].append(key)
        matched[pi] += link is not None
        if numeral_unit(key) is not None:
            n["pred_num"] += 1
            n["false_num"] += link is None
    for _, _, key, visible, hit in sc.gold_flags:
        if visible and numeral_unit(key) is not None:
            n["num"] += 1
            n["lost_num"] += not hit
    return signs, matched, n


def tally(gold: A.Text, pred: A.Text, *, fault: bool = False,
          lines: list[dict[str, Any]] | None = None) -> tuple[Counter[str], defaultdict[str, Counter[str]]]:
    """One tablet's counts and line strata. LINES (a list) also receives one record per scorer line pair (the
    scorecard's drill-down, python -m cuneiform.scorecard_report): the gold and predicted rows, their scored signs, the
    recovery status of an eligible line, the invented-line proxy and the two-row join flag. Explicit numeral
    references use one-based positions in ref after omitting x and omitted signs."""
    sc = S.score(gold, pred)
    gl, pl = S.ordered(gold), S.ordered(pred)
    context = Gold(gl, frozenset(line.surface for line in gl), fault)
    signs, matched, n = sign_counts(sc)
    strata: defaultdict[str, Counter[str]] = defaultdict(Counter)
    # A numeric reading can share its glyph with a nonnumeric one (e.g. 1(disz) and disz).
    # Keep the scorer's choice among repeated glyphs, including on short or unpaired lines.
    scored = [gold_signs(line) for line in gl]
    explicit: defaultdict[int, list[str]] = defaultdict(list)
    for gi, j, _, visible, hit in sc.gold_flags:
        reading_at_pos = scored[gi][j].reading
        if visible and numeral_unit(reading_at_pos) is not None:
            explicit[gi].append(f"{j+1}={reading_at_pos}")
            n["recovered_explicit_num"] += hit
            n["lost_explicit_num"] += not hit
    n["explicit_num"] = n["recovered_explicit_num"] + n["lost_explicit_num"]
    # Diagnostic only: would an exact match require two adjacent rows on one surface?
    gkeys = [[x.sign for x in row] for row in scored]
    joined = {tuple(signs[i] + signs[i+1]) for i in range(len(pl)-1)
              if pl[i].surface == pl[i+1].surface and signs[i] and signs[i+1]}
    for gi, pi, _ in sc.line_pairs:
        keys = signs[pi]
        invented = split = False
        rec = None
        if pi is not None:
            n["unmatched"] += gi is None
            n["unmatched_signs"] += len(keys) if gi is None else 0
            if keys:
                cause = line_cause(pl[pi], keys, context, gi, matched[pi])
                invented = cause is not None and cause[0] == "invented"
                n["invented"] += invented
        if gi is not None:
            n["omitted"] += pi is None
            rec = recovery(gl[gi], keys)
            if rec:
                groups, counts = rec
                n.update(counts)
                split = not counts["exact"] and tuple(gkeys[gi]) in joined
                n["split_candidate"] += split
                for group in groups:
                    strata[group].update(counts)
        if lines is not None:
            row = gl[gi] if gi is not None else pl[pi]
            lines.append(dict(gold=gi, pred=pi, surface=row.surface, label=row.label,
                              explicit_ref=" ".join(explicit.get(gi, [])) if gi is not None else "",
                              ref=" ".join(gkeys[gi]) if gi is not None else None, out=" ".join(keys),
                              status=None if not rec else "exact" if rec[1]["exact"] else "one" if rec[1]["one"]
                              else "missing" if rec[1]["missing"] else "other",
                              invented=invented, split=split))
    return n, strata


def measure(gold: A.Text, alternatives: Mapping[tuple[int, ...], A.Text], words: list[dict[str, Any]] | None,
            version: str, *, fault: bool) -> dict[tuple[int, ...], tuple[Counter[str], Any, list[dict[str, Any]]]]:
    """Score each distinct retained subset once per tablet: {subset: (counts, line strata, line records)}. SER and
    CER use whole-tablet alignment."""
    gs = ser.gold_symbols(gold)
    records = {k: [] for k in alternatives}
    results = [tally(gold, pred, fault=fault, lines=records[k]) for k, pred in alternatives.items()]
    edits = ser.distances(gs, [ser.pred_symbols(pred) for pred in alternatives.values()])
    for (n, _), e in zip(results, edits, strict=True):
        if n["visible"] != ser.reference_length(gs):
            raise ValueError(f"{gold.pid}: inconsistent visible counts")
        n["edits"] = int(e)
    if words is not None:
        gc, gw = ser.gold_chars(gold), reading.gold_words_of(gold)
        lines = [[words[i] for i in keep] for keep in alternatives]
        errors = ser.distances(gc, [ser.pred_chars(ls, version) for ls in lines])
        for (n, _), ls, e in zip(results, lines, errors, strict=True):
            pw = defaultdict(Counter)
            for line in ls:
                for w in line["words"]:
                    labels = [(v, det, i == len(w["parts"])-1) for i, (_, v, det, _) in enumerate(w["parts"])]
                    pw[line["surface"]].update(reading.words(labels))
            pm, pv, rm, gv = pooled.word_counts(pw, gw)
            n.update(chars=ser.reference_length(gc), char_edits=int(e), words=pv, wrong_words=pv-pm,
                     ref_words=gv, hit_words=rm)
    return {k: (n, strata, records[k]) for k, (n, strata) in zip(alternatives, results, strict=True)}


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def intervals(row: dict[str, Any], values: np.ndarray, baseline: np.ndarray, *, control: bool) -> None:
    for j, name in enumerate(("pooled", "macro")):
        v = values[j]
        row[name] = v[0]
        if control:  # fixed derangement reuses each tablet in two roles
            continue
        delta = v - baseline[j]
        for key, draws in ((name, v), (name+"_delta", delta)):
            row[key] = draws[0]
            if np.isfinite(draws[1:]).all():
                row[key+"_lo"], row[key+"_hi"] = np.quantile(draws[1:], [.025, .975])


def summarize(frame: pd.DataFrame, rates: Mapping[str, str], group: Hashable, stratum: Hashable = "all",
              base_arm: str = "60") -> Iterator[dict[str, Any]]:
    """Paired percentile intervals against BASE_ARM, tablet resamples drawn within each dataset. Row zero of weights
    gives the actual sample."""
    arms: dict[Any, pd.DataFrame] = {arm: df.set_index("pid").sort_index() for arm, df in frame.groupby("arm")}
    base = arms[base_arm]
    rng = np.random.default_rng(612)
    weights = np.ones((2001, len(base)))
    for idx in base.groupby("dataset").indices.values():
        weights[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), 2000)
    columns = sorted(set(rates) | set(rates.values()))

    def estimates(df: pd.DataFrame) -> np.ndarray:
        if not base.index.equals(df.index):
            raise ValueError(f"{group}: arms differ")
        a = df[columns].to_numpy(float)
        numer = a[:, [columns.index(k) for k in rates]]
        denom = a[:, [columns.index(k) for k in rates.values()]]
        frac = ratio(numer, denom)
        pooled_rates = ratio(weights @ numer, weights @ denom)
        macro = ratio(weights @ np.nan_to_num(frac), weights @ np.isfinite(frac).astype(float))
        return np.stack([pooled_rates, macro])

    baseline = estimates(base)
    for arm, df in arms.items():
        values = estimates(df)
        for i, (metric, denominator) in enumerate(rates.items()):
            if arm.startswith("wrong") and metric in ("invented", "edits"):
                continue
            if arm.startswith("blind") and metric in ("lines", "signs") and df[metric].sum() != base[metric].sum():
                raise ValueError(f"{group}: {arm} failed to match {metric}")
            valid = df[denominator] > 0
            if not valid.any():
                continue
            row = dict(group=group, stratum=stratum, arm=arm, metric=metric, tablets=int(valid.sum()),
                       count=df[metric].sum(), support=df[denominator].sum())
            intervals(row, values[:, :, i], baseline[:, :, i], control=arm.startswith("wrong"))
            yield row


def gap_free(full: pd.DataFrame, detail: pd.DataFrame,
             index: tuple[str, ...] = ("dataset", "period", "pid", "arm")) -> Any:
    """The gap_free line group: each tablet's line counts less those of its lines with a gap."""
    keys = list(index)
    gaps = detail[detail.group == "gap"].set_index(keys)
    cols = list(set(LINE_RATES) | set(LINE_RATES.values()))
    clean = full.set_index(keys)[cols].subtract(gaps[cols], fill_value=0)
    return clean[clean.eligible > 0].reset_index().assign(group="gap_free")
