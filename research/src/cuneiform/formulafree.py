"""The formula-free sub-score (IDEAS I-425): a read scored on the gold lines that share no sign 4-gram with a training
text, From Signs to Sequences' 'strict' subset (arXiv 2611.35319), beside its score on every line.

What it counts:
  line signs   a gold line's visible signs (not restored, not x), as a face target holds them (build_face_dataset's
               face_target, the sign LM's lm_text_lines)
  segments     (rule v2, the definition) the line's runs of visible signs, broken at every gap, x, restored or omitted
               sign: a gram never spans a break, so `a b [...] c d` makes no 4-gram A B C D, which is on no clay and so
               in no training text (the rule-7 review of 2026-12-06: v1 made damaged lines strict on such grams, and
               damaged lines read worse). Rule v1 (the first record, kept for comparison): the line signs joined
  strict line  a line with at least one visible sign none of whose segments' n-grams occurs in the training text, n =
               min(N, the segment's signs): a run of four signs or more shares no 4-gram; a shorter run does not occur
               whole. A line with no visible sign is not strict (there is nothing to read on it)
  normalised   both sides compare signs in one spelling (canonical, tokenoptions.numeral_names): a count of 10-59 with
               the unit disz is its tens and units (gold parse v5's numeral_v5) and a place-value number its places'
               numerals (v6's numeral_v6), whatever parse the text was built under
  training     two texts, reported apart: (faces) the targets of every face and line-strip row the model's lineage
               trained on (evalsets.lineage_exposure; each face's lines joined, so a 4-gram across a line break counts);
               (lm) the sign LM the read decoded with: its stored n-gram tables (within a line, as the LM scores them)
  scoring      the scorer's own alignment (score.score): a gold line's recall counts are its own, and a predicted
               line's signs go to the gold line the scorer paired it with; predicted lines it paired with no gold line
               go to no subset (counted as unattributed). SER per line: the line's gold against its paired predicted
               line (ser.distances, the costs of ser-v1), an unpaired gold line costing its reference signs; insertions
               of unpaired predicted lines are charged nowhere, and no alignment crosses a line, so the line SER of all
               lines is not the run's SER (ser.json), which aligns the whole tablet
Nothing here knows a run or a set: cuneiform.formulafree_report reads them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import atf as A, score as S, ser as SER, tokenoptions as TO

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

Gram = tuple[str, ...]
N = 4
NL = "<nl>"                 # a face target's line break (facectc.NL)
FIELDS = ("pred", "matched_pred", "gold", "matched_gold", "edits", "ref")


def canonical(signs: Iterable[str]) -> list[str]:
    """SIGNS in the one spelling both sides compare in, v6's numeral spelling (tokenoptions.numeral_names): a
    place-value number as its places' numerals (7,30 -> 7(DISZ) 3(U); v6), a count of 10-59 disz as its tens and
    units (35(DISZ) -> 3(U) 5(DISZ); v5); every other name as it is."""
    return [p for s in signs for p in TO.numeral_names(s)]


def line_signs(line: A.Line) -> list[str]:
    """LINE's visible signs (not restored, not x), canonical."""
    return canonical(x.sign for x in line.signs if x.visible and x.reading != "x")


def grams(signs: list[str], n: int = N) -> set[Gram]:
    """The min(N, len) -grams of SIGNS (none for no sign)."""
    k = min(n, len(signs))
    return {tuple(signs[i:i + k]) for i in range(len(signs) - k + 1)} if k else set()


RULES = ("v2", "v1")        # v2: grams within a line's segments (the definition); v1: across breaks (the first record)


def segments(line: A.Line) -> list[list[str]]:
    """LINE's runs of visible signs (not x), canonical, broken at every other token: a gap, an x, a restored or an
    omitted sign."""
    out: list[list[str]] = []
    cur: list[str] = []
    for t in line.tokens:
        if isinstance(t, A.Sign) and t.visible and t.reading != "x":
            cur.append(t.sign)
        elif cur:
            out.append(canonical(cur)); cur = []
    if cur:
        out.append(canonical(cur))
    return out


def line_grams(line: A.Line, rule: str, n: int = N) -> set[Gram]:
    """The grams a strictness test of LINE asks about under RULE (RULES): v2 each segment's, v1 the joined line's."""
    if rule == "v2":
        out: set[Gram] = set()
        for s in segments(line):
            out |= grams(s, n)
        return out
    if rule == "v1":
        return grams(line_signs(line), n)
    raise ValueError(f"strict-line rule {rule!r}: expected one of {RULES}")


def strict_lines(lines: list[A.Line], seen: Collection[Gram], rule: str, n: int = N) -> set[int]:
    """The indices into LINES (the scorer's order, score.ordered) of the strict lines under RULE: a line with a visible
    sign none of whose line_grams is in SEEN."""
    return {i for i, L in enumerate(lines)
            if line_signs(L) and not any(g in seen for g in line_grams(L, rule, n))}


def wanted(lines: Iterable[A.Line], n: int = N) -> set[Gram]:
    """Every gram a strictness test on LINES asks about, under every rule: the index keeps only these."""
    out: set[Gram] = set()
    for L in lines:
        for r in RULES:
            out |= line_grams(L, r, n)
    return out


def text_hits(rows: Iterable[list[str]], want: Collection[Gram]) -> set[Gram]:
    """The grams of WANT that occur in ROWS (training targets: sign lists, NL between lines; NL is dropped and the
    lines joined, so a gram may cross a line break)."""
    want = set(want)
    lens = sorted({len(g) for g in want})
    hits: set[Gram] = set()
    for r in rows:
        seq = canonical(s for s in r if s != NL)
        for k in lens:
            for i in range(len(seq) - k + 1):
                g = tuple(seq[i:i + k])
                if g in want:
                    hits.add(g)
    return hits


def ngram_hits(tables: Sequence[Mapping[Gram, int]], want: Collection[Gram]) -> set[Gram]:
    """The grams of WANT that a sign LM's n-gram tables hold (TABLES[k]: its k-grams within a line, as SignLM.ng). A
    stored gram whose spelling canonical() changes is re-spelled and its windows counted, so an LM built under an
    older gold parse is compared in the same spelling."""
    want = set(want)
    hits = {g for g in want if len(g) < len(tables) and tables[len(g)].get(g, 0) > 0}
    respelt = {s for (s,) in tables[1] if canonical([s]) != [s]} if len(tables) > 1 else set()
    if respelt:
        for k in range(1, len(tables)):
            for key, c in tables[k].items():
                if c > 0 and respelt.intersection(key):
                    hits |= text_hits([[s for s in key if s not in ("<s>", "</s>")]], want)
    return hits


@dataclass
class Lines:
    """A read of one tablet aligned as the scorer aligns it: the Score, the gold and predicted lines in its order."""
    score: S.Score
    gold: list[A.Line]
    pred: list[A.Line]


def align(gold: A.Text, pred: A.Text) -> Lines:
    """score.score at the sign level, with the lines its indices refer to."""
    return Lines(S.score(gold, pred, "sign"), S.ordered(gold), S.ordered(pred))


def subset_counts(r: Lines, keep: Collection[int], *, with_ser: bool = True) -> np.ndarray:
    """FIELDS summed over the gold lines KEEP (indices into r.gold): predicted signs on the lines the scorer paired
    with them, those it credits (score._credited's rule), their visible gold signs and those matched, and the line
    SER's edits and reference signs (0, 0 without WITH_SER)."""
    sc = r.score
    vis = {(gi, k): v for gi, k, _s, v, _m in sc.gold_flags}
    gold = sum(1 for gi, _k, _s, v, _m in sc.gold_flags if gi in keep and v)
    mgold = sum(1 for gi, _k, _s, v, m in sc.gold_flags if gi in keep and v and m)
    to_gold = {pi: gi for gi, pi, _s in sc.line_pairs if gi is not None and pi is not None}
    pred = mpred = 0
    for pi, _j, _k, _c, link in sc.pred_flags:
        if to_gold.get(pi) in keep:
            pred += 1
            mpred += link is not None and (S.PRECISION_CREDITS_RESTORED or vis[link])
    edits = ref = 0
    if with_ser:
        paired = {gi: pi for gi, pi, _s in sc.line_pairs if gi is not None}
        for gi in keep:
            g = SER.gold_symbols(A.Text(pid=sc.pid, lines=[r.gold[gi]]))
            n = SER.reference_length(g)
            pi = paired.get(gi)
            if pi is None:
                e = n
            else:
                p = SER.pred_symbols(A.Text(pid=sc.pid, lines=[r.pred[pi]]))
                e = int(SER.distances(g, [p])[0])
            edits += e; ref += n
    return np.array([pred, mpred, gold, mgold, edits, ref], dtype=np.int64)


def unattributed(r: Lines) -> int:
    """The predicted signs of lines the scorer paired with no gold line (in no subset)."""
    paired = {pi for gi, pi, _s in r.score.line_pairs if gi is not None and pi is not None}
    return sum(1 for pi, *_ in r.score.pred_flags if pi not in paired)


def f1(a: np.ndarray) -> float:
    """Pooled sign F1 of count rows A (FIELDS, one row per tablet, or their sum)."""
    t = a.reshape(-1, len(FIELDS)).sum(axis=0)
    p, r = t[1] / max(1, t[0]), t[3] / max(1, t[2])
    return float(2 * p * r / max(1e-9, p + r))


def ser(a: np.ndarray) -> float | None:
    """Pooled line SER of count rows A (None with no reference sign)."""
    t = a.reshape(-1, len(FIELDS)).sum(axis=0)
    return float(t[4] / t[5]) if t[5] else None


def paired_diff(a: np.ndarray, b: np.ndarray, stat: Callable[[np.ndarray], float | None], n: int = SER.BOOT_N,
                seed: int = SER.BOOT_SEED) -> tuple[float, float, float, int]:
    """(STAT(B) - STAT(A), 2.5 and 97.5 percentiles over N tablet bootstrap resamples, the resamples left out because
    a STAT was undefined in them), A and B rows of the same tablets in the same order (each resample draws the same
    tablets for both). The caller reports the count left out (rule 4)."""
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"paired rows differ in length: {a.shape[0]} and {b.shape[0]}")
    def d(ix: np.ndarray) -> float:
        x, y = stat(a[ix].sum(axis=0)), stat(b[ix].sum(axis=0))
        return float("nan") if x is None or y is None else y - x
    rng = np.random.default_rng(seed)
    draws = np.array([d(rng.integers(0, a.shape[0], size=a.shape[0])) for _ in range(n)])
    dropped = int(np.isnan(draws).sum())
    if dropped == n:
        return d(np.arange(a.shape[0])), float("nan"), float("nan"), dropped
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return d(np.arange(a.shape[0])), float(lo), float(hi), dropped


def f1_of_some(a: np.ndarray) -> float | None:
    """f1, or None when the rows hold no gold sign (a resample that drew none of a subset's tablets: no F1, not 0)."""
    return f1(a) if a.reshape(-1, len(FIELDS))[:, 2].sum() else None


def paired_lines(r: Lines) -> set[int]:
    """The gold lines (indices into r.gold) the scorer paired with a predicted line: the lines the reader read at all."""
    return {gi for gi, pi, _s in r.score.line_pairs if gi is not None and pi is not None}


def within_tablet(strict: np.ndarray, every: np.ndarray, n: int = SER.BOOT_N, seed: int = SER.BOOT_SEED
                  ) -> dict[str, Any]:
    """Strict lines against the rest of the same tablets: the tablets holding gold signs on both (rows of STRICT and
    EVERY: each tablet's strict lines and all its lines), their pooled F1 strict - rest with its paired interval and
    the resamples left out, the mean over those tablets of F1(strict) - F1(rest) and the share where it is below 0."""
    rest = every - strict
    k = np.flatnonzero((strict[:, 2] > 0) & (rest[:, 2] > 0))
    if not len(k):
        return {"tablets": 0}
    d, lo, hi, dropped = paired_diff(rest[k], strict[k], f1_of_some, n, seed)
    per = np.array([f1(strict[i]) - f1(rest[i]) for i in k])
    return {"tablets": len(k), "f1_strict": round(f1(strict[k]), 4), "f1_rest": round(f1(rest[k]), 4),
            "d_f1": [round(d, 4), round(lo, 4), round(hi, 4)], "boot_dropped": dropped,
            "tablet_mean_d": round(float(per.mean()), 4), "share_negative": round(float((per < 0).mean()), 4)}
