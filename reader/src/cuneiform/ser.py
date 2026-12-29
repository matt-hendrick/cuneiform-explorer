"""The sign error rate (SER) and the transliteration character error rate (CER): one definition each (IDEAS I-343).

SER (VERSION "ser-v1"), what it counts:
  sequence     a tablet's signs in reading order: its lines in the scorer's order (score.ordered: surfaces obverse,
               bottom, reverse, top, left, right, then any other surface; within a surface the lines, and so the
               columns, in the order of the text), line breaks removed. Faces are joined in that order, so one
               Levenshtein runs over the tablet (see "faces" below).
  gold         every sign of the edition except those not on the clay:
                 ok, damaged (#, half brackets)  REQUIRED: deleting one, or reading another sign there, costs 1
                 restored ([...])                OPTIONAL: skipping it costs 0, and a predicted sign identical to it
                                                 costs 0 (the editor's restoration agrees with the reader); not counted
                                                 in the reference length
                 x (a sign seen, not read)       OPTIONAL WILDCARD: skipping it costs 0, and any one predicted sign in
                                                 its place costs 0 (it cannot be judged); not counted in the length
                 omitted (<...>)                 left out (the scribe never wrote it); <<...>> (an erasure or a
                                                 superfluous sign) is on the clay and REQUIRED
                 determinatives ({d}, {ki})      ordinary signs: they are written on the clay; the determinative flag
                                                 is not compared
                 gaps (..., [...])               no signs, nothing to read
  prediction   every predicted sign except x (a reader's "unreadable" is no reading: the gold sign there is a deletion)
  comparison   glyph level: each sign name is mapped to its Unicode cuneiform string in OGSL (ref/ogsl, `utf8`), so
               names for one glyph agree (DISZ = 1(DISZ), MIN = 2(DISZ), AN = {d}, AB@G = OGSL's AB@g); a name
               OGSL gives no Unicode string is compared as itself (so not every merge is made). One sign is one
               symbol, however many codepoints its glyph takes.
  edits        the minimum number of insertions, deletions and substitutions, with the costs above
  reference    the REQUIRED gold signs: exactly the scorer's visible gold signs (score.Score.gold_visible), so SER and
               recall share their denominator
  pooled       SER = sum of edits / sum of reference signs over the tablets (a tablet with no reference sign adds its
               edits only); 95% interval: 2,000 tablet bootstrap resamples, seed 0, percentiles 2.5 and 97.5
  control      the wrong-tablet control: every tablet's prediction against every other tablet's gold (all ordered
               pairs, as python -m cuneiform.wrong_tablet does for F1), pooled the same way. Unlike F1's control
               it is dominated by length: an empty prediction scores exactly 100% against any gold, a prediction
               longer than the other tablets' gold scores above 100%, a shorter one just below (a wrong sign then
               costs no more than a missing one). The free floor of a run is the lower of its control and 100%;
               controls of runs of different lengths do not compare.
  faces        the faces are joined, not scored one by one. The scorer's line alignment, whose recall shares SER's
               denominator, never compares surface names, and editions and readers name faces differently (a brick's
               `@surface` or `@face` against a read obverse, `@seal`, envelope faces): scoring faces by name would
               charge each such sign twice, once deleted and once inserted. The joined distance is at most the sum of
               the per-face distances, and equals it whenever no alignment crosses a face boundary.
               per_face_by_name() gives the per-face sum as a diagnostic.
SER can exceed 1 (a prediction longer than the reference, every sign wrong).

CER (VERSION "cer-v2", IDEAS I-512; the definition and its sources: notebook/findings/records/2026-12-06_i512-cer.md):
the character error rate of the transliteration, as OCR and HTR define it (the minimum number of character
insertions, deletions and substitutions, Levenshtein with unit costs, over the reference's characters; spaces count;
pooled over the set), with SER's rules for what is on the clay. What it counts:
  text         a tablet's words in reading order (SER's order: surfaces, then lines and columns as the text has them,
               faces joined), one space between words and between lines (a line break is one space; an empty line or
               a ruling adds nothing)
  gold words   each line's words as its parse reads them (reading.line_words: the words of word F1, under the gold
               parse the run was scored with), written as reading.word_parts writes words: values, {determinatives},
               '-' between the signs of a word; flags (#, ?, !), half brackets and brackets removed
  prediction   the run's words.json (the period's word model of record applied to the read signs,
               python -m cuneiform.word_layer), written alike, so CER counts the reader's and the signs-to-words step's
               errors together; a predicted x is no reading (left out, as in SER)
  characters   one per letter of the transliteration alphabet (letters(): C-ATF's ASCII spellings sz, s, t, s' are
               the one letters š ṣ ṭ ś), every other character as itself: an index digit, a numeral's count and
               parentheses, '-', braces, a space; case is folded (letters())
  gold kinds   a damaged sign's characters are REQUIRED; a restored sign's OPTIONAL (free to skip, free to read alike);
               an x is one RUN (one whole predicted sign's characters, from BOUNDARY to BOUNDARY, or none, at no
               cost, never part of a sign: the sign was seen and cannot be judged, as SER's wildcard); omitted signs
               are left out; a '-' is REQUIRED only between two required signs and a space only between two words
               that each hold a required character
  reference    the REQUIRED characters
  pooled       edits and reference summed over the tablets (micro); interval and wrong-tablet control as SER's
A numeral's notation is the gold parse's on both sides (pred_chars). cer-v1 (to 2026-12-06) cut the gold's words by
its own re-tokenization of the raw line, with a one-sign-per-word exception for lines it could not match, counted
sz as two characters and matched an x to one character; cer-v2 moves no read of record by more than .005.

Computation: one dynamic programme over the gold, vectorised over the prediction (and over every prediction at once
for the control): row i holds the cost of the gold's first i symbols against each prediction prefix, and the
insertion run along a row is a running minimum (numpy.minimum.accumulate)."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cuneiform.errors import CheckFailedError, StaleArtifactError
from . import atf as A, provisional as PV, score as S, tokenoptions as TO
from . import ondisk_files as ODF, ondisk_reads as ORD
from .portable import guards as PG

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

VERSION = "ser-v1"
CER_VERSION = "cer-v2"
REQ, OPT, WILD, RUN = 0, 1, 2, 3   # gold symbol kinds: required, optional (restored), optional wildcard (SER's x),
                                   # optional run wildcard (CER's x: one sign's characters, BOUNDARY to BOUNDARY)
BOOT_N, BOOT_SEED = 2000, 0
CHUNK = 16                         # predictions per batch in the control (sorted by length)


# ---------------------------------------------------------------- glyphs

NUMERAL = re.compile(r"^[\dn/]+\(")


@lru_cache(maxsize=1)
def name2glyph() -> dict[str, str]:
    """Our sign name (ASCII, as atf.Sign.sign) -> its Unicode cuneiform string, from OGSL's `utf8` field. A numeral
    name with no `utf8` of its own (1(DISZ), 2(DISZ), 1(U)) takes the glyph of the one sign that lists it among its
    values (DISZ, MIN, U); a numeral two such signs list keeps its name. The sign list missing stops (atf.REF: the data
    root's ref/ogsl)."""
    p = A.REF / "ogsl" / "ogsl" / "ogsl-sl.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the OGSL sign list (unzip vendor/ogsl/ogsl.zip into data/ref/ogsl)")
    d = json.loads(p.read_text(encoding="utf-8"))["signs"]
    out = {A.to_ascii(n): v["utf8"] for n, v in d.items() if isinstance(v, dict) and v.get("utf8")}
    # OGSL writes modifiers in lower case (AB@g), our names in upper case (atf.sign_name folds case): the
    # upper-cased name too, where no two OGSL names fold to it with different glyphs
    up: dict[str, set[str]] = {}
    for n, g in out.items():
        up.setdefault(n.upper(), set()).add(g)
    for k, gs in up.items():
        if k not in out and len(gs) == 1:
            out[k] = next(iter(gs))
    num: dict[str, set[str]] = {}
    for v in d.values():
        if isinstance(v, dict) and v.get("utf8"):
            for x in v.get("values") or []:
                if NUMERAL.match(x):
                    num.setdefault(A.to_ascii(x).upper(), set()).add(v["utf8"])
    for k, gs in num.items():
        if k not in out and len(gs) == 1:
            out[k] = next(iter(gs))
    return out


def glyph(name: str) -> str:
    """The comparison key of a sign name: its Unicode glyph string, else the name itself."""
    return name2glyph().get(name, name)


# ---------------------------------------------------------------- sequences

def gold_symbols(t: A.Text) -> list[tuple[str, int]]:
    """(glyph key, kind) of each gold sign of T in reading order (scorer's order), omitted signs left out."""
    out = []
    for L in S.ordered(t):
        for s in L.signs:
            if s.status == "omitted":
                continue
            if s.reading == "x":
                out.append(("", WILD))
            else:
                out.append((glyph(s.sign), REQ if s.visible else OPT))
    return out


def pred_symbols(t: A.Text) -> list[str]:
    """The glyph key of each predicted sign of T in reading order, x left out."""
    return [glyph(s.sign) for L in S.ordered(t) for s in L.signs if s.reading != "x"]


def per_face_by_name(t: A.Text, gold: bool) -> dict[str, list[Any]]:
    """Diagnostic only: the symbols of each surface (its full name) of T, gold (gold_symbols' pairs) or prediction."""
    out: dict[str, list[Any]] = {}
    for L in S.ordered(t):
        sub = A.Text(pid=t.pid, lines=[L])
        out.setdefault(L.surface or "obverse", []).extend(gold_symbols(sub) if gold else pred_symbols(sub))
    return out


# ---------------------------------------------------------------- the distance

class Codes:
    """Symbols -> ints, shared by the gold and the predictions compared with it (the pad value is -1)."""

    def __init__(self) -> None:
        self.ix: dict[str, int] = {}

    def __call__(self, syms: Iterable[str]) -> np.ndarray:
        return np.array([self.ix.setdefault(s, len(self.ix)) for s in syms], dtype=np.int64)


def distances(gold: list[tuple[str, int]], preds: list[list[str]], codes: Codes | None = None) -> np.ndarray:
    """The edit distance (costs as the module docstring) of GOLD ((symbol, kind) pairs) against each of PREDS. A RUN
    symbol (CER's x) matches, at no cost, nothing or one whole predicted sign: a run of predicted symbols with no
    BOUNDARY symbol in it that starts at the prediction's start or after a BOUNDARY and ends at its end or before one
    (so an x never takes part of a sign)."""
    codes = codes or Codes()
    P = len(preds)
    if P == 0:
        return np.zeros(0, dtype=np.int64)
    lens = np.array([len(p) for p in preds], dtype=np.int64)
    M = int(lens.max()) if P else 0
    Q = np.full((P, max(M, 1)), -1, dtype=np.int64)
    for k, p in enumerate(preds):
        if p:
            Q[k, :len(p)] = codes(p)
    g = codes([s for s, _ in gold])
    ar = np.arange(M + 1, dtype=np.int64)
    spans = _whole_signs(Q, M, codes) if any(kind == RUN for _s, kind in gold) else None
    D = np.broadcast_to(ar, (P, M + 1)).copy()              # row 0: j insertions
    E = np.empty_like(D)
    for i, (_s, kind) in enumerate(gold):
        if spans is not None and kind == RUN:     # skipped (D itself), or one whole sign from its start
            ends, starts = spans
            E = np.where(ends, np.minimum(D, np.take_along_axis(D, starts, axis=1)), D)
        else:
            dl = 1 if kind == REQ else 0
            E[:, 0] = D[:, 0] + dl
            if M:
                sub = np.zeros((P, M), dtype=np.int64) if kind == WILD else (Q[:, :M] != g[i]).astype(np.int64)
                np.minimum(D[:, 1:] + dl, D[:, :-1] + sub, out=E[:, 1:])
        D = np.minimum.accumulate(E - ar, axis=1) + ar
    return D[np.arange(P), lens]


def _whole_signs(Q: np.ndarray, M: int, codes: Codes) -> tuple[np.ndarray, np.ndarray]:
    """(ends, starts) over the prefix positions 0..M of the padded predictions Q: a whole sign ends at j when the next
    predicted symbol is a BOUNDARY (or the padding, or there is none); it starts at the last position s <= j where
    s = 0 or symbol s is a BOUNDARY."""
    P = Q.shape[0]
    bound = np.isin(Q[:, :M], codes(BOUNDARY)) | (Q[:, :M] < 0)
    ends = np.concatenate([bound, np.ones((P, 1), dtype=bool)], axis=1)
    first = np.concatenate([np.ones((P, 1), dtype=bool), bound], axis=1)
    starts = np.maximum.accumulate(np.where(first, np.arange(M + 1, dtype=np.int64), 0), axis=1)
    return ends, starts


def reference_length(gold: list[tuple[str, int]]) -> int:
    return sum(1 for _s, k in gold if k == REQ)


# ---------------------------------------------------------------- pooling

def pooled(rows: Sequence[Sequence[int]]) -> float | None:
    """Sum of edits / sum of reference symbols over ROWS ((edits, n) per tablet); None when there is no reference."""
    e = sum(r[0] for r in rows); n = sum(r[1] for r in rows)
    return e / n if n else None


def bootstrap(rows: Sequence[Sequence[int]], n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% percentile interval of the pooled rate over N tablet bootstrap resamples of ROWS ((edits, n) per tablet)."""
    a = np.array(rows, dtype=float).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    s = a[idx].sum(axis=1)
    v = s[:, 0] / np.maximum(s[:, 1], 1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def control(golds: dict[str, list[tuple[str, int]]], preds: dict[str, list[str]]) -> tuple[int, int]:
    """(edits, reference symbols) summed over every ordered pair of distinct tablets: each prediction against every
    other tablet's gold (GOLDS and PREDS keyed alike)."""
    pids = sorted(golds)
    by_len = sorted(pids, key=lambda p: len(preds[p]))     # chunks of similar length: little padding to compute
    e = n = 0
    for g in pids:
        others = [p for p in by_len if p != g]
        if not others:
            continue
        for k in range(0, len(others), CHUNK):
            e += int(distances(golds[g], [preds[p] for p in others[k:k + CHUNK]]).sum())
        n += reference_length(golds[g]) * len(others)
    return e, n


# ---------------------------------------------------------------- CER: characters of the transliteration

# The letters C-ATF spells with two ASCII characters (sz = š, s, = ṣ, t, = ṭ, s' = ś; atf.to_unicode's table): one
# character each, as the transliteration alphabet has them
DIGRAPHS = {a: b for a, b in A._ASCII2UNI if len(a) > 1 and a.islower()}
_LETTER = re.compile("|".join(map(re.escape, DIGRAPHS)) + "|.", re.S)
BOUNDARY = (" ", "-", "{", "}")    # what separates one sign's characters from the next sign's (CER's x matches up to them)


def letters(s: str) -> list[str]:
    """The characters of a transliteration string S, case folded: one per letter of the transliteration alphabet (a
    C-ATF digraph is its one Unicode letter, sz -> š), every other character as itself (index digits, numerals'
    parentheses, '-', braces, spaces). Case is not compared: the parse folds a logogram's capitals but keeps a
    compound's (|GA2xBU|), and the word model writes values in lower case."""
    return [DIGRAPHS.get(m, m) for m in _LETTER.findall(s.lower())]


def gold_chars(t: A.Text) -> list[tuple[str, int]]:
    """(character, kind) of T's gold transliteration in reading order: each line's words as its parse reads them
    (reading.line_words: the words of word F1, under the gold parse T was parsed with), each written as
    reading.word_parts writes words (values, {determinatives}, '-' inside a word; flags and brackets removed) in
    letters(), one space between words and lines. A restored sign's characters are OPTIONAL, an x sign is one RUN (any
    one predicted sign's characters, or none, at no cost), a separator is REQUIRED only between two required signs
    and a space only between two words that each hold a required character; omitted signs are left out."""
    from . import reading as Rd
    words: list[list[tuple[str, int]]] = []
    for L in S.ordered(t):
        for w in Rd.line_words(L):
            keep = [s for s in w if s.status != "omitted"]
            if not keep:
                continue
            cur: list[tuple[str, int]] = []
            prev = REQ
            for sep, v, det, j in Rd.word_parts([(s.reading, s.det, i == len(keep) - 1) for i, s in enumerate(keep)])[0]:
                s = keep[j]
                kind = RUN if s.reading == "x" else REQ if s.visible else OPT
                if sep:             # the separator is required only between two required signs
                    cur.append((sep, REQ if kind == REQ and prev == REQ else OPT))
                if kind == RUN:
                    cur.append(("x", RUN))
                else:
                    cur += [(c, kind) for c in letters(f"{{{v}}}" if det else v)]
                prev = kind
            words.append(cur)
    out: list[tuple[str, int]] = []
    for i, w in enumerate(words):     # a space is required only between two words that each hold a required character
        if i:
            req = any(k == REQ for _c, k in words[i - 1]) and any(k == REQ for _c, k in w)
            out.append((" ", REQ if req else OPT))
        out += w
    return out


def pred_chars(words_lines: list[dict[str, Any]], gold_parse: str) -> list[str]:
    """The characters (letters()) of a prediction's transliteration: words.json's lines of one tablet ({surface, ...,
    words: [{w, parts: [(separator, value, determinative, sign index)]}]}), ordered as the scorer orders lines, each
    word written from its parts without x parts (a word of x alone is dropped), one space between words and lines.
    GOLD_PARSE: the gold's version; under one with numeral_v5 a part that is a count of 10-59 disz is written as its
    tens and units joined by '-' (tokenoptions.split_value: 35(disz) -> 3(u)-5(disz)), as the gold's parse reads the
    gold's bare `35`, so the notation is charged on neither side (IDEAS I-524); under one with numeral_v6 a place-value
    part is first its places' readings (tokenoptions.place_values: 1,40 -> 1(disz)-4(u); an x place is left out, as a
    predicted x is), as the gold's parse reads the gold's (IDEAS I-541); under one with numeral_v7 a count with the unit
    pi or gur is first its count and the unit (tokenoptions.unit_values), and a count of 60-3599 its two places
    (sixty_values), as split_numerals orders them."""
    opts = S.token_options(gold_parse)
    split, places, v7 = opts["numeral_v5"], opts["numeral_v6"], opts["numeral_v7"]

    def step(vs: list[str], f: Callable[[str], list[str] | None]) -> list[str]:
        out: list[str] = []
        for w in vs:
            r = f(w)
            out += [w] if r is None else r
        return out

    def values(v: str) -> list[str]:
        vs = step([v], TO.unit_values) if v7 and TO.rule_on("unit") else [v]
        vs = step(vs, TO.place_values) if places else vs
        vs = step(vs, TO.sixty_values) if v7 and TO.rule_on("sixty") else vs
        return [u for w in vs for u in (TO.split_value(w) if split else [w]) if u != "x"]

    def rank(i: int) -> tuple[int, int]:
        sf = words_lines[i].get("surface") or ""
        k = sf.split()[0] if sf else "obverse"                  # as score.ordered: no surface is the obverse
        return (S.SURFACE_ORDER.index(k) if k in S.SURFACE_ORDER else 9, i)

    ws = []
    for i in sorted(range(len(words_lines)), key=rank):
        for w in words_lines[i]["words"]:
            # a predicted x is no reading, as in SER: its part is left out of the word
            parts = [(sep if i == 0 else "-", u, det) for sep, v, det, _k in w["parts"] if v != "x"
                     for i, u in enumerate(values(v))]
            word = "".join((sep if j else "") + (f"{{{v}}}" if det else v) for j, (sep, v, det) in enumerate(parts))
            if word:
                ws.append(word)
    return letters(" ".join(ws))


def boot_rows_to_dict(rows: Sequence[Sequence[int]], ctl: tuple[int, int], version: str) -> dict[str, Any]:
    lo, hi = bootstrap(rows)
    e = sum(r[0] for r in rows); n = sum(r[1] for r in rows)
    return {"version": version, "rate": round(e / n, 4) if n else None, "ci": [round(lo, 4), round(hi, 4)],
            "edits": e, "reference": n, "tablets": len(rows),
            "control": round(ctl[0] / ctl[1], 4) if ctl[1] else None, "control_edits": ctl[0],
            "control_reference": ctl[1], "boot": {"n": BOOT_N, "seed": BOOT_SEED}}


# ---------------------------------------------------------------- a run's record: runs/<run>/ser.json

FILE = "ser.json"
SCRIPT = "-m cuneiform.ser_records"           # the command, after `uv run python`
# named tablet subsets a README row is scored on (benchmark/reads_of_record.json "readme_tablets"): name -> (what,
# test on the gold text)
SUBSETS = {"multi_column_faces": ("tablets whose obverse or reverse is written in two or more columns "
                                  "(atf.multi_column_faces, F-0062)", A.multi_column_faces)}


def _sha1_files(files: Iterable[str | Path]) -> str:
    import hashlib
    h = hashlib.sha1()
    for f in files:
        h.update(Path(f).name.encode()); h.update(Path(f).read_bytes())
    return h.hexdigest()


def inputs(run: str, runs_dir: Path | str | None = None) -> dict[str, Any]:
    """What a run's ser.json is computed from: the definitions, the predictions' and the words' file SHA-1s and the
    gold parse and revision the run was scored under. A ser.json whose inputs differ from these is stale."""
    from . import predstore as PS, runs as RU
    d = RU.run_dir(run, runs_dir)
    G = RU.RunGold(run, runs_dir)
    w = d / "words.json"
    return {"ser_version": VERSION, "cer_version": CER_VERSION, "preds_sha1": _sha1_files(PS.source_files(d)),
            "words_sha1": _sha1_files([w]) if w.is_file() else None, "gold_parse": G.version,
            "gold_revision": G.revision}


def _block(golds: dict[str, list[tuple[str, int]]], preds: dict[str, list[str]], pids: list[str], version: str) -> dict[str, Any]:
    rows = []
    per = {}
    for p in pids:
        e = int(distances(golds[p], [preds[p]])[0]); n = reference_length(golds[p])
        rows.append((e, n)); per[p] = [e, n]
    out = boot_rows_to_dict(rows, control({p: golds[p] for p in pids}, {p: preds[p] for p in pids}), version)
    out["per_tablet"] = per
    return out


SIGN_COUNTS = ("pred_signs", "matched_pred", "gold_visible", "matched_visible")


def _sign(counts: dict[str, dict[str, int]], pids: list[str]) -> dict[str, Any]:
    """Pooled sign P / R / F1 (the scorer's, score.score at the sign level) over PIDS, with the counts."""
    c = {k: sum(counts[p][k] for p in pids) for k in SIGN_COUNTS}
    P = c["matched_pred"] / c["pred_signs"] if c["pred_signs"] else 0.0
    Rc = c["matched_visible"] / c["gold_visible"] if c["gold_visible"] else 0.0
    return {"p": round(P, 4), "r": round(Rc, 4), "f1": round(2 * P * Rc / (P + Rc), 4) if P + Rc else 0.0, **c}


def compute(run: str, runs_dir: Path | str | None = None, subsets: Iterable[str] = ()) -> dict[str, Any]:
    """RUN's SER (and CER, when the run has words.json) over the tablets score_run scores (runs.scored_tablets), with
    the wrong-tablet control and the tablet bootstrap interval, beside the scorer's sign P / R / F1 over the same
    tablets; also over each named subset in SUBSETS asked for. Stops (rule 4) when a scored tablet is missing from
    words.json, when a tablet's SER reference differs from the scorer's visible gold count, or when the sign F1 differs
    from the run's summary.json (the gold or the scorer changed since the run was scored: re-score it first)."""
    from . import runs as RU
    tabs, no_gold = RU.scored_tablets(run, runs_dir)
    G = RU.RunGold(run, runs_dir)
    gold_t = {pid: G(pid, gp) for pid, _pr, gp in tabs}
    pred_t = {pid: G.prediction(pr) for pid, pr, _gp in tabs}   # read as the run was scored
    pids = sorted(gold_t)
    gs = {p: gold_symbols(gold_t[p]) for p in pids}
    ps = {p: pred_symbols(pred_t[p]) for p in pids}
    counts = {}
    for p in pids:
        sc = S.score(gold_t[p], pred_t[p], "sign")
        counts[p] = {k: getattr(sc, k) for k in SIGN_COUNTS}
        if sc.gold_visible != reference_length(gs[p]):
            raise CheckFailedError(subject=f"{run} {p}", reason=f"SER reference {reference_length(gs[p])} signs, the "
                                                                f"scorer's visible gold {sc.gold_visible}: the definitions "
                                                                "disagree (rule 4)", check="agreement", ids=(p,))
    sign = _sign(counts, pids)
    sm = ODF.RunSummary.read(RU.run_dir(run, runs_dir) / "summary.json").as_dict()["sign"]
    if abs(sign["f1"] - sm["f1"]) > 1e-4:
        raise StaleArtifactError(subject=str(run), reason=f"sign F1 re-scored here {sign['f1']}, summary.json "
                                                          f"{sm['f1']}: the gold or the scorer changed since the run "
                                                          "was scored; re-score it first (python -m "
                                                          "cuneiform.gold_rescore)",
                                 path=str(RU.run_dir(run, runs_dir) / "summary.json"))
    out = {"inputs": inputs(run, runs_dir), "no_gold": len(no_gold), "sign": sign,
           "ser": _block(gs, ps, pids, VERSION)}
    wf = RU.run_dir(run, runs_dir) / "words.json"
    if wf.is_file():
        w = ORD.RunWords.read(wf).as_dict()
        missing = [p for p in pids if p not in w["tablets"]]
        if missing:
            raise StaleArtifactError(subject=str(run), reason=f"words.json has no words for {len(missing)} scored "
                                                              f"tablets (e.g. {missing[:3]}): re-run python -m "
                                                              f"cuneiform.word_layer {run} (rule 4)",
                                     path=str(wf), ids=tuple(missing))
        gc = {p: gold_chars(gold_t[p]) for p in pids}
        pc = {p: pred_chars(w["tablets"][p], G.version) for p in pids}
        chars = (gc, pc)
        cer = _block(gc, pc, pids, CER_VERSION)
        cer["word_model"] = w.get("model")
        out["cer"] = cer
    else:
        chars = None
    subs: dict[str, dict[str, Any]] = {}
    out["subsets"] = subs
    for name in subsets:
        what, test = SUBSETS[name]
        sub = [p for p in pids if test(gold_t[p])]
        b = {"what": what, "sign": _sign(counts, sub), "ser": _block(gs, ps, sub, VERSION)}
        if chars is not None:
            b["cer"] = _block(*chars, sub, CER_VERSION)
        subs[name] = b
    return out


def write(run: str, rec: dict[str, Any], runs_dir: Path | str | None = None) -> Path:
    from . import runs as RU
    return ORD.RunSer.write(RU.run_dir(run, runs_dir) / FILE, rec)


def read(run: str, runs_dir: Path | str | None = None) -> dict[str, Any] | None:
    """RUN's ser.json (None when it has none); a read made with a provisional checkpoint (IDEAS I-518), or a portable
    read made without the research guards (IDEAS I-586), stops."""
    from . import runs as RU
    what = "the sign error rate's readers"
    f = PG.refused(PV.refused(RU.run_dir(run, runs_dir), what), what) / FILE   # nor a portable read's (I-586)
    s = ORD.RunSer.read_if(f)
    return s.as_dict() if s is not None else None


def stale(run: str, runs_dir: Path | str | None = None) -> str | None:
    """Why RUN's ser.json is missing or out of date (its inputs differ from the run's now), or None when current."""
    rec = read(run, runs_dir)
    if rec is None:
        return f"no {FILE}: uv run python {SCRIPT} {run}"
    now = inputs(run, runs_dir)
    diff = [k for k in now if rec.get("inputs", {}).get(k) != now[k]]
    return f"{FILE} is stale ({', '.join(diff)} changed): uv run python {SCRIPT} {run}" if diff else None
