"""Composition keys (IDEAS I-474): which texts are exemplars of the same composition, from catalogue metadata.

The near-copy guards (evalsets.lm_near_copies, near_copies_v4..v6) compare texts: two exemplars of one composition that
preserve different parts of it share few 3-grams and pass them. This module keys each text by the composition it is an
exemplar of, from every source that names one, so that two texts sharing a key are relatives whatever they preserve:

  Q:<Q000000>    CDLI composite numbers: the catalogue's composite_id column (both snapshots: catalogue_q) and the
                 ATF's line links to a composite (">>Q000002 014": atf_q_links)
  D:<family id>  edition numbers in the CDLI designation (both snapshots; designation_keys): RIME / RIMA / RIMB / RINAP
                 / RINBE ("RINAP 3/1 Sennacherib 016, ex. 009" -> D:RINAP 3/1 SENNACHERIB 16), and CDLI's own
                 composition numbers ("CDLI Lexical 000001, ex. 024" -> D:CDLI LEXICAL 1, "CDLI Literary 000796, ex. 3")
  eBL:<chapter>  eBL corpus chapters whose manuscript lists name the fragment or one of its joins (ebl_chapter_keys,
                 benchmark/guards/ebl_chapter_manuscripts_v0.json; 47d20b1226:scripts/data/ebl_chapter_manuscripts.py)

Keys are attached to the record that carries them and then shared across the records of one object that the eBL export
links (an eBL fragment and the CDLI number it carries: with_aliases), since face sets name a tablet by either.
relatives_doc turns the table, with the text-overlap rule (cuneiform.textoverlap), into the frozen sets' relatives
(RELATIVES_FILE), which cuneiform.sealedsets holds while the behaviour frozen_relatives is on; it takes the evaluation
ids, golds and pool as arguments, so this module needs no evaluation list.
Composites themselves (a P-number record of a composite text, "RINAP 4 Esarhaddon 116 composite") carry the key too:
their text is the whole composition.

What the keys do not catch (the census, notebook/findings/records/2026-12-05_i474-composition-census.md): exemplars
no catalogue links (most Old Babylonian school tablets without a CDLI composite number; Oracc's composite links, which no
local Oracc download records). The containment rule (cuneiform.textoverlap, v3) measures every text of the pool, keyed
or not, so it catches those that carry a protected gold.

The frozen key table: KEYS_FILE (benchmark/guards/composition_keys_v1.json, written by `scripts/data/
build_guard_tables.py keys`, recomputed by a slow test). relatives() and relative_ids() read it."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import idaliases as _I
from .evalrefs import base_id
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

KEYS_VERSION = "v1"
KEYS_FILE = "composition_keys_v1.json"              # benchmark/guards: {"keys": {id: [key, ...]}, "sources": ...}
EBL_CHAPTERS_FILE = "ebl_chapter_manuscripts_v0.json"   # benchmark/guards: the eBL corpus chapters' manuscripts

_Q = re.compile(r"\bQ0*(\d{1,6})\b")
_ATF_LINK = re.compile(r"^>>\s*Q0*(\d{1,6})\b")
_RI_FAMILIES = ("RIME", "RIMA", "RIMB", "RINAP", "RINBE")
_RI = re.compile(r"\b(" + "|".join(_RI_FAMILIES) + r")\b\s*(.*)$")
_RI_END = re.compile(r"(,?\s*\bex\.|\s+\bcomposite\b|\s*\(|\s+=|;|\?)")
_CDLI = re.compile(r"\bCDLI\s+(Lexical|Literary)\s+(.*)$", re.IGNORECASE)
_INVALID = {"NN", "NEEDED", "XX", "X", "?", ""}


def q_key(n: str | int) -> str:
    return f"Q:Q{int(n):06d}"


def parse_q(cell: str) -> list[str]:
    """The Q keys of a catalogue composite_id cell ("Q000039", "Q000039; Q000040", "Q39 & Q40"); "needed" and other
    placeholders give none."""
    return sorted({q_key(m) for m in _Q.findall((cell or "").upper())})


def _norm_token(tok: str) -> str:
    """One token of an edition number: ASCII letters, digits, '.', '/', '-' only (a mojibake'd 'Sîn-šarru-iškun' and the
    real one fold alike: non-ASCII characters drop), upper case, leading zeros of each dotted numeric part dropped."""
    t = re.sub(r"[^A-Za-z0-9./-]", "", tok).upper()
    return ".".join(str(int(p)) if p.isdigit() else p for p in t.split("."))


def _ri_key(family: str, rest: str) -> str | None:
    rest = str(_RI_END.split(rest, maxsplit=1)[0])
    toks = [_norm_token(t) for t in rest.replace(",", " ").split()]
    toks = [t for t in toks if t]
    if not toks or toks[-1] in _INVALID or not any(c.isdigit() for c in toks[-1]):
        return None
    return "D:" + " ".join([family, *toks])


def designation_keys(designation: str | None) -> list[str]:
    """The edition keys a CDLI designation names: RIME / RIMA / RIMB / RINAP / RINBE numbers ("Nimrud NW Palace J-12 =
    RIMA 2.0.101.023, ex. nn" -> D:RIMA 2.0.101.23) and CDLI Lexical / Literary numbers ("CDLI Lexical 000001, ex. 031
    & 000043, ex. nn" -> D:CDLI LEXICAL 1, D:CDLI LEXICAL 43). A number left open ("nn", "needed") gives no key."""
    d = (designation or "").strip()
    out = set()
    m = _RI.search(d)
    if m:
        k = _ri_key(m.group(1).upper(), m.group(2))
        if k is not None:
            out.add(k)
    m = _CDLI.search(d)
    if m:
        fam = m.group(1).upper()
        for part in m.group(2).split("&"):
            tok = re.split(r"[,\s(]", part.strip(), maxsplit=1)[0]
            t = _norm_token(tok)
            if t and t not in _INVALID and not t.startswith("NEEDED") and any(c.isdigit() for c in t):
                out.add(f"D:CDLI {fam} {t}")
    return sorted(out)


def _pid(s: str) -> str:
    s = (s or "").strip().lstrip("P")
    return f"P{int(s):06d}" if s.isdigit() else ""


def catalogue_keys(path: Path) -> dict[str, set[str]]:
    """{P-number: keys} from one CDLI catalogue CSV: its composite_id (Q keys) and its designation (D keys)."""
    csv.field_size_limit(10**9)
    out: dict[str, set[str]] = defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = _pid(r.get("id_text") or r.get("id") or "")
            if not p:
                continue
            ks = set(parse_q(r.get("composite_id") or "")) | set(designation_keys(r.get("designation")))
            if ks:
                out[p] |= ks
    return dict(out)


def atf_q_links(path: Path) -> dict[str, set[str]]:
    """{P-number: Q keys} from one CDLI ATF dump: the ">>Q000002 014" lines that link an exemplar's line to its
    composite. Streamed (the dump is ~200 MB)."""
    out: dict[str, set[str]] = defaultdict(set)
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("&"):
                m = re.match(r"&P(\d+)", line)
                cur = f"P{int(m.group(1)):06d}" if m else None
            elif cur is not None and line.startswith(">>"):
                m = _ATF_LINK.match(line)
                if m:
                    out[cur].add(q_key(m.group(1)))
    return dict(out)


def ebl_chapter_keys(extract: dict[str, Any]) -> dict[str, set[str]]:
    """{eBL museum number (eBL's fragment id spelling): eBL chapter keys} from the chapters' manuscript lists (the
    manuscript and the pieces joined to it)."""
    out: dict[str, set[str]] = defaultdict(set)
    for c in extract["chapters"]:
        for m in [*c["manuscripts"], *c["joins"]]:
            out[m].add(c["key"])
    return dict(out)


def with_aliases(keys: dict[str, set[str]], links: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    """KEYS with each linked pair (an eBL fragment id, the CDLI number it carries) sharing its keys both ways. One hop
    only: a link names one object, so nothing chains."""
    out = {k: set(v) for k, v in keys.items()}
    for a, b in links:
        ka, kb = keys.get(a, set()), keys.get(b, set())
        if ka | kb:
            out.setdefault(a, set()).update(kb)
            out.setdefault(b, set()).update(ka)
    return {k: v for k, v in out.items() if v}


def index(keys: dict[str, set[str]]) -> dict[str, set[str]]:
    """{key: the ids that carry it}."""
    inv: dict[str, set[str]] = defaultdict(set)
    for i, ks in keys.items():
        for k in ks:
            inv[k].add(i)
    return dict(inv)


def relatives(ids: Iterable[str], keys: dict[str, set[str]] | None = None) -> dict[str, dict[str, set[str]]]:
    """{id of IDS: {another id sharing a composition key with it: the keys shared}}; ids without a relative are left
    out. KEYS: the frozen table (load()) unless given."""
    keys = load() if keys is None else keys
    inv = index(keys)
    out: dict[str, dict[str, set[str]]] = {}
    for i in ids:
        rel: dict[str, set[str]] = defaultdict(set)
        for k in keys.get(i, ()):
            for j in inv[k]:
                if j != i:
                    rel[j].add(k)
        if rel:
            out[i] = dict(rel)
    return out


def relative_ids(ids: Iterable[str], keys: dict[str, set[str]] | None = None) -> set[str]:
    """Every id sharing a composition key with one of IDS, less IDS themselves."""
    ids = set(ids)
    out: set[str] = set()
    for r in relatives(ids, keys).values():
        out |= set(r)
    return out - ids


# ---- the frozen table -------------------------------------------------------------------------------------------------
_LOADED: dict[str, dict[str, set[str]]] = {}


def keys_path(root: Path | None = None) -> Path:
    """The frozen table, read from this package's repository (a property of the corpus, not of an evaluation tree: a
    test pointing evalsets.ROOT at a fixture tree reads the real table, where its fake ids have no key)."""
    from .paths import repo_files as BF
    return BF.benchmark_path(KEYS_FILE, REPO if root is None else root, must_exist=True)


def load(path: Path | None = None) -> dict[str, set[str]]:
    """{id: composition keys} of the frozen table (KEYS_FILE); a missing file stops the caller (rule 4)."""
    p = keys_path() if path is None else Path(path)
    ck = str(p.resolve())
    if ck not in _LOADED:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("version") != KEYS_VERSION:
            raise ValueError(f"{p}: version {d.get('version')!r}, this module reads {KEYS_VERSION}")
        _LOADED[ck] = {k: set(v) for k, v in d["keys"].items()}
    return _LOADED[ck]


# ---- the frozen sets' relatives (IDEAS I-474) ------------------------------------------------------------------------
# RELATIVES_FILE, per protected tablet (every evaluation tablet of lm_eval_ids, less the released), three kinds of
# relative (the owner's policy of 2026-12-05; the guard consolidation of 2026-12-13, cuneiform.leakguard):
#   same_object    the tablet under another record: its other ids (idaliases), its museum-number twins and hedged joins
#                  (evalsets.museum_twins / museum_twins_possible: museum numbers, joins, casts, duplicate catalogue
#                  entries, re-editions); v4's records (kept in v5) also held a near-identical whole text both ways,
#                  a rule retired with v5 (the near-verbatim class covers it). Out of every training input, no override.
#   near_verbatim  a text of the pool that carries the tablet's text (copygrams.near_verbatim): out of every input too
#   flagged        other manuscripts of the same composition (cuneiform.textoverlap's rule v3: a keyed relative sharing
#                  rare 4-grams, or a text containing the gold), composites among them, which stay in training: the
#                  scorers report each set on all its tablets and on its clean subset (cuneiform.cleansubset).
# Every id is closed over its aliases. POOL_FILE lists every text the rule measured: train_face stops on a row of a face
# set built under the guard that it never measured (a same-object copy there would pass unseen). v5 is v4's measurement
# (its pool, lists and same-object records) with v4's "derived" composites back among the flagged and the near-verbatim
# class added (from_v4); v4 stays readable for the builds stamped with it (sealedsets.RELATIVES).
RELATIVES_VERSION = "v5"
RELATIVES_FILE = "frozen_relatives_v5.json"      # benchmark/guards (scripts/data/build_guard_tables.py relatives)
POOL_FILE = "frozen_relatives_v4_pool.txt"       # benchmark/guards: the ids of the pool v4 (and v5) measured
# Released tablets (I-230) whose release the lead withdrew because they are the same object as a protected tablet: they
# leave every build. None today: P388494 (SM 2000.06.010), which carries P388495's (SM 2000.06.011) gold, is another
# object by its museum number, so under the 2026-12-05 policy it is a flagged relative and its release stands.
WITHDRAWN_RELEASES: dict[str, str] = {}


def protected(eval_ids: Iterable[str], released: Iterable[str]) -> set[str]:
    """The tablets whose relatives may not train: the evaluation ids (evalsets.lm_eval_ids: every frozen set's
    tablets, the evaluation lists, the vals, the carved-out tests, the external sets) with their other ids
    (idaliases), less the released tablets (I-230: their own text trains). A released tablet is measured as any text of
    the pool: one carrying a protected gold under the face rule has its release withdrawn (WITHDRAWN_RELEASES)."""
    rel = set(released)
    return _I.close(set(eval_ids) - rel) - rel


def keyed(eval_ids: Iterable[str], released: Iterable[str], keep: Iterable[str]) -> dict[str, dict[str, set[str]]]:
    """{evaluation tablet: {"records": its other ids (idaliases) less KEEP (OB val, Ur III val: train_face splits them
    off inside their face sets) and the released, "texts": the texts sharing a composition key with the object, with
    their other ids, less the protected}}."""
    rel, keep = set(released), set(keep)
    prot = protected(eval_ids, released)
    keys, table = load(), _I.load()
    comp = relatives(prot, keys)
    out: dict[str, dict[str, set[str]]] = {}
    for t in sorted(set(eval_ids) - rel):
        texts: set[str] = set()
        for x in _I.close({t}, table):
            for j in comp.get(x, {}):
                texts |= _I.close({j}, table) - prot
        recs = _I.others({t}, table) - keep - rel
        if recs or texts:
            out[t] = {"records": recs, "texts": texts}
    return out


def ids_sha1(ids: Iterable[str]) -> str:
    import hashlib
    return hashlib.sha1("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()


def measure(ev: tuple[Iterable[str], Iterable[str], Iterable[str]], golds: dict[str, list[list[str]]],
            pool: Iterable[tuple[str, list[list[str]]]], decided_only: bool = False) -> dict[str, Any]:
    """The rule's one measurement (textoverlap.pairs) over POOL, for relatives_doc and the sensitivity table: {"kd":
    keyed(), "seqs": {tablet: its flat gold}, "pairs": [textoverlap.Pair], "pool_ids": every pool text, "measured":
    the keyed texts in the pool}. EV and GOLDS as relatives_doc's. DECIDED_ONLY keeps only the pairs the rule in force
    decides on (textoverlap.decide), all relatives_doc reads: the same table in far less memory (I-541: a pool measured
    against D6's golds held millions of undecided pairs), but no measurement for the sensitivity tables."""
    from . import textoverlap as TO
    eval_ids, released, keep = (set(x) for x in ev)
    kd = keyed(eval_ids, released, keep)
    prot = protected(eval_ids, released)
    seqs = {t: TO.flat(ls) for t, ls in golds.items() if base_id(t) in eval_ids - released}
    wanted = TO.want(seqs)
    held: list[tuple[str, list[list[str]]]] = []

    def outside() -> Iterable[tuple[str, list[list[str]]]]:
        for q, ls in pool:
            if base_id(q) in prot:                  # every text of a protected tablet (I-639's variant keys too)
                held.append((q, ls))
            else:
                yield q, ls
    n, hits, ids = TO.scan(wanted, outside())
    # The protected texts are measured against the other golds too (the review's F2: old lineages trained on
    # evaluation tablets of other sets), the rarity counted outside them as for a pool text (n leaves the gold itself
    # out the same way); a tablet is never its own relative.
    _n, held_hits, held_ids = TO.scan(wanted, iter(held))
    table = _I.load()
    prs = [p for p in TO.pairs(seqs, wanted, n, {**hits, **held_hits},
                               {t: kd[base_id(t)]["texts"] for t in seqs if base_id(t) in kd})
           if base_id(p.text) not in _I.close({base_id(p.gold)}, table)
           and (not decided_only or TO.decide(p, seqs[p.gold]) is not None)]
    seen = set(ids)
    pool_ids = list(dict.fromkeys(base_id(q) for q in [*ids, *(q for q in held_ids if q not in seen)]))
    return {"kd": kd, "seqs": seqs, "pairs": prs, "pool_ids": pool_ids,
            "in_pool": {base_id(q) for q in [*hits, *held_hits]}}


# FIRM's verdicts on a museum twin or hedged join (the fifth review's decision, 2026-12-05): the same object; out of
# training for review (a museum-number match whose period or provenience differs: conservative); weak (no number
# shared under the v2 key and no v3 record: v1's folded sub-collection prefix), recorded, left in training.
FIRM_SAME, FIRM_REVIEW, FIRM_WEAK = "same", "review", "weak"


def _apart_protected(prot: set[str], flagged: dict[str, dict[str, str]]) -> list[dict[str, dict[str, str]]]:
    """FLAGGED ({tablet: {relative: why}}) less its PROT relatives, then those relatives ({tablet: {another evaluation
    tablet: why}}). measure() compares the protected texts too; another evaluation tablet never trains, so it is kept
    apart, for the clean subsets of lineages that trained on evaluation tablets."""
    ev: dict[str, dict[str, str]] = {}
    out = {t: w for t, w in ((t, {q: x for q, x in v.items() if q not in prot}) for t, v in flagged.items()) if w}
    for t, v in flagged.items():
        ev.setdefault(t, {}).update({q: x for q, x in v.items() if q in prot})
    return [out, {t: dict(sorted(v.items())) for t, v in sorted(ev.items()) if v}]


@dataclass(frozen=True)
class ObjectEvidence:
    """What same_object() reads: KD (keyed()'s: each protected tablet's alias records), TWINS (evalsets.museum_twins,
    museum_twins_possible) and FIRM(t, q, hedged): (FIRM_SAME | FIRM_REVIEW | FIRM_WEAK, why) of a museum twin (HEDGED:
    a hedged join) Q of T (build_guard_tables.Catalogue.firm): the catalogue's say is never assumed."""
    kd: dict[str, dict[str, set[str]]]
    twins: tuple[dict[str, set[str]], dict[str, set[str]]]
    firm: Callable[[str, str, bool], tuple[str, str]]


def weak_twins(ev: ObjectEvidence, prot: set[str], skip: set[str]) -> dict[str, dict[str, str]]:
    """{protected tablet: {museum twin FIRM calls weak: why}}: no same-object record, recorded in the relatives file and
    left in training (no museum number shared once the sub-collection prefix is kept, no v3 record)."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for hedged, tw in ((False, ev.twins[0]), (True, ev.twins[1])):
        for t in sorted(tw.keys() & prot):
            for q in sorted(tw[t] - skip - set(ev.kd.get(t, {}).get("records", set()))):
                verdict, why = ev.firm(t, q, hedged)
                if verdict == FIRM_WEAK:
                    out[t].setdefault(q, ("hedged join" if hedged else "museum twin") + f" not held: {why}")
    return dict(out)


def same_object(ev: ObjectEvidence, prot: set[str], skip: set[str]) -> dict[str, dict[str, str]]:
    """{protected tablet: {another record of the object: why}} from EV: its aliases (kd's records) and its museum twins
    and hedged joins that FIRM does not call weak (twins: firm, possible; a museum twin whose period or provenience
    differs is labelled "to review", out of training all the same; weak_twins lists the weak), for each tablet of PROT
    (the protected: a released evaluation tablet's twins train with it). SKIP (the protected, OB val, Ur III val) are
    no one's record here; a released record is kept, and relatives_doc stops on it unless its release is withdrawn. A
    text that carries the tablet's is near-verbatim (near_verbatim_pairs), whatever object it is (v4 also called a
    near-identical whole text the same object, textoverlap's same-text rule: retired with v5)."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for t, v in ev.kd.items():
        for q in v["records"]:
            out[t][q] = "alias"
    for hedged, tw, label in ((False, ev.twins[0], "museum twin"), (True, ev.twins[1], "possible twin (hedged join)")):
        for t in sorted(tw.keys() & prot):
            for q in sorted(tw[t] - skip):
                verdict, why = ev.firm(t, q, hedged)
                if verdict != FIRM_WEAK:     # review: out of training as well, labelled for review (not "train")
                    out[t].setdefault(q, label if verdict == FIRM_SAME else f"{label}, to review: {why}")
    return {t: v for t, v in out.items() if v and t in prot}


@dataclass(frozen=True)
class Found:
    """What relatives_doc writes beside the measurement: SAME same_object()'s and WEAK weak_twins()' (recorded)."""
    same: dict[str, dict[str, str]]
    weak: dict[str, dict[str, str]] = field(default_factory=dict)


def near_verbatim_pairs(golds: dict[str, list[list[str]]], pool: Iterable[tuple[str, list[list[str]]]],
                        variants: dict[tuple[str, str], list[list[str]]] | None = None
                        ) -> dict[str, dict[str, tuple[float, float]]]:
    """{tablet: {text: (Jaccard, the share of the gold's 3-grams it holds)}} for every text of POOL that carries a
    gold of GOLDS (copygrams.near_verbatim; each id's first text, as textoverlap.scan), never a tablet itself. A gold
    or pool text under a variant key ("<id>~<k>", evalrefs.keyed) is tested on its own and its hit is its id's (the
    first hit's numbers kept); VARIANTS, when given, collects {(tablet, text): [gold key, text key]} of every hit
    through a variant key (the provenance build_guard_tables records)."""
    from . import copygrams as CG
    screen = CG.Screen({t: CG.grams(ls) for t, ls in golds.items()})
    table = _I.load()
    out: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    seen: set[str] = set()
    for q, ls in pool:
        if q in seen:
            continue
        seen.add(q)
        bq = base_id(q)
        for t, jac, cov in screen.hits(CG.grams(ls)):
            bt = base_id(t)
            if bq not in _I.close({bt}, table):
                out[bt].setdefault(bq, (jac, cov))
                if variants is not None and (bt != t or bq != q):
                    variants.setdefault((bt, bq), []).append([t, q])
    return {t: dict(sorted(v.items())) for t, v in sorted(out.items())}


def with_near_verbatim(doc: dict[str, Any], near: dict[str, dict[str, tuple[float, float]]], prot: set[str]
                       ) -> dict[str, Any]:
    """DOC (a relatives file without its near-verbatim class) with NEAR (near_verbatim_pairs') as "near_verbatim" (out
    of every training input, by every id, beside "same_object") and taken out of "flagged"; a near-verbatim text that is
    another protected tablet goes to "eval_relatives" (it never trains)."""
    table = _I.load()
    nv: dict[str, dict[str, str]] = {}
    ev = {t: dict(v) for t, v in doc["eval_relatives"].items()}
    for t, v in sorted(near.items()):
        same = doc["same_object"].get(t, {})
        got: dict[str, str] = {}
        for q, (jac, cov) in v.items():
            why = f"near-verbatim (Jaccard {jac:.2f}, covers {cov:.2f})"
            for a in sorted(_I.close({q}, table)):
                if a in prot:
                    ev.setdefault(t, {}).setdefault(a, why)
                elif a not in same:
                    got.setdefault(a, why if a == q else f"alias of {q}")
        if got:
            nv[t] = dict(sorted(got.items()))
    flagged = {t: w for t, w in ((t, {q: x for q, x in v.items() if q not in nv.get(t, {})})
                                 for t, v in doc["flagged"].items()) if w}
    return {**doc, "near_verbatim": nv, "flagged": flagged,
            "eval_relatives": {t: dict(sorted(v.items())) for t, v in sorted(ev.items()) if v}}


NEAR_RULE = {"test": "copygrams.near_verbatim", "grams": "sign 3-grams, the line break a token, numerals in one spelling (copygrams.grams)",
             "rule": "Jaccard >= contain, or the text holds >= contain of the gold's 3-grams and the gold has >= "
                     "min_cover of them; a gold under min_grams is not tested"}


def _rule() -> dict[str, Any]:
    """The rules a relatives file records (the overlap rule, the museum-twin rule, the near-verbatim test)."""
    from . import copygrams as CG
    from . import textoverlap as TO
    r = TO.RULE
    return {"n": TO.N, "rare_max": r.rare_max, "keyed_min": r.keyed_min, "contain": r.contain,
            "hi_max": r.hi_max, "hi_contain": r.hi_contain, "min_signs": r.min_signs, "break": TO.BREAK,
            "keyed_rarity": "holders outside the composition's key group",
            "museum_twin": "held when the museum-number key with the sub-collection prefix kept (v2) is shared "
                           "(a hedged join: no key needed) and the catalogue's period and provenience agree "
                           "where both are recorded; the others are weak_twins (recorded, not excluded here)",
            "near_verbatim": {**NEAR_RULE, "contain": CG.CONTAIN, "min_cover": CG.MIN_COVER,
                              "min_grams": CG.MIN_GRAMS}}


def by_id(hits: dict[str, dict[str, str]], variants: dict[tuple[str, str], list[list[str]]]
          ) -> dict[str, dict[str, str]]:
    """HITS ({gold key: {text key: why}}, textoverlap.texts) by id: a variant key ("<id>~<k>", evalrefs.keyed) is its
    id's, the first why kept; VARIANTS collects {(tablet, text): [gold key, text key]} of every hit through a variant
    key. Without variant keys HITS comes back as it is."""
    out: dict[str, dict[str, str]] = {}
    for t, v in hits.items():
        for q, w in v.items():
            bt, bq = base_id(t), base_id(q)
            out.setdefault(bt, {}).setdefault(bq, w)
            if bt != t or bq != q:
                variants.setdefault((bt, bq), []).append([t, q])
    return out


def relatives_doc(ev: tuple[Iterable[str], Iterable[str], Iterable[str]], pool_info: dict[str, Any],
                  m: dict[str, Any], objects: Found | dict[str, dict[str, str]],
                  near: dict[str, dict[str, tuple[float, float]]]) -> dict[str, Any]:
    """RELATIVES_FILE's content. EV (the evaluation ids, the released, KEEP as keyed()); M a measure() over the pool
    POOL_INFO describes; OBJECTS a Found (or same_object()'s alone); NEAR near_verbatim_pairs' over the same pool.
    {"same_object": {tablet: {record: why}}, "near_verbatim": {tablet: {text: why}} (with_near_verbatim), "flagged":
    {tablet: {text: keyed | contained | keyed+contained}}, "weak_twins", "eval_relatives" (another evaluation tablet
    that is a relative of it: it never trains; for the clean subsets), "no_gold", ...}. The same object and the
    near-verbatim texts never train; the flagged do, a composite among them too (v4's "derived" class is gone,
    2026-12-13: a composite that carries the tablet's text is near-verbatim). Every id is closed over its aliases
    ("alias of <id>"). A released tablet (I-230) that is the same object as a protected one, or carries its text, must
    be withdrawn (WITHDRAWN_RELEASES, with its reason) or the build stops (ValueError)."""
    from . import textoverlap as TO
    eval_ids, released = set(ev[0]), set(ev[1])
    seqs = m["seqs"]
    hits = by_id(TO.texts(seqs, m["pairs"])[0], m.setdefault("variant_hits", {}))
    table = _I.load()
    prot = protected(eval_ids, released)

    def close(d: dict[str, str]) -> dict[str, str]:
        out = dict(d)
        for q in list(d):
            for a in sorted(_I.others({q}, table) - prot - set(out)):
                out[a] = f"alias of {q}"
        return dict(sorted(out.items()))

    found = objects if isinstance(objects, Found) else Found(objects)
    same = {t: close(v) for t, v in sorted(found.same.items())}
    flagged = {}
    for t, v in sorted(hits.items()):
        f = {q: w for q, w in close(v).items() if q not in same.get(t, {})}
        if f:
            flagged[t] = f
    flagged, eval_rel = _apart_protected(prot, flagged)
    weak_doc = {t: {q: w for q, w in v.items() if q not in same.get(t, {})} for t, v in sorted(found.weak.items())}
    weak_doc = {t: v for t, v in weak_doc.items() if v}
    rel_same = {q: t for t, v in [*same.items(), *near.items()] for q in v if q in released}
    undecided = sorted(set(rel_same) - set(WITHDRAWN_RELEASES))
    if undecided:
        raise ValueError(f"released tablets are the same object as a protected tablet or carry its text: "
                         f"{[(q, rel_same[q]) for q in undecided]}: the lead withdraws their release "
                         "(compositions.WITHDRAWN_RELEASES, with the reason)")
    doc = {"version": RELATIVES_VERSION, "keys": KEYS_FILE, "aliases": _I.ALIASES_FILE, "rule": _rule(),
           "pool": {**pool_info, "texts": len(m["pool_ids"]), "ids_sha1": ids_sha1(m["pool_ids"]),
                    "ids_file": POOL_FILE},
           "eval_ids_sha1": ids_sha1(eval_ids), "released_sha1": ids_sha1(released),
           "withdrawn_releases": {q: WITHDRAWN_RELEASES[q] for q in sorted(rel_same)},
           "no_gold": sorted(eval_ids - released - {base_id(t) for t in seqs}),
           "same_object": same, "weak_twins": weak_doc, "flagged": flagged, "eval_relatives": eval_rel}
    return with_near_verbatim(doc, near, prot)


def from_v4(doc: dict[str, Any], near: dict[str, dict[str, tuple[float, float]]], prot: set[str]) -> dict[str, Any]:
    """This code's relatives file from frozen_relatives v4's DOC (the same pool, evaluation lists and measurement) and
    NEAR (near_verbatim_pairs' over its pool): v4's derived composites go back among the flagged unless near-verbatim,
    and its lm_lines (one study's arm) are dropped. Its same-object records are v4's (they hold the near-identical
    texts of v4's same-text rule, recorded in its "rule")."""
    flagged = {t: dict(v) for t, v in doc["flagged"].items()}
    for t, v in doc["derived"].items():
        for q, w in v.items():
            flagged.setdefault(t, {})[q] = w.split(": ", 1)[1] if w.startswith("composite (derived edition): ") else w
    out = {k: x for k, x in doc.items() if k not in ("derived", "lm_lines")}
    rule = {k: x for k, x in doc["rule"].items() if k != "derived"} | {"near_verbatim": _rule()["near_verbatim"]}
    out |= {"version": RELATIVES_VERSION, "derived_from": "frozen_relatives_v4.json", "rule": rule,
            "flagged": {t: dict(sorted(v.items())) for t, v in sorted(flagged.items())}}
    return with_near_verbatim(out, near, prot)


def aliases_of(ids: Iterable[str], keep: Iterable[str]) -> set[str]:
    """The other ids (idaliases) of IDS less KEEP: while frozen_relatives is on, training_exclusions holds every other
    id of what it excludes (an eBL fragment and the P-number it carries name one object)."""
    return _I.others(ids) - set(keep)


def build(snapshots: dict[str, Path], ebl_extract: dict[str, Any], ebl_links: Iterable[tuple[str, str]]
          ) -> dict[str, Any]:
    """The key table from its sources: per snapshot (name -> its bulk dir) the catalogue (composite_id, designation)
    and the ATF's >>Q links; the eBL chapters' manuscript lists; the eBL fragment -> CDLI number links. Returns the
    file's content: {"version", "keys": {id: sorted keys}, "sources": {source: ids keyed}, "n_ids", "n_keys"}."""
    raw: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, int] = {}
    for name, d in sorted(snapshots.items()):
        for label, got in ((f"cdli_{name}_catalogue", catalogue_keys(d / "cdli_cat.csv")),
                           (f"cdli_{name}_atf_links", atf_q_links(d / "cdliatf_unblocked.atf"))):
            sources[label] = len(got)
            for i, ks in got.items():
                raw[i] |= ks
    eb = ebl_chapter_keys(ebl_extract)
    sources["ebl_chapters"] = len(eb)
    for i, ks in eb.items():
        raw[i] |= ks
    links = list(ebl_links)
    keys = with_aliases(dict(raw), links)
    sources["alias_links"] = len(links)
    return {"version": KEYS_VERSION, "n_ids": len(keys), "n_keys": len(index(keys)), "sources": sources,
            "keys": {i: sorted(v) for i, v in sorted(keys.items())}}


def ebl_links_from_export(export_dir: Path) -> list[tuple[str, str]]:
    """(eBL fragment id, the CDLI P-number it carries) for every fragment of the eBL export pages that carries one."""
    out: list[tuple[str, str]] = []
    for f in sorted(Path(export_dir).glob("retrieve_all_*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["fragments"]:
            p = _pid((r.get("externalNumbers") or {}).get("cdliNumber") or "")
            if p:
                out.append((r["_id"], p))
    return out
