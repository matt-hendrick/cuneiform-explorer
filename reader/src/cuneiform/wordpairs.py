"""Training pairs for the word layer (sign names -> the edition's readings and word ends; IDEAS I-293, FINDINGS §63).

A pair file holds, per text, its lines as cuneiform.reading.line_tokens gives them: (sign name, value, word ends here,
determinative, visible). Pairs come free from every transliteration of a period: the CDLI texts of its catalogue
periods (CDLI 2026 snapshot) and, where eBL has them, the eBL fragments of its script period (data/ext/ebl_api, converted
with atf.ebl_to_cdli). They hold no val or test text, and nothing that carries one, by the same guards as the sign LMs,
plus one of their own:
  * text_exclusions(the version's near-copy list, RECIPES): every frozen set's tablets, OB and Ur III val, their
    near-twins and near-copies (hop 1 and 2), the carved-out tests, the dropped ob-genres tablets;
  * same_object_exclusions (v1: "v4", v2: "v8"; RECIPES): every other record of an evaluation object, firm or possible
    (on here, though the face builders keep it off for their legacy data dirs), and from v2 every near-copy of v1-v6;
  * the CDLI texts entered or revised on EDITED_BEFORE or later (Tier B candidates stay out until they settle, I-211),
    as the v3 LMs;
  * ebl_exclusions: an eBL fragment that is another record of a guarded object (by CDLI number or museum number);
  * a near-copy screen of every candidate text against every guarded evaluation text (its gold file, else its corpus
    text): sign 3-grams over the whole text, the line break a token (§69), Jaccard >= .8 or >= .8 of the evaluation
    text's (>= 20) 3-grams covered. The near-copy lists were computed over the LM pools; the eBL OB and MB fragments and
    the eBL NB fragments outside the two photo selections were never in them, so the screen covers what the lists
    did not see (hop 1 only; the lists' hop 2 is in text_exclusions).
Released tablets (released_pids, I-230) are training data, as everywhere else.
Beside <code>_<version>.jsonl.gz the builder writes <code>_<version>.sources.json: the recipe, the ids of the texts
used, the ids guarded at build time (the evaluation tablets the pairs were checked against), what each guard left out,
the screen's hits, and SHA-1s of the pair file and of both id lists. read_sources checks them; tablet_problem is the
guard a word model's reader or scorer runs (a tablet in training stops it; a tablet screened neither at build time nor
today cannot be scored), and rescreen_problem re-runs today's guards over the pairs' texts before a model is scored,
writes an evaluation tablet's words or is trained (IDEAS I-566: build-time guards go stale as sets are frozen)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Required, TypedDict

from . import atf as A
from . import copygrams as CG
from . import evalrefs as ER
from . import evalsets as E
from . import reading as Rd
from cuneiform import periods as PER
from cuneiform.paths.data_root import data_dir

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# The pair version the word models read (pair_ids, train_reading_tagger.py's default): v1 until a word model trained on
# v2 is adopted.
VERSION = "v1"
SNAPSHOT = "2026"
EDITED_BEFORE = "2026-07-01"
# Each recorded pair version's guards, chosen by name (IDEAS I-436): the near-copy version text_exclusions reads and
# the same-object version (evalsets.same_object_exclusions) added to it. v1 (2026-11-29) was built under the list in
# force then (LATEST_NEAR_COPIES v3) and museum twins v4; v2 under near-copies v6 and SAME_OBJECT=v8 (museum twins v7
# and training_exclusions_v8: every copy of lists v1-v6), I-309's flip (F-0174). A rebuild of a version reads its own.
# gold_words: how the version's lines are cut into words (reading.GOLD_WORDS, IDEAS I-350): v1 and v2 were built under
# gold words v1; v1w2 (4fd99a9e0e:scripts/studies/i350_gold_words.py) is v1's texts and guards under gold words v2. A version whose
# gold words are not the code's cannot be rebuilt (gold_words_problem): its name would hold other tokens.
# gold_parse (IDEAS I-548): the gold parse (atf.GOLD_PARSE) a version's lines were tokenized under, so the word model
# learns the signs the read's word step gets (atf.tokenize under the same options) and the scorer's gold holds; v1, v2
# and v1w2 record none (built before gold parse v5's numeral split: eBL's bare 15 stays one sign 15(disz) there, F-0220)
# and cannot be rebuilt by this code (gold_parse_problem). texts_of: a version that re-tokenizes another version's texts
# (its ids, guards and recipe, copied from its sidecar) under this code's gold words and the recipe's parse instead of choosing
# texts anew (python -m cuneiform.word_pairs_build; i350_gold_words.py built v1w2 so), less the texts the sealed sets'
# and relatives guards hold (guarded_out: v1 was built before them, and no new training data may hold them): its
# differences from that version are the tokens and those texts. v1w2p5s is v1 so under gold words v2 and gold parse v5
# (a v1w2p5 built 2026-12-11 without the sealed step is on disk but no recipe: the trainer refused it). A new gold parse
# is a new version here. I-752's v1w2p7s explicitly uses v7 to reconstruct sources for later filtering.
# rows_of (IDEAS I-566): a version that keeps another version's rows byte for byte (its tokens, gold words and gold
# parse: a rebuild needs no tokenizer of theirs) less every text today's guards refuse (rescreen, below), so a model
# retrained on it differs from the base's only by the texts left out. <base>r1 is <base> under re-screen rule r1, <base>r3
# under r3 (RESCREEN_RULE); a version built under an older rule than the one in force fails today's re-screen when a
# guard the rule added hits, and is rebuilt as <base>r<new>. The r2 rebuilds (v1r2, v1w2p5sr2: r2 refused composition
# parallels by word content, IDEAS I-595) are on disk but no recipe: the owner removed that screen (2026-12-13).


class PairRecipe(TypedDict, total=False):
    gaps: str
    gold_parse: str
    gold_words: Required[str]
    near_copies: Required[str]
    relatives_candidate: str
    rows_of: str
    same_object: Required[str]
    sign_visible: bool
    subset_of: str
    texts_of: str


RECIPES: dict[str, PairRecipe] = {"v1": {"near_copies": "v3", "same_object": "v4", "gold_words": "v1"},
           "v2": {"near_copies": "v6", "same_object": "v8", "gold_words": "v1"},
           "v1w2": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2"},
           "v1w2p5s": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v5",
                       "texts_of": "v1"},
           "v1w2p7s": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v7",
                       "texts_of": "v1"},
           "v1r1": {"near_copies": "v3", "same_object": "v4", "gold_words": "v1", "rows_of": "v1"},
           "v1w2r1": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "rows_of": "v1w2"},
           "v1w2p5sr1": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v5",
                         "rows_of": "v1w2p5s"},
           "v1r3": {"near_copies": "v3", "same_object": "v4", "gold_words": "v1", "rows_of": "v1"},
           "v1w2p5sr3": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v5",
                         "rows_of": "v1w2p5s"},
           "v1w2p7sr3": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v7",
                         "rows_of": "v1w2p7s"},
           "v1w2p7sr3strict": {"near_copies": "v3", "same_object": "v4", "gold_words": "v2", "gold_parse": "v7",
                               "subset_of": "v1w2p7sr3"},
           # an added period's candidate pairs (cuneiform.word_pairs_added, IDEAS I-709): its sign LM's pool under the
           # leak guard's exclusions; its tokens' visibility is per sign (reading.line_tokens), so it is its own
           # sign-level base (sign_visible)
           "a1p7": {"near_copies": "v7", "same_object": "v8", "gold_words": "v2", "gold_parse": "v7",
                    "sign_visible": True},
           # a1p7's texts and tokens, each row with its gap positions ("gaps": form v1, word_pairs_added.gap_positions),
           # so a trainer leaves out words a break was written in (word_pairs_added.complete_word_lines; I-709 OAkk)
           "a1p7g": {"near_copies": "v7", "same_object": "v8", "gold_words": "v2", "gold_parse": "v7",
                     "sign_visible": True, "gaps": "v1"},
           # Additional exclusions for the LB and Achaemenid pools (I-709).
           "a1p7r2": {"near_copies": "v7", "same_object": "v8", "gold_words": "v2", "gold_parse": "v7",
                      "sign_visible": True, "relatives_candidate": "v6-candidate-v7parse-r2"}}
SAME_OBJECT = RECIPES[VERSION]["same_object"]
# the §69 / lm_near_copies test: the leak guard's near-verbatim test (copygrams.near_verbatim), one threshold for both
JAC = COV = CG.CONTAIN
MIN_EVAL_GRAMS, MIN_GRAMS = CG.MIN_COVER, CG.MIN_GRAMS
text_grams = CG.text_grams          # visible sign 3-grams over the whole text, the line break a token
NearCopyScreen = CG.Screen          # hop-1 near-copy screen of candidate texts against the guarded evaluation texts
class Period(TypedDict):
    name: str
    cdli: list[str]         # CDLI catalogue periods
    ebl: list[str]          # eBL script periods


# periods whose pairs read no eBL fragment though eBL holds some of theirs (cuneiform.periods), each with its reason.
# A version freeze of the training texts, not a judgement of eBL's Ur III editions: an evaluation gold may still be one
# (sealed_sets.EBL_SCRIPTS, every period's rule: the CDLI 2026 ATF, else one eBL transliteration of the period's
# script). ur3-heldout-v1 holds 9 such golds (IDEAS I-541 (b)): 1 of their 318 visible signs is outside the Ur III
# reader's vocabulary (2 of 21,524 in its 301 CDLI golds); F-0185's CDLI-vs-eBL Ur III gap was mostly the numeral
# notation gold parse v5 removed
NO_EBL_PAIRS = {"ur3": "Ur III's pairs (v1, v2) were built from CDLI texts only: taking eBL's Ur III fragments is a "
                       "new pair version"}
# per present period (cuneiform.periods, benchmark/current_recipe.json): the CDLI catalogue periods and eBL script
# periods whose texts train it
PERIODS: dict[str, Period] = {
    c: {"name": PER.get(c).name, "cdli": list(PER.get(c).cdli), "ebl": [] if c in NO_EBL_PAIRS else list(PER.get(c).ebl)}
    for c in PER.PRESENT}


def pairs_path(code: str, version: str = VERSION) -> Path:
    if code not in PERIODS:
        raise ValueError(f"unknown period code {code!r}: known {sorted(PERIODS)}")
    if version not in RECIPES:
        raise ValueError(f"unknown pair version {version!r}: known {sorted(RECIPES)}")
    return E.data_dir() / "derived" / "reading_pairs" / f"{code}_{version}.jsonl.gz"


def sources_path(pairs: Path) -> Path:
    p = Path(pairs)
    return p.with_name(p.name.replace(".jsonl.gz", "") + ".sources.json")


def sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_sha(ids: Iterable[str]) -> str:
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()


def guarded_eval_ids() -> set[str]:
    """Every evaluation tablet the pairs must not hold: each frozen set's still-guarded tablets (guarded_ids: a
    released part trains) and the other evaluation ids (eval_pids: the manifests, Tier B)."""
    out = set(E.eval_pids())
    for code, _role, ids, _src in E.frozen_sets():
        out |= set(E.guarded_ids(code, ids))
    return out - E.released_pids()


def eval_texts(ids: Iterable[str], tx: dict[str, str]) -> dict[str, list[ER.Ref]]:
    """The reference texts of each guarded evaluation id (evalrefs.lookup, IDEAS I-639): its gold file (data/gold, as
    scored), its frozen sets' golds, their declared converter variants and corrections, each distinct text apart; for
    an id with none of these, an eBL fragment's downloaded text, else its corpus text TX. An id with no text is left
    out of the screen (it has no text to copy); the builder lists those ids in the sidecar."""
    data = data_dir(E.ROOT)
    refs, _missing = ER.lookup(ids, gold_dir=data / "gold", frozen=ER.frozen_texts(E.frozen_sets(), E.bench),
                               ebl=lambda: ER.ebl_download_texts(data), corpus=(f"cdli {SNAPSHOT}", tx))
    return refs


class RefScreen:
    """The near-copy screen (NearCopyScreen) over every distinct reference text of the guarded evaluation ids
    (evalrefs.keyed: a text never joined to another of its id), its hits united by id. coverage: {id: evalrefs.MISSING,
    SHORT (every text under MIN_GRAMS 3-grams) or SCREENED} of IDS."""

    def __init__(self, refs: dict[str, list[ER.Ref]], ids: Iterable[str]) -> None:
        self.keys = ER.keyed(refs)
        self.screen = NearCopyScreen({k: text_grams(r.text, p) for k, (p, r) in self.keys.items()})
        tested = {self.keys[k][0] for k in self.screen.refs}
        self.coverage = {p: ER.MISSING if p not in refs else ER.SCREENED if p in tested else ER.SHORT
                         for p in sorted(set(ids))}
        self.texts = len(self.screen.refs)       # the reference texts screened

    def ids(self, reason: str) -> list[str]:
        return [p for p, r in self.coverage.items() if r == reason]

    def hits(self, g: CG.Grams) -> list[tuple[str, float, float, list[str]]]:
        """(evaluation id, Jaccard, coverage, the sources of every reference text of it that G carries) per id: the
        first such text's numbers (lookup order)."""
        out: dict[str, tuple[str, float, float, list[str]]] = {}
        order = {k: i for i, k in enumerate(self.keys)}           # lookup order within an id
        for k, jac, cov in sorted(self.screen.hits(g), key=lambda h: order[h[0]]):
            p, r = self.keys[k]
            if p in out:
                out[p][3].extend(s for s in r.sources if s not in out[p][3])
            else:
                out[p] = (p, jac, cov, list(r.sources))
        return [out[p] for p in sorted(out)]


def text_lines(src: str, pid: str, *, gold_parse: str = A.GOLD_PARSE) -> list[list[list[Any]]]:
    """line_tokens of every line with a sign, as JSON lists [sign, value, end, det, visible]."""
    out = []
    for L in A.parse(src, pid, **A.gold_parse_options(gold_parse)).lines:
        t = Rd.line_tokens(L)
        if t:
            out.append([list(x) for x in t])
    return out


def write_pairs(path: Path, rows: Iterable[dict[str, Any]]) -> tuple[int, int, int]:
    """Write rows ({"pid", "src", "lines"}) to a gzip JSONL file atomically (fixed mtime, so equal rows give equal
    bytes); (texts, lines, signs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = nl = ns = 0
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as g:
        for r in rows:
            g.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            n += 1; nl += len(r["lines"]); ns += sum(map(len, r["lines"]))
    os.replace(tmp, path)
    return n, nl, ns


def read_pairs(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the rows of a pair file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


# The gold parse a pair file's tokens were read under, for the sealed guard's text rule (sealedsets.text_hits compares
# the sealed golds read the same way; IDEAS I-567/I-596: v5 pairs split numerals the v4 frozen golds keep whole, so a
# copy of a sealed gold slipped past). A version that records none (v1, v2, v1w2 and their rows_of versions) was built
# before gold parse v5's numeral split (the RECIPES note above); it is compared under v1, the first parse the stamp
# names, beside the frozen golds' own parse (text_hits: a hit under either reading counts).
UNSTAMPED_PARSE = "v1"


def pairs_parse(gold_parse: str | None) -> str:
    """The gold parse a pair file's tokens are compared under: its recorded one (read_sources "gold_parse"), else
    UNSTAMPED_PARSE."""
    return gold_parse if gold_parse is not None else UNSTAMPED_PARSE


# Sign-level visibility (IDEAS I-596's review). Gold words v2 marks a whole word not visible when a gap is written in it
# (reading.line_words: a visible word has every sign visible and no gap), so the visible flags of its tokens are per
# word, while the sealed golds and the evaluation texts the guards compare are read per sign. A copy of a sealed gold
# whose words gaps break shows few visible signs there (I-567: K.12650 has 21 of its 50 signs visible in na_v1w2p5s, 45
# in na_v1) and slipped past every guard that reads visible signs: the sealed text rule and the near-copy screen. The
# guards read a version whose gold words are not v1 twice: its own rows, and the same texts' rows in its
# sign-level base (sign_level_base), a hit under either counting (fails closed). Tokens written by this code are per sign:
# reading.line_tokens reads atf.Sign.visible (since c81aba48be; in a-[...]-ta both a and ta are visible), so a recipe
# marked sign_visible (a1p7, IDEAS I-709) is its own sign-level base and gets one guard pass, over its own rows.
SIGN_LEVEL_BASES = {"v1w2": "v1"}    # v1w2: v1's texts under gold words v2 (i350_gold_words.py; no texts_of recorded)


def sign_level_base(version: str) -> str:
    """The version whose tokens mark visibility per sign for VERSION's texts: VERSION under gold words v1, else the
    version it keeps or re-tokenizes (RECIPES rows_of, texts_of; SIGN_LEVEL_BASES), followed until one is. A version
    with no such base stops (rule 4)."""
    if version not in RECIPES:
        raise ValueError(f"pairs {version}: no recipe (wordpairs.RECIPES), so no sign-level base is known")
    v = version
    while RECIPES[v]["gold_words"] != "v1" and not RECIPES[v].get("sign_visible", False):
        recipe = RECIPES[v]
        nxt = recipe.get("subset_of") or recipe.get("rows_of") or recipe.get("texts_of") or SIGN_LEVEL_BASES.get(v)
        if nxt is None:
            raise ValueError(f"pairs {version}: gold words {RECIPES[v]['gold_words']} mark visibility per word and "
                             f"{v} names no base under gold words v1 (wordpairs.SIGN_LEVEL_BASES)")
        v = nxt
    return v


def guard_views(code: str, version: str, rows: list[dict[str, Any]]) -> list[tuple[list[dict[str, Any]], str]]:
    """[(rows, the gold parse they were tokenized under)] the guards read for pair ROWS of CODE's VERSION: the rows,
    and when VERSION's visibility is per word, the same texts' rows in its sign-level base (the comment above). A text
    missing from the base stops (rule 4)."""
    out = [(rows, pairs_parse(RECIPES[version].get("gold_parse")))]
    base = sign_level_base(version)
    if base != version:
        ids = {r["pid"] for r in rows}
        f = pairs_path(code, base)
        read_sources(f)                               # the base's bytes are its sidecar's (stops otherwise)
        b = [r for r in read_pairs(f) if r["pid"] in ids]
        if missing := ids - {r["pid"] for r in b}:
            raise ValueError(f"{f.name} lacks {len(missing)} texts of pairs {version} (e.g. {sorted(missing)[:3]}): "
                             "their sign-level tokens are unknown to the guards (wordpairs.sign_level_base)")
        out.append((b, pairs_parse(RECIPES[base].get("gold_parse"))))
    return out


def sealed_problem(path: Path, side: dict[str, Any]) -> str | None:
    """The sealed sets' build-time guard on a pair file (cuneiform.sealedsets.train_problem): no text may be a sealed
    tablet or relative, the same object, or carry a sealed gold's text (read under the pairs' gold parse, pairs_parse),
    read through guard_views. SIDE: the file's sidecar (read_sources: its code, version). Nothing when no set is
    sealed."""
    from . import sealedguard as SG, sealedsets as SS
    if not E.CATALOGUE.sealed():
        return None
    for rows, parse in guard_views(side["code"], side["version"], list(read_pairs(path))):
        why = SS.train_problem(E.CATALOGUE, E.bench, _guard_rows(rows), SG.keys_of, parse)[0]
        if why not in (None, ""):
            return why
    return None


def _guard_rows(rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Pair rows as the sealed guard reads them: {"pid", "signs" (the visible signs, each line ended by <nl>)}."""
    return ({"pid": r["pid"], "signs": [s for ln in r["lines"] for s in [*(t[0] for t in ln if t[4]), "<nl>"]]}
            for r in rows)


def guarded_out(code: str, version: str, rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The ids of pair ROWS that the trainer's guards refuse, by guard: "sealed_sets" (sealedsets.train_hits: a sealed
    tablet or relative, the same object, a text carrying a sealed gold; none when no set is sealed) and
    "frozen_relatives" (sealedsets.frozen_exclusions: a record of an evaluation tablet under another id): what a
    re-tokenized version of pairs built before those guards leaves out (I-548). ROWS: CODE's pairs VERSION, read
    through guard_views."""
    from . import sealedguard as SG, sealedsets as SS
    sealed: set[str] = set()
    if E.CATALOGUE.sealed():
        for rs, parse in guard_views(code, version, rows):
            by_id, by_key, by_text, _unkeyed = SS.train_hits(E.CATALOGUE, E.bench, _guard_rows(rs), SG.keys_of, parse)
            sealed |= set(by_id) | set(by_key) | set(by_text)
    return dict(zip(GUARDED_OUT, (sorted(sealed), sorted({r["pid"] for r in rows} & SS.frozen_exclusions(E.bench))),
                    strict=True))


GUARDED_OUT = ("sealed_sets", "frozen_relatives")    # guarded_out's guards: a re-tokenized sidecar's left_out keys


def relatives_problem(ids: Iterable[str]) -> str | None:
    """The frozen sets' same-object guard on a pair file's texts IDS (IDEAS I-474; sealedsets.relatives_problem): a
    reader trained on pairs built before the guard could hold an evaluation tablet under another record."""
    from . import sealedsets as SS
    return SS.relatives_problem(E.bench, ids)[0]


def lines_of(rows: Iterable[dict[str, Any]]) -> list[list[tuple[Any, ...]]]:
    """Every line of the rows as line_tokens tuples (sign, value, end, det, visible)."""
    return [[tuple(t) for t in ln] for r in rows for ln in r["lines"]]


def gold_words_problem(version: str) -> str | None:
    """Why this code cannot build pairs VERSION, or None: text_lines cuts lines into reading.GOLD_WORDS words, and the
    version's recipe (RECIPES) may name other gold words (rule 4: a rebuild would write other tokens under its name)."""
    gw = RECIPES[version]["gold_words"]
    return None if gw == Rd.GOLD_WORDS else (
        f"pairs {version} are gold words {gw} (wordpairs.RECIPES), but this code cuts lines into gold words "
        f"{Rd.GOLD_WORDS} (reading.GOLD_WORDS): build them from a commit of gold words {gw}, or record a new version")


def gold_parse_problem(version: str) -> str | None:
    """Require the default parse stamp except for I-752's explicit v7 source reconstruction."""
    rec = RECIPES[version]
    if "gold_parse" not in rec:
        return (f"pairs {version} record no gold parse (wordpairs.RECIPES: built before the stamp, IDEAS I-548): record "
                f"a new version under gold parse {A.GOLD_PARSE}")
    expected = "v7" if version == "v1w2p7s" else A.GOLD_PARSE
    if expected not in A.GOLD_PARSES:
        return f"pairs {version} need unavailable gold parse {expected}"
    return None if rec["gold_parse"] == expected else (
        f"pairs {version} are gold parse {rec['gold_parse']} (wordpairs.RECIPES), but this code tokenizes under gold "
        f"parse {expected}: build them from a commit of gold parse {rec['gold_parse']}, or record "
        "a new version")


def write_sources(pairs: Path, rec: dict[str, Any]) -> Path:
    """The sidecar of PAIRS: REC (recipe, counts, left-out ids, screen hits) plus the SHA-1 of the pair file and of the
    used and guarded id lists. Written after the pair file, so it names the bytes it belongs to."""
    rec = dict(rec)
    rec["ids"] = sorted(rec["ids"]); rec["guarded"] = sorted(rec["guarded"])
    rec.update(pairs=Path(pairs).name, pairs_sha1=sha1_file(pairs), ids_sha1=ids_sha(rec["ids"]),
               guarded_sha1=ids_sha(rec["guarded"]), written=time.strftime("%Y-%m-%d %H:%M"))
    f = sources_path(pairs)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, f)
    return f


def read_sources(pairs: Path, check_file: bool = True) -> dict[str, Any]:
    """The sidecar of PAIRS, checked: its id lists against their SHA-1s and (check_file) the pair file against its
    SHA-1. A mismatch stops (ValueError): a sidecar of other pairs is never used. "gold_words" is the gold words
    version (reading.GOLD_WORDS, IDEAS I-350) the pairs' lines were cut into words under: the recipe's; a sidecar
    written before 2026-12-06 has none, and its pairs were built under v1, so it reads as v1 (explicitly, here only);
    a stamp other than its version's (RECIPES) stops, and so does a version with no recipe."""
    f = sources_path(pairs)
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: the pairs' sources are unknown (python -m cuneiform.word_pairs_build)")
    d = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(d, dict) and "form" in d:     # a release's public copy (I-725): it holds no evaluation side
        raise ValueError(f"{f}: a sidecar of form {d['form']!r} (a release's public copy, without the evaluation "
                         "side) is read only by the portable sidecar-only read (read_portable_sources); research, "
                         "scoring, training and set building read the research sidecar")
    bad = []
    if ids_sha(d["ids"]) != d["ids_sha1"]:
        bad.append("its ids do not match their SHA-1")
    if ids_sha(d["guarded"]) != d["guarded_sha1"]:
        bad.append("its guarded ids do not match their SHA-1")
    if check_file and sha1_file(Path(pairs)) != d["pairs_sha1"]:
        bad.append(f"it belongs to pair file SHA-1 {d['pairs_sha1'][:10]}, not this file's")
    bad += _stamp_problems(d)
    base = RECIPES.get(d.get("version", ""), {}).get("subset_of")
    if check_file and base is not None:
        parent = pairs_path(d["code"], base)
        origin = d.get("base_provenance", {})
        if (origin.get("from") != parent.name or origin.get("version") != base or origin.get("code") != d["code"]
                or origin.get("sources_sha1") != sha1_file(sources_path(parent))
                or origin.get("pairs_sha1") != sha1_file(parent)):
            bad.append("approved subset parent mismatch")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return d


def _stamp_problems(d: dict[str, Any]) -> list[str]:
    """What is wrong with the version and gold stamps of the sidecar D (read_sources, read_portable_sources); sets D's
    "gold_words" and "gold_parse" to its recipe's (a sidecar without the gold words stamp reads as v1: read_sources)."""
    bad = []
    if d.get("version") not in RECIPES:     # its stamps could not be checked (I-548: an unguarded v1w2p5 sits on disk)
        bad.append(f"its version {d.get('version')!r} has no recipe (wordpairs.RECIPES)")
    d["gold_words"] = (d.get("recipe") or {}).get("gold_words", "v1")   # unstamped: built before gold words v2 (above)
    if d.get("version") in RECIPES and RECIPES[d["version"]]["gold_words"] != d["gold_words"]:
        bad.append(f"its gold words {d['gold_words']} are not pairs {d['version']}'s (wordpairs.RECIPES)")
    d["gold_parse"] = (d.get("recipe") or {}).get("gold_parse")       # None: built before the stamp (RECIPES, I-548)
    if d.get("version") in RECIPES and RECIPES[d["version"]].get("gold_parse") != d["gold_parse"]:
        bad.append(f"its gold parse {d['gold_parse']} is not pairs {d['version']}'s (wordpairs.RECIPES)")
    return bad


# ---- a release's public copy of a sidecar (IDEAS I-725) -------------------------------------------------------------
# cuneiform.portable.word_sidecars writes it: the research sidecar's training side only (its KEEP), stamped with
# PUBLIC_SOURCES_FORM. Only the portable sidecar-only read takes it (read_portable_sources, called by
# word_layer.model_sources with sidecar_only); read_sources refuses it, and so does tablet_problem with scoring, so no
# research, scoring, training or set-building path can use it. What its training ids tell: anyone with the public
# corpus can list texts absent from the model's fitting and selection pool. These can include evaluation tablets.
# The public list can be smaller than the private guard when training used a single source (I-725).
PUBLIC_SOURCES_FORM = "cuneiform-word-sources-public-1"
PUBLIC_SOURCES_KEYS = frozenset({"form", "code", "version", "pairs", "pairs_sha1", "ids", "ids_sha1", "n_texts",
                                 "by_source", "recipe"})


def _public_shape_problem(d: dict[str, Any]) -> str | None:
    """Why the sidecar D (with a "form") is not a public copy's shape, or None: its form, its fields, its ids, recipe."""
    if d["form"] != PUBLIC_SOURCES_FORM:
        return f"sidecar form {d['form']!r} is not {PUBLIC_SOURCES_FORM!r}"
    if set(d) != PUBLIC_SOURCES_KEYS:
        return f"a public sidecar holds exactly {sorted(PUBLIC_SOURCES_KEYS)}, not {sorted(d)}"
    if not isinstance(d["ids"], list) or not all(isinstance(i, str) and i for i in d["ids"]):
        return "its ids are not a list of ids"
    if not isinstance(d["recipe"], dict):
        return "its recipe is not a mapping"
    return None


def read_portable_sources(pairs: Path) -> dict[str, Any]:
    """The sidecar of PAIRS for the portable sidecar-only read alone (word_layer.model_sources with sidecar_only, IDEAS
    I-335, I-725): a research sidecar exactly as read_sources(PAIRS, check_file=False) reads it, or a release's public
    copy (PUBLIC_SOURCES_FORM), checked as read_sources checks a research sidecar less the evaluation side it does not
    hold: its fields exactly PUBLIC_SOURCES_KEYS, its ids sorted, unique, matching their SHA-1 and n_texts, its
    version's recipe and gold stamps. No pair file is read: the caller checks the pairs' SHA-1 and the ids' SHA-1
    against the model's meta.json (model_sources). A mismatch stops (ValueError). The copy has no "guarded"."""
    f = sources_path(pairs)
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: the pairs' sources are unknown (python -m cuneiform.word_pairs_build)")
    d = json.loads(f.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or "form" not in d:
        return read_sources(pairs, check_file=False)
    return _checked_public(f, d)


def read_public_sidecar(f: Path) -> dict[str, Any]:
    """A release's public copy of a word model's sidecar at F (PUBLIC_SOURCES_FORM, IDEAS I-753: the file a release's
    word meta.json names by its install path), checked as read_portable_sources checks one; a missing file or any
    other form stops."""
    if not f.is_file():
        raise FileNotFoundError(f"{f} missing: the word model's training texts are unknown (reinstall the release)")
    d = json.loads(f.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or "form" not in d:
        raise ValueError(f"{f}: not a release's public sidecar (no form)")
    return _checked_public(f, d)


def _checked_public(f: Path, d: dict[str, Any]) -> dict[str, Any]:
    shape = _public_shape_problem(d)
    if shape is not None:
        raise ValueError(f"{f}: {shape}")
    ids, n = d["ids"], d["n_texts"]
    bad = []
    if ids != sorted(set(ids)):
        bad.append("its ids are not sorted and unique")
    if ids_sha(ids) != d["ids_sha1"]:
        bad.append("its ids do not match their SHA-1")
    if not isinstance(n, int) or isinstance(n, bool) or n != len(ids):
        bad.append(f"its n_texts {n!r} is not its {len(ids)} ids")
    bad += _stamp_problems(d)
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return d


def pair_ids() -> dict[str, str]:
    """{id: the pair file whose texts hold it} over every period's pair file (pairs_path, VERSION): the word models'
    training texts, from each file's checked sidecar (read_sources). A set builder leaves them out of a new set's pool
    (IDEAS I-394; I-372 found two tablets of nb-cdli-test2's first draw in nb_v1): a tablet whose text trained a word
    model cannot score the word layer (tablet_problem). A missing pair file stops (rule 4)."""
    out: dict[str, str] = {}
    for code in PERIODS:
        f = pairs_path(code)
        if not f.is_file():
            raise FileNotFoundError(f"{f} missing: the word models' training texts cannot be listed "
                                    "(python -m cuneiform.word_pairs_build)")
        for i in read_sources(f)["ids"]:
            out.setdefault(i, f.name)
    return out


def tablet_problem(tablets: Iterable[str], sources: dict[str, Any], scoring: bool = True,
                   screened: Iterable[str] = ()) -> str | None:
    """Why a word model trained on the pairs of SOURCES may not read (or, scoring, be scored on) these tablets, or
    None. View pseudo-tablets (<pid>__v<k>) count as their tablet. A tablet whose text trained the model stops it;
    with scoring, so does a tablet the pairs were screened against neither at build time (SOURCES' guarded ids) nor
    by today's re-screen (SCREENED, rescreen's "guarded": a set frozen after the build whose copies the re-screen
    found none of). The pairs' own re-screen is the caller's (rescreen_problem; runwords.score_problem runs both)."""
    if scoring and "form" in sources:    # a release's public copy holds no guarded ids (read_portable_sources)
        raise ValueError(f"the sidecar of {sources.get('pairs')} is a public copy ({sources['form']!r}): nothing is "
                         "scored with it, since it records no evaluation tablet the pairs were guarded against")
    ids = {t.split("__v")[0] for t in tablets}
    trained = ids & set(sources["ids"])
    if trained:
        return (f"{len(trained)} tablets trained the word model ({sources.get('pairs') or 'its training pairs'}), "
                f"e.g. {sorted(trained)[:3]}")
    if scoring:
        unguarded = ids - set(sources["guarded"]) - set(screened)
        if unguarded:
            return (f"{len(unguarded)} tablets were not guarded when {sources['pairs']} was built nor by today's "
                    f"re-screen (no evaluation tablet?), e.g. {sorted(unguarded)[:3]}")
    return None


# ---- the re-screen against today's guards (IDEAS I-566) -------------------------------------------------------------
# A pair file is screened when it is built, against the evaluation sets, near-copy lists and same-object records of that
# day. Sets frozen later, records found later and the sealed sets were never screened against it: the v1 pairs held
# records of val tablets under other ids and sealed holdings (F-0221), and the scorer trusted "guarded at build time".
# rescreen runs today's guards over a pair file's texts; every reader that scores a word model (runwords.score_problem),
# writes words for evaluation tablets (runwords.guard, add_words.py) or trains one (train_reading_tagger.py) stops on a
# hit (rescreen_problem): no fallback. The guards, each over the pair file's texts:
#   guarded      an evaluation tablet's own id (guarded_eval_ids today)
#   exclusions   evalsets.text_exclusions under the newest near-copy list and the newest same-object list: near-twins,
#                carved-out tests, near-copies, museum twins, the frozen relatives' same-object records, the sealed sets'
#                tablets and relatives
#   sealed       sealedsets.train_hits: a sealed tablet or relative, the same object by museum key, a sealed gold's text
#   near_copy    the build's near-copy screen (RefScreen, hop 1) against every distinct reference text of today's guarded
#                evaluation ids (evalrefs.lookup, I-639: gold file, frozen set golds, their converter variants and
#                corrections; else an eBL fragment's downloaded text, else the corpus text), the hits united by id
# Rule r2 (IDEAS I-595) added a word-content screen that refused composition parallels (texts sharing an evaluation
# tablet's words, not the same object, its own text or a near-verbatim copy); the owner removed it on 2026-12-13:
# parallels stay in training under the 2026-12-05 relatives policy (F-0187), and the clean-subset score
# (cleansubset.words_inputs, I-597) is the "without relatives" view. r3 is r2 less that screen: r1's four guards with
# the fixes merged since (the frozen held-out golds in the near-copy screen, the sealed text rule under the pairs' gold
# parse, the sign-level view of word-level pairs). Since 2026-12-13 the sealed text rule is the leak guard's one
# near-verbatim test (copygrams.near_verbatim; its runs leg and composition counts are gone: they refused formulaic
# siblings, which train under F-0187); the fingerprint's thresholds carry it.
# The result is cached under the data root (cache/wordpairs_rescreen), keyed by the rule, the pair file's SHA-1 and a
# fingerprint of today's guards (the ids, every reference text with its sources and the reference lookup's version, the
# corpus file when an id falls back to it, the sealed files): a changed gold, reference or set recomputes it.
RESCREEN_RULE = "r3"     # r1 (I-566): the four guards; r2 (I-595): + content, removed; r3: r2 less content (above)
SAME_OBJECT_NEWEST = list(E.SAME_OBJECT_EXCLUDE)[-1]
RESCREEN_GUARDS = ("guarded", "exclusions", "sealed", "near_copy")
RESCREEN_LISTED = ("near_copy",)     # the guards whose hits are records ({"other", "eval", ...}), not ids


def rows_grams(rows: Iterable[dict[str, Any]]) -> dict[str, frozenset[tuple[str, ...]]]:
    """{pid: visible sign 3-grams over the whole text, the line break a token} of pair ROWS: text_grams over the signs
    the row holds (line_tokens' visible signs are text_grams' signs: x and restored signs left out)."""
    return {r["pid"]: CG.grams([[t[0] for t in ln if t[4]] for ln in r["lines"]]) for r in rows}


def today_guards() -> dict[str, Any]:
    """Today's guards over training texts (the comment above): {"guarded", "exclusions" (id sets), "gold" ({guarded id:
    its distinct reference texts, evalrefs.lookup: gold file, frozen set golds, their converter variants and
    corrections, else an eBL fragment's downloaded text}), "no_gold" (guarded ids with none: their corpus text is the
    screen's, read only when the screen runs), "sealed" (a set is sealed: sealedsets.train_hits runs), "fingerprint"}.
    The frozen golds matter for the held-out and D6 sets' ids that have no gold file (IDEAS I-595, I-639). The
    fingerprint holds every reference text with its sources (evalrefs.fingerprint) and, when an id falls back to the
    corpus, the corpus file's size and time: a new or changed reference recomputes a cached screen."""
    from . import sealedsets as SS
    guarded = guarded_eval_ids()
    excl = E.text_exclusions(E.NEWEST_NEAR_COPIES) | E.same_object_exclusions(SAME_OBJECT_NEWEST)
    data = data_dir(E.ROOT)
    docs = SS.docs(E.CATALOGUE, E.bench) if E.CATALOGUE.sealed() else {}
    gold, no_gold = ER.lookup(guarded, gold_dir=data / "gold", frozen=ER.frozen_texts(E.frozen_sets(), E.bench),
                              ebl=lambda: ER.ebl_download_texts(data))
    sealed_sha = hashlib.sha1(json.dumps(docs, sort_keys=True, default=str).encode()).hexdigest()
    h = hashlib.sha1()
    for part in (RESCREEN_RULE, ids_sha(guarded), ids_sha(excl), ids_sha(no_gold), SNAPSHOT, sealed_sha,
                 str(JAC), str(COV), str(MIN_EVAL_GRAMS), str(MIN_GRAMS), A.GOLD_PARSE, A.EBL_CONVERTER,
                 SS.TEXT_RULE, ER.fingerprint(gold), _corpus_key() if no_gold else ""):
        h.update(part.encode() + b"\0")
    return {"guarded": guarded, "exclusions": excl, "gold": gold, "no_gold": no_gold, "sealed": bool(docs),
            "fingerprint": h.hexdigest()}


def _corpus_key() -> str:
    """The corpus ATF file of SNAPSHOT as a fingerprint part: its size and modification time (a missing snapshot
    stops, corpus.snapshot_dir)."""
    from . import corpus as C
    st = (C.snapshot_dir(SNAPSHOT) / C.ATF_FILE).stat()
    return f"cdli {SNAPSHOT} {st.st_size} {st.st_mtime_ns}"


def screen_rows(rows: list[dict[str, Any]], g: dict[str, Any], parse: str) -> dict[str, list[Any]]:
    """The hits of today's guards G (today_guards) on pair ROWS, tokenized under gold parse PARSE (pairs_parse: the
    sealed text rule reads the sealed golds the same way), by guard (RESCREEN_GUARDS): the ids, and for near_copy the
    hits ({other, eval, jaccard, coverage, references}: the sources of the evaluation id's reference texts it
    carries); and the guarded ids the near-copy screen could not test, "no_text" (no reference text) and "short" (every
    reference text under MIN_GRAMS 3-grams)."""
    from . import sealedguard as SG, sealedsets as SS
    ids = {r["pid"] for r in rows}
    sealed: set[str] = set()
    if g["sealed"]:
        by_id, by_key, by_text, _unkeyed = SS.train_hits(E.CATALOGUE, E.bench, _guard_rows(rows), SG.keys_of, parse)
        sealed = set(by_id) | set(by_key) | set(by_text)
    refs = {p: list(v) for p, v in g["gold"].items()}
    if g["no_gold"]:                                   # the corpus text, as the build's screen (eval_texts)
        from . import corpus as C
        more, _missing = ER.lookup(g["no_gold"], gold_dir=data_dir(E.ROOT) / "gold", frozen={},
                                   corpus=(f"cdli {SNAPSHOT}", C.texts(SNAPSHOT)))
        refs |= more
    screen = RefScreen(refs, g["guarded"])
    grams = rows_grams(rows)
    near = [{"other": p, "eval": e, "jaccard": j, "coverage": c, "references": src}
            for p in sorted(grams) for e, j, c, src in screen.hits(grams[p])]
    return {"guarded": sorted(ids & g["guarded"]), "exclusions": sorted(ids & g["exclusions"]),
            "no_text": screen.ids(ER.MISSING), "short": screen.ids(ER.SHORT),
            "sealed": sorted(sealed), "near_copy": near}


def screen_views(code: str, version: str, rows: list[dict[str, Any]], g: dict[str, Any]) -> dict[str, list[Any]]:
    """screen_rows over CODE's pair ROWS of VERSION read through guard_views: the hits of each view merged (the id
    lists united; a (text, evaluation text) record kept from the first view that finds it, its "view" named)."""
    out: dict[str, list[Any]] = {}
    for i, (ps, parse) in enumerate(guard_views(code, version, rows)):
        view = "own" if i == 0 else "sign_level_base"
        hits = screen_rows(ps, g, parse)
        for k, v in hits.items():
            if k in RESCREEN_LISTED:
                seen = {(h["other"], h["eval"]) for h in out.get(k, [])}
                out[k] = out.get(k, []) + [h | {"view": view} for h in v if (h["other"], h["eval"]) not in seen]
            else:
                out[k] = sorted(set(out.get(k, [])) | set(v))
    return out


def hit_ids(hits: dict[str, list[Any]]) -> set[str]:
    """The pair texts screen_rows' HITS name."""
    return ({p for k in ("guarded", "exclusions", "sealed") for p in hits[k]}
            | {h["other"] for k in RESCREEN_LISTED for h in hits[k]})


_RESCREENS: dict[tuple[str, str], dict] = {}


def rescreen_cache() -> Path:
    """Where rescreen keeps its results: under the data root, shared by every checkout that reads it."""
    return data_dir(E.ROOT) / "cache" / "wordpairs_rescreen"


def rescreen(pairs: Path) -> dict[str, Any]:
    """PAIRS re-screened against today's guards (the comment above): {"key" (rule, pairs SHA-1, guards' fingerprint),
    "pairs", "hits" (screen_rows), "left_out" (the texts hit, sorted), "guarded" (today's guarded evaluation ids: the
    tablets the screen covered), "computed"}. Cached under the data root by key; the pair file is checked against its
    sidecar (read_sources)."""
    side = read_sources(pairs)
    g = today_guards()
    parse = pairs_parse(side["gold_parse"])
    base = sign_level_base(side["version"])
    key = {"rule": RESCREEN_RULE, "pairs_sha1": side["pairs_sha1"], "guards": g["fingerprint"], "gold_parse": parse,
           "sign_level_base": None if base == side["version"]
           else read_sources(pairs_path(side["code"], base))["pairs_sha1"]}
    parse = f"{parse}{'b' if key['sign_level_base'] else ''}"    # the cache name: the two-view screens differ
    mem = (key["pairs_sha1"], key["guards"] + parse)
    if mem in _RESCREENS:
        return _RESCREENS[mem]
    f = rescreen_cache() / f"{key['pairs_sha1'][:16]}.{key['guards'][:16]}.{parse}.json"
    if f.is_file():
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("key") == key:
            _RESCREENS[mem] = d
            return d
    hits = screen_views(side["code"], side["version"], list(read_pairs(pairs)), g)
    no_text = hits.pop("no_text")              # guarded ids the near-copy screen skipped: no reference text,
    short = hits.pop("short")                  # or every reference text under MIN_GRAMS 3-grams (I-639)
    d = {"key": key, "pairs": side["pairs"], "hits": hits, "left_out": sorted(hit_ids(hits)),
         "guarded": sorted(set(g["guarded"]) - set(no_text) - set(short)), "not_screened_no_text": no_text,
         "not_screened_short": short, "references": ER.VERSION, "computed": time.strftime("%Y-%m-%d %H:%M")}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(f)
    _RESCREENS[mem] = d
    return d


# Stated exceptions to the re-screen, each with its reason (rule 4): {pair file name: {"pairs_sha1" (the bytes),
# "texts" (how many texts it hit), "texts_sha1" (ids_sha of exactly those texts: any other hit set stops), "uses"
# (RESCREEN_USES it allows; never "train"), "why"}}. None today: the four record models' entries of 2026-12-13 (Ur III
# 313, OB P270737, NB K.15477, BM.32975, K.2903, NA K.11016, K.163, all through the sealed text rule's runs leg and
# joined-sign containment) came out with that rule, replaced by the leak guard's near-verbatim test, which refuses
# none of those texts (notebook/findings/records/2026-12-13_guard-consolidation.md). The data check
# test_word_models_of_record_pass_todays_rescreen fails on an entry no record uses or whose hits changed.
RESCREEN_USES = ("train", "words", "score")
RESCREEN_EXCEPTIONS: dict[str, dict] = {}


def val_only_ids() -> set[str]:
    """The ids of frozen val sets (evalsets.frozen_sets, role "val") that no test or sealed set holds (mb-val3 shares
    tablets with mb-test): the tablets a stated re-screen exception may write words for and be scored on."""
    sets, sealed = E.frozen_sets(), set(E.CATALOGUE.sealed())
    other = {p for c, role, ids, _s in sets if role == "test" or c in sealed for p in ids}
    return {p for _c, role, ids, _s in sets if role == "val" for p in ids} - other


def rescreen_exception(d: dict[str, Any], use: str, tablets: Iterable[str] | None) -> dict[str, Any] | None:
    """The stated exception (RESCREEN_EXCEPTIONS) that lets re-screen D's pairs be USEd on TABLETS, or None: these
    bytes, exactly these hits and all of them by the sealed guard, USE among its uses (never "train"), and every
    evaluation tablet among TABLETS a val-only one (val_only_ids; view pseudo-tablets count as their tablet)."""
    ex = RESCREEN_EXCEPTIONS.get(d["pairs"])
    if (ex is None or use == "train" or use not in ex["uses"] or tablets is None
            or ex["pairs_sha1"] != d["key"]["pairs_sha1"] or ex["texts"] != len(d["left_out"])
            or ex["texts_sha1"] != ids_sha(d["left_out"]) or sorted(d["hits"]["sealed"]) != d["left_out"]
            or any(d["hits"][k] for k in RESCREEN_GUARDS if k != "sealed")):
        return None
    ev = {t.split("__v")[0] for t in tablets} & guarded_eval_ids()
    return ex if ev <= val_only_ids() else None


def rescreen_problem(pairs: Path, use: str, tablets: Iterable[str] | None = None) -> str | None:
    """Why a word model trained on PAIRS may not be USEd (RESCREEN_USES: trained, write an evaluation tablet's words,
    be scored): its texts hold what today's guards refuse (rescreen), or None. No fallback (rule 4): the pairs are
    rebuilt without those texts (build_reading_pairs.py CODE <base>r3, a rows_of recipe under the rule in force) and
    the model retrained; only a stated exception (rescreen_exception, on TABLETS: the tablets the words are written
    for or scored on; None, as a trainer passes, never matches one) passes."""
    if use not in RESCREEN_USES:
        raise ValueError(f"unknown re-screen use {use!r}: known {RESCREEN_USES}")
    d = rescreen(pairs)
    if not d["left_out"]:
        return None
    if rescreen_exception(d, use, tablets) is not None:
        return None
    n = {k: len(v) for k, v in d["hits"].items()}
    return (f"{d['pairs']} holds {len(d['left_out'])} texts today's guards refuse ({n}; e.g. {d['left_out'][:3]}): "
            "its words would look better than they are; rebuild the pairs without them (a rows_of version, "
            "wordpairs.RECIPES) and retrain (IDEAS I-566)")
