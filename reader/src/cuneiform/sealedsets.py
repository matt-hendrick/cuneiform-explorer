"""The held-out benchmark's guards (IDEAS I-460; owner 2026-12-05: a public, versioned held-out benchmark per period,
out of all our training, LMs and dev sets with its twins and near-copies; no read limit): everything a benchmark set
takes out of training, derived from the catalogue's status `held-out` alone, so a set frozen with that status is
guarded with nothing else to remember. (The module keeps its first name, "sealed", in its identifiers.)

A benchmark set's frozen file (scripts/data/sealed_sets.py freeze-carve) holds its tablets ("test"), their relatives
("relatives": {tablet: {"records": the object's other records and eBL ids, "texts": its near-copies and the texts of its
composition}}), the museum keys of its objects ("museum_keys"), its gold ("gold") and the gold's visible signs
("gold_signs", as the face indexes write them: cuneiform.sealedguard.gold_signs). From them:

  exclusions     the tablets and every relative: evalsets.training_exclusions (and through it text_exclusions, every
                 face, line, LM, word-model and pseudo-label builder) and evalsets.lm_eval_ids hold them unconditionally,
                 whatever SAME_OBJECT or NEAR_COPIES says. They are not in eval_pids(): a sealed set is carved out of the
                 training pool, so the face sets built before it hold its tablets, as they hold ur3-test2's and the other
                 carved-out sets' (evalsets.ur3_test2_pids); those sets stay usable to reproduce a model (PRE_SEAL=1 in
                 train_face, recorded), and such a model never reads the set (read_problem)
  lm_problem     an LM decoding a sealed tablet must exclude the tablet and every relative, or never have read them (its
                 source pool): evalsets.lm_read_problem runs it after its own checks, so neither a legacy LM's warning nor
                 the near-copy and same-object versions in force wave a sealed read through
  train_problem  the build-time guard (train_face.py, at every training run; build_signlm.py and the reading tagger
                 through text_problem): no data row may be a sealed tablet or relative by id, the same object by museum
                 key, or carry the text of a sealed gold (sign 3-grams: §69's formula at the composition thresholds,
                 Jaccard .5 / containment .6 of >= 30 3-grams), so data added later (a new period, a reclaim, a join, a
                 pseudo-labelled photo, a reading pair) cannot bring a relative back unseen
  guard          a model reads a benchmark tablet (under any of its names: sealed_of) only when its whole lineage
                 (itself, every init and encoder init, every teacher of a pseudo-labelled dir) was trained with the
                 set's frozen file excluded (meta.json "sealed_excluded": {code: SHA-1}): a model trained on the
                 benchmark is no reader of it. There is no read limit (owner 2026-12-05): models are chosen on val,
                 every release reports on the benchmark, and the reads are recorded in the registry as any other
  published list the exclusions as one plain file per version (exclusion_rows / exclusion_text: each id with its
                 periods and reasons), and its contamination check (python -m cuneiform.heldout_check: training ids or a
                 model's lineage against it)
  museum table   the guards match a CDLI P-number by museum key through a frozen table (museum_table, the file
                 MUSEUM_TABLE in benchmark/guards, written by scripts/data/sealed_sets.py museum-table): every catalogue
                 record of every CDLI snapshot whose museum keys meet a benchmark tablet's, with the keys they share.
                 The snapshots are fixed, so the table is the catalogue lookup itself, read without the catalogue: a
                 portable read's guard runs on its guard files alone, and no trainer loads the catalogue for it. An id
                 that is no P-number (an eBL or museum id) is keyed by itself (table_keys)

Forward only (the owner's decision of 2026-12-04, FORWARD_ONLY): a held-out set binds what is built from the day it
is frozen (its file's "frozen"), never what was built before. A set frozen from today's corpus holds tablets that the
face sets, pools, pairs and LMs built before it hold, and that every model of that time (W included) trained on: those
artifacts are not violations, and the exclusion versions frozen before it (training_exclusions v5, v6, v8, the
relatives file v4) stay as they were frozen (built_before: the view of the sets an artifact built on a day was bound
by). What the rule leaves unchanged: every build from the freeze on reads training_exclusions with the sets in it, and
every training run passes the build-time guard (train_problem), on old data as on new; a lineage that trained on
the sets (W and its descendants, every model of record) may keep training on its data only with PRE_SEAL=1,
recorded, and then never reads the sets (guard); a clean new lineage leaves them out.

This module imports no other cuneiform module at import (evalsets imports it); its callers pass the catalogue, the
benchmark path function and the data root."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import MissingInputError
from cuneiform import facetarget as FT, ondisk as OD, ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    Grams = frozenset[tuple[str, ...]]     # a text's sign 3-grams

_PNUM = re.compile(r"P\d{6}")
# The sealed sets' recorded rules (cuneiform.sealed_relatives) that are near-verbatim or same-object evidence; their
# other rules ("composition", "composition key ...") name composition relatives, which train (dropped exception,
# 2026-12-13, cuneiform.leakguard)
NEAR_RULES = ("§69", "v5 coverage .8", "v6 partial duplicate", "the build-time guard's sign 3-gram rule",
              "museum key ")
TEXT_RULE = "near-verbatim numeral-names"   # text_hits' test (copygrams.near_verbatim, numerals respelled; was
#                                            "joined+runs-barred"); a re-screen's fingerprint names it
EXCLUDED_KEY = "sealed_excluded"    # meta.json: the sealed set codes whose exclusion was in force at training
# The frozen sets' relatives (IDEAS I-474; the owner's policy of 2026-12-05; cuneiform.leakguard, 2026-12-13):
# cuneiform.compositions.RELATIVES_FILE (benchmark/guards), per evaluation tablet its same-object records (other ids,
# museum twins and hedged joins) and its near-verbatim texts (v5; copygrams.near_verbatim), out of every training input
# with no override, and its flagged composition relatives (other manuscripts and composites, which stay in training;
# cuneiform.cleansubset scores each set on all its tablets and on the clean subset beside it). The behaviour
# frozen_relatives (feature_flags, always on) names the version in force, the one every build from I-472 on runs
# (leakguard.VERSION); v4 (whose "derived" class took a composite out as well, and whose same-object records held a
# near-identical whole text) stays readable for the models, LMs and sets stamped with it:
#   frozen_exclusions  out_of_training (a version's same_object, derived and near_verbatim), every id of them: v4 in
#                      evalsets.training_exclusions and text_exclusions (what the builds before v5 read), v5 in
#                      leakguard.exclusions
#   relatives_problem  train_face's build-time guard: a data row that is one stops the run
#   unmeasured_problem train_face's pool check: a row of a face set built under the guard that the file never
#                      measured (compositions.POOL_FILE) stops the run (the file is rebuilt over a pool that holds it)
#   flagged            each tablet's flagged relatives; unclean_records: these and out_of_training, for
#                      cuneiform.cleansubset
#   required_problem   the read guards of RELATIVES_REQUIRED: a read of such a set by a model whose lineage trained
#                      without the guard, or with an LM built without it, stops (any version's stamp is the guard)
# They are not in docs() (the sealed sets'), so lm_eval_ids and the read guards of the other sets are as before.
# Same-object records the relatives rule could not find (IDEAS I-598): pairs confirmed by hand from both texts and the
# catalogue, such as a CDLI record catalogued as "BM —" (no museum key) whose pseudo-label reads an evaluation gold sign
# for sign. A frozen, versioned list in benchmark/guards (CONFIRMED; a later case is a new version holding the earlier
# entries), read by out_of_training beside the relatives file's same-object records, so frozen_exclusions and
# everything above that reads it hold them with no override. The relatives file's stamp (stamp) does not cover it: the
# read guards, the LM stamps and the clean subsets' caches compare that stamp, and this list only adds exclusions, which
# every build-time guard reads live; the self-training pool records confirmed_stamp beside the relatives stamp.
CONFIRMED = "same_object_confirmed_v0.json"
RELATIVES_BEHAVIOUR = "frozen_relatives"
RELATIVES = {"v4": "frozen_relatives_v4.json", "v5": "frozen_relatives_v5.json"}
POOLS = {"v4": "frozen_relatives_v4_pool.txt", "v5": "frozen_relatives_v4_pool.txt"}
OUT_OF_TRAINING = {"v4": ("same_object", "derived"), "v5": ("same_object", "near_verbatim")}   # never train
# A candidate relatives file: a proposed version not in force (I-541: v6-candidate-v7parse) that one build measures by
# naming it explicitly (cuneiform.relativescandidate.register, from build_signlm.py --relatives-candidate FILE), in its
# own process only: {version: (file, pool file)}. It takes v5's classes (OUT_OF_TRAINING["v5"]). It is never the version
# in force (relatives_version is unchanged), and stamped() accepts only RELATIVES' versions, so no read guard or check in
# another process takes an artifact stamped with it until the version is adopted into RELATIVES.
CANDIDATES: dict[str, tuple[Path, Path]] = {}
RELATIVES_REQUIRED = {
    "mc-ob-test1": "never read: its first read is by a model whose whole lineage trained, and with an LM built, with "
                   "the same-object guard in force (I-474)"}


def relatives_version() -> str:
    """The version of the behaviour frozen_relatives (feature_flags.BEHAVIOURS; no override turns it off)."""
    from cuneiform.settings import feature_flags as FF
    return FF.behaviour(RELATIVES_BEHAVIOUR)


def _unknown(v: str) -> ValueError:
    return ValueError(f"unknown frozen_relatives version {v!r}: known {sorted(RELATIVES)}, candidates {sorted(CANDIDATES)}")


def _relatives_path(bench: Callable[[str], Path], v: str) -> Path:
    """The file of version V: an adopted one's (RELATIVES, in benchmark/guards) or a registered candidate's."""
    if v in RELATIVES:
        return bench(RELATIVES[v])
    if v not in CANDIDATES:
        raise _unknown(v)
    return CANDIDATES[v][0]


def _classes(v: str) -> tuple[str, ...]:
    """The classes of version V that never train (OUT_OF_TRAINING; a registered candidate takes v5's)."""
    _relatives_path(Path, v)                     # an unknown version stops
    return OUT_OF_TRAINING.get(v, OUT_OF_TRAINING["v5"])


def relatives_file(bench: Callable[[str], Path], version: str | None = None) -> dict[str, Any]:
    """The relatives file of VERSION (None: the one in force; a candidate once registered); a missing file stops (rule
    4)."""
    v = relatives_version() if version is None else version
    p = _relatives_path(bench, v)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the frozen sets' relatives ({RELATIVES_BEHAVIOUR} {v}) are missing")
    return _doc(str(p), p.stat().st_mtime)


def confirmed_same_object(bench: Callable[[str], Path]) -> dict[str, dict[str, str]]:
    """{evaluation tablet: {another record of its object: why}} of CONFIRMED (I-598); a missing or malformed file stops
    (rule 4)."""
    p = bench(CONFIRMED)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the confirmed same-object records ({CONFIRMED}) are missing")
    same = _doc(str(p), p.stat().st_mtime).get("same_object")
    if not isinstance(same, dict) or not all(
            isinstance(v, dict) and v and all(isinstance(w, str) and w.strip() for w in v.values())
            for v in same.values()):
        raise ValueError(f"{p}: 'same_object' must map each evaluation tablet to {{record: its reason}}")
    return {t: dict(v) for t, v in same.items()}


def confirmed_stamp(bench: Callable[[str], Path]) -> dict[str, str]:
    """What a build records of CONFIRMED: {"file", "sha1"} (line ends read as LF, as stamp)."""
    import hashlib
    confirmed_same_object(bench)
    return {"file": CONFIRMED, "sha1": hashlib.sha1(bench(CONFIRMED).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}


def records_stamps(bench: Callable[[str], Path]) -> dict[str, dict[str, str]]:
    """What a result computed from out_of_training / unclean_records (the clean subsets) records and is compared with:
    {"relatives": stamp, "confirmed": confirmed_stamp}; a cached result holding other values (or none) is stale."""
    return {"relatives": stamp(bench), "confirmed": confirmed_stamp(bench)}


def records_stale(d: dict[str, Any], bench: Callable[[str], Path]) -> bool:
    """Whether a cached result D (its "relatives" and "confirmed" keys) was computed under other records than today's:
    a relatives stamp no version of the file holds today (stamped: a v4 result stays readable) or another CONFIRMED."""
    return not stamped(bench, d.get("relatives") or {}) or bool(d.get("confirmed") != confirmed_stamp(bench))


def out_of_training(bench: Callable[[str], Path], version: str | None = None) -> dict[str, set[str]]:
    """{evaluation tablet: its records that never train, every id of them}: VERSION's classes (OUT_OF_TRAINING; v4:
    the same object and the composites derived from it; v5: the same object and the near-verbatim texts; a file
    lacking one stops), and the confirmed same-object records (CONFIRMED, I-598)."""
    v_ = version or relatives_version()
    d = relatives_file(bench, v_)
    out: dict[str, set[str]] = {}
    for key in _classes(v_):
        for t, v in d[key].items():
            out.setdefault(t, set()).update(v)
    for t, recs in confirmed_same_object(bench).items():
        out.setdefault(t, set()).update(recs)
    return out


def frozen_exclusions(bench: Callable[[str], Path], version: str | None = None) -> set[str]:
    """Every record of an evaluation tablet that never trains under VERSION (out_of_training, CONFIRMED's records
    with them), by every id of it."""
    out: set[str] = set()
    for v in out_of_training(bench, version).values():
        out |= v
    return out


def flagged(bench: Callable[[str], Path], version: str | None = None) -> dict[str, set[str]]:
    """{evaluation tablet: its flagged composition relatives, every id of them} (they stay in training)."""
    return {t: set(v) for t, v in relatives_file(bench, version)["flagged"].items()}


def unclean_records(bench: Callable[[str], Path], version: str | None = None) -> dict[str, set[str]]:
    """{evaluation tablet: every record of it the relatives file names: the same object, the near-verbatim texts (v5;
    v4: the derived composites), the flagged relatives and the other evaluation tablets that are its relatives
    (eval_relatives)}: a tablet any of which a read's model or LM trained on is outside the clean subset (the review's
    F1: a same-object record a lineage kept, such as W's K.3013 for K.2936, counts as well). v5 names every record v4
    does (its flagged hold v4's derived composites) and its near-verbatim texts."""
    out = {t: set(v) for t, v in out_of_training(bench, version).items()}
    for t, v in [*flagged(bench, version).items(), *relatives_file(bench, version)["eval_relatives"].items()]:
        out.setdefault(t, set()).update(v)
    return out


def stamp(bench: Callable[[str], Path], version: str | None = None) -> dict[str, str]:
    """What a build records of the guard: {"version", "sha1"} of the file of VERSION (None: the one in force), its
    line ends read as LF (a Windows clone with core.autocrlf checks the file out with CRLF: the same file)."""
    import hashlib
    v = relatives_version() if version is None else version
    relatives_file(bench, v)
    return {"version": v, "sha1": hashlib.sha1(_relatives_path(bench, v).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}


def stamped(bench: Callable[[str], Path], got: dict[str, Any]) -> bool:
    """Whether GOT ({"version", "sha1"}: an LM build's or a clean-subset file's record) is the stamp of a version of
    RELATIVES as its file is today: each version is the guard for what was built under it."""
    v = got.get("version")
    return v in RELATIVES and {k: got.get(k) for k in ("version", "sha1")} == stamp(bench, v)


def withdrawn_releases() -> set[str]:
    """The released tablets whose release the lead withdrew (compositions.WITHDRAWN_RELEASES): they do not train."""
    from . import compositions as K
    return set(K.WITHDRAWN_RELEASES)


def with_aliases(ids: set[str], keep: set[str]) -> set[str]:
    """IDS and every other id of them (cuneiform.idaliases: an eBL fragment and the P-number it carries name one
    object) less KEEP: training_exclusions matches an excluded text by any of its ids."""
    from . import compositions as K
    return ids | K.aliases_of(ids, keep)


def relatives_problem(bench: Callable[[str], Path], pids: Iterable[str], version: str | None = None
                      ) -> tuple[str | None, int]:
    """(why training must stop, or None; how many of PIDS are same-object records of an evaluation tablet):
    train_face's build-time guard. The file holds every id, so a row naming the object by another id is caught."""
    ex = frozen_exclusions(bench, version)
    hit = sorted(set(pids) & ex)
    if not hit:
        return None, 0
    return (f"the data holds {len(hit)} records of evaluation tablets under another id, museum number or near-identical "
            f"text (e.g. {hit[:3]}; {RELATIVES_BEHAVIOUR} {version or relatives_version()}, cuneiform.sealedsets): "
            "rebuild the face sets (their builders leave them out) or leave them out with EXCLUDE_PIDS; no override "
            "lets the same object train"), len(hit)


@lru_cache(maxsize=2)
def _pool(path: str, mtime: float) -> frozenset[str]:
    del mtime
    return frozenset(Path(path).read_text(encoding="utf-8").split())


def pool_ids(bench: Callable[[str], Path], version: str) -> frozenset[str]:
    """Every text the relatives file of VERSION measured (POOLS); a missing file stops (rule 4)."""
    p = bench(POOLS[version]) if version in POOLS else CANDIDATES[version][1] if version in CANDIDATES else None
    if p is None:
        raise _unknown(version)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the pool the frozen sets' relatives {version} measured is missing")
    return _pool(str(p), p.stat().st_mtime)


def unmeasured_problem(bench: Callable[[str], Path], pids: Iterable[str], version: str,
                       close: Callable[[set[str]], set[str]]) -> tuple[str | None, list[str]]:
    """(why training must stop, or None; the PIDS the relatives file of VERSION never measured): a row of a face set
    built under the guard whose text (by any of its ids, CLOSE: idaliases.close) is not in the measured pool may carry
    a gold the rule never saw (a new source after the file was built). The fix is a rebuild of the file over a pool
    that holds the set (scripts/data/build_guard_tables.py relatives --face-dirs ... DIR)."""
    pool = pool_ids(bench, version)
    out = sorted(p for p in set(pids) if p not in pool and not close({p}) & pool)
    if not out:
        return None, []
    return (f"{len(out)} tablets of face sets built under the guard were never measured by {RELATIVES_BEHAVIOUR} "
            f"{version} (e.g. {out[:3]}; its pool: the CDLI snapshot and face sets it names): rebuild the relatives "
            "file over a pool that holds their sets (scripts/data/build_guard_tables.py relatives --face-dirs), a new "
            "version"), out


def required_problem(bench: Callable[[str], Path], codes: Iterable[str], models_without: list[str],
                     lm_build: dict[str, Any] | None) -> str | None:
    """Why a read of the RELATIVES_REQUIRED sets among CODES may not run: a model of the reader's lineage trained without it (MODELS_WITHOUT: their meta.json EXCLUDED_KEY lacks it), or the LM's build
    (LM_BUILD; None: no LM) records another stamp than the file in force."""
    need = [c for c in codes if c in RELATIVES_REQUIRED]
    if not need:
        return None
    why = []
    if models_without:
        why.append(f"the reader's lineage holds models trained without it: {models_without[:4]}")
    got = {k: (lm_build.get("frozen_relatives") or {}).get(k) for k in ("version", "sha1")} if lm_build is not None else {}
    if lm_build is not None and not stamped(bench, got):
        why.append(f"its LM was built with {got if any(got.values()) else 'no frozen_relatives stamp'}, not a "
                   f"version of the guard ({', '.join(RELATIVES)}; in force {stamp(bench)})")
    return (f"{', '.join(need)}: {'; '.join(why)} ({'; '.join(RELATIVES_REQUIRED[c] for c in need)})") if why else None


@lru_cache(maxsize=8)
def _doc(path: str, mtime: float) -> dict[str, Any]:
    """The frozen file at PATH; MTIME is part of the cache key, so a rewritten file is read again."""
    del mtime
    return json.loads(Path(path).read_text(encoding="utf-8"))


def doc_of(cat: Any, bench: Callable[[str], Path], code: str) -> dict[str, Any]:
    """The frozen file of set CODE, whatever its status now (a released set is scored on it); missing stops."""
    p = bench(cat.sets[code].source.file)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the frozen file of sealed set {code} is missing")
    return _doc(str(p), p.stat().st_mtime)


def frozen_sha1(cat: Any, bench: Callable[[str], Path], code: str) -> str:
    import hashlib
    return hashlib.sha1(bench(cat.sets[code].source.file).read_bytes()).hexdigest()


def docs(cat: Any, bench: Callable[[str], Path]) -> dict[str, dict[str, Any]]:
    """{code: frozen file} of every sealed set of the catalogue CAT; a missing file stops (rule 4)."""
    return {code: doc_of(cat, bench, code) for code in cat.sealed()}


FORWARD_ONLY = ("owner 2026-12-04: the sealed sets judge only models trained after the carve; W and every current "
                "model trained on these tablets")


def built_before(cat: Any, bench: Callable[[str], Path], day: str) -> list[str]:
    """The sealed sets that bind an artifact built on DAY (ISO date) under the forward-only rule (FORWARD_ONLY, the
    module docstring): those frozen on or before it. An artifact built before a set's freeze is not judged by it."""
    return [c for c in cat.sealed() if str(doc_of(cat, bench, c)["frozen"]) <= day]


def ids(cat: Any, bench: Callable[[str], Path]) -> set[str]:
    return {p for d in docs(cat, bench).values() for p in d["test"]}


def near_text(rules: Iterable[str]) -> bool:
    """Whether a sealed relative text's recorded RULES name it near-verbatim or the same object (NEAR_RULES), not only
    a composition relative ("composition", "composition key ...")."""
    return any(r.startswith(NEAR_RULES) for r in rules)


def relatives_by_tablet(cat: Any, bench: Callable[[str], Path], version: str = "v4") -> dict[str, set[str]]:
    """{sealed tablet: its records and texts}: under the guard v4 every text the frozen file names; from v5 (the
    consolidation of 2026-12-13: composition relatives train) the texts whose rules name them near-verbatim
    (near_text). Another version stops."""
    if version not in RELATIVES and version not in CANDIDATES:
        raise _unknown(version)
    out: dict[str, set[str]] = {}
    for d in docs(cat, bench).values():
        for p in d["test"]:
            r = d["relatives"][p]
            texts = r["texts"] if version == "v4" else {q for q, rules in r["texts"].items() if near_text(rules)}
            out[p] = set(r["records"]) | set(texts)
    return out


def exclusions(cat: Any, bench: Callable[[str], Path], version: str = "v4") -> set[str]:
    """Every sealed tablet and every relative of guard VERSION (relatives_by_tablet): out of every training build and
    LM of that version, unconditionally. v4: what evalsets.training_exclusions holds (the builds before v5 read it)."""
    out: set[str] = ids(cat, bench)
    return out.union(*relatives_by_tablet(cat, bench, version).values())


def lm_problem(sets: tuple[Any, Callable[[str], Path], Callable[[str], set[str]]], read: set[str],
               excluded: Iterable[str] | None, src: set[str] | None, version: str = "v4") -> str | None:
    """Why an LM may not decode the sealed tablets among READ (under any of their names: sealed_of; SETS: the catalogue,
    the benchmark path function, the museum keys of an id): one of them or a relative of the guard VERSION the LM was
    built under (relatives_by_tablet) is neither in its recorded exclusions (EXCLUDED; None: it records none) nor
    outside its source pool (SRC; None: unknown)."""
    cat, bench, keys_of = sets
    rel = relatives_by_tablet(cat, bench, version)
    hit = sorted({p for _c, p in sealed_of(cat, bench, read, keys_of).values()})
    if not hit:
        return None
    ex = set(excluded or ())
    held = {p: sorted(c) for p in hit
            if (c := ({p} | rel[p]) - ex & (src if src is not None else ({p} | rel[p])))}
    if not held:
        return None
    return (f"the LM may hold the text of {len(held)} sealed tablets or their relatives (e.g. "
            f"{', '.join(f'{p}: {c[:2]}' for p, c in sorted(held.items())[:3])}): a sealed read decodes with an LM "
            "built after the carve, its relatives excluded (cuneiform.sealedsets)")


# ---- the published exclusion list --------------------------------------------------------------------------------------
# One plain file per benchmark version (benchmark/guards/heldout_exclude_v<k>.txt): "#" header lines, then one line per
# id, "id<TAB>periods<TAB>reasons" (periods and reasons joined by "," and "; "), sorted by id. Written from the sets'
# tablets and relatives (exclusion_rows: a dry run's draw, or the frozen files, which have the same "test" and
# "relatives"); read by the contamination checker (cuneiform.heldout_check.read_list).
EXCLUDE_FILE = "heldout_exclude_v1.txt"   # the published exclusion list of v1 (sealed_sets.py exclude-list; heldout_check)


def exclusion_rows(sets: dict[str, dict[str, Any]]) -> dict[str, tuple[set[str], set[str]]]:
    """{id: (periods, reasons)} of every id that must stay out of training, LMs and dev sets, from SETS ({code:
    {"period", "test", "relatives": {tablet: {"records", "texts": {id: rules}}}}}): each benchmark tablet, the other
    records of its object (museum twins, eBL ids and links: the same-object rule) and the texts of its gold (near-copies
    and same-composition texts, with the rules each met)."""
    out: dict[str, tuple[set[str], set[str]]] = defaultdict(lambda: (set(), set()))

    def add(i: str, per: str, why: str) -> None:
        out[i][0].add(per)
        out[i][1].add(why)
    for code, d in sets.items():
        per = d["period"]
        for p in d["test"]:
            add(p, per, f"benchmark tablet ({code})")
            r = d["relatives"][p]
            for q in r["records"]:
                add(q, per, f"same object as {p} (another record)")
            for q, rules in r["texts"].items():
                add(q, per, f"text of {p}'s gold ({', '.join(sorted(rules))})")
    return dict(out)


def exclusion_text(rows: dict[str, tuple[set[str], set[str]]], header: list[str]) -> str:
    """The list's file: HEADER as "#" lines, then the ROWS sorted by id (deterministic: no date, no order of input)."""
    lines = [f"# {h}" if h else "#" for h in header] + ["# id\tperiods\treasons"]
    lines += [f"{i}\t{','.join(sorted(ps))}\t{'; '.join(sorted(ws))}" for i, (ps, ws) in sorted(rows.items())]
    return "\n".join(lines) + "\n"


# ---- the build-time guard ----------------------------------------------------------------------------------------------
def text_hits(cat: Any, bench: Callable[[str], Path], texts: dict[str, Grams],
              parse: str | None = None) -> dict[str, list[str]]:
    """{text id: the sealed tablets whose gold it carries (copygrams.near_verbatim)} of TEXTS ({id: copygrams nl_grams}),
    the sealed tablets' own ids and their relatives under the guard in force aside (those the id rule catches). PARSE:
    the gold parse (atf.GOLD_PARSES) TEXTS were tokenized under. A set frozen under another parse has its golds read
    again under PARSE as well (IDEAS I-567/I-596: pairs tokenized under v5 split numerals that the v4 frozen golds keep
    whole, so their 3-grams never met), and a text is a hit under either reading (fails closed)."""
    from cuneiform import copygrams as CG
    own = exclusions(cat, bench, relatives_version())
    out: dict[str, set[str]] = defaultdict(set)
    for golds in CG.gold_readings(docs(cat, bench), parse):
        for q, hit in gold_hits(golds, texts, own).items():
            out[q].update(hit)
    return {q: sorted(v) for q, v in out.items()}


def gold_hits(golds: dict[str, Grams], texts: dict[str, Grams], own: set[str]) -> dict[str, list[str]]:
    """{text id: the GOLDS ({tablet: its grams}) it carries (copygrams.near_verbatim)} of TEXTS ({id: grams}), OWN
    aside: the build-time guard's text rule, and the freeze's check that the carve's relatives miss none of it."""
    from cuneiform import copygrams as CG
    screen = CG.Screen(golds)
    out: dict[str, list[str]] = {}
    for q, g in texts.items():
        if q in own:
            continue
        hit = [p for p, _j, _c in screen.hits(g)]
        if hit:
            out[q] = hit
    return out


def key_hits(cat: Any, bench: Callable[[str], Path], ids: Iterable[str],
             keys_of: Callable[[str], set[str]]) -> dict[str, list[str]]:
    """{id: the museum keys it shares with a sealed tablet (KEYS_OF an id)} of IDS outside the sealed tablets and
    relatives of the guard in force: the build-time guard's museum-key rule (train_hits, text_problem), which a
    builder applies to its pool before fitting as well (lmbuild.lm_inputs, I-638). A hit is a match under the rule,
    not a confirmed same object: an unprefixed v1 key or one abbreviation shared by two collections can collide
    (I-638's two Ur III records); the rule leaves both out and the build records the keys."""
    own = exclusions(cat, bench, relatives_version())
    sealed_keys = {k for d in docs(cat, bench).values() for ks in d["museum_keys"].values() for k in ks}
    out: dict[str, list[str]] = {}
    for q in set(ids) - own:
        if shared := keys_of(q) & sealed_keys:
            out[q] = sorted(shared)
    return out


def train_hits(cat: Any, bench: Callable[[str], Path], rows: Iterable[dict[str, Any]],
               keys_of: Callable[[str], set[str]],
               parse: str | None = None) -> tuple[list[str], list[str], dict[str, list[str]], int]:
    """train_problem's matches of ROWS ({"pid", "signs"}) against the sealed sets: (the ids that are a sealed tablet or
    relative, the ids of the same object by museum key, {id: the sealed golds its text carries}, the ids with no
    museum key). A builder that leaves them out (wordpairs' re-tokenized versions, I-548) reads the ids from here.
    PARSE: the gold parse the rows were tokenized under (text_hits). The relatives are those of the guard in force
    (relatives_by_tablet); the text rule is copygrams.near_verbatim."""
    from cuneiform import copygrams as CG
    own = exclusions(cat, bench, relatives_version())
    signs: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        signs[r["pid"]] += FT.signs_only(r["signs"]) + ["<nl>"]   # I-537: an <x> target is no sign of the text
    by_id = sorted(set(signs) & own)
    keys = {p: keys_of(p) for p in set(signs) - own}
    by_key = sorted(key_hits(cat, bench, keys, keys.__getitem__))
    by_text = text_hits(cat, bench, {p: CG.row_grams(s) for p, s in signs.items()}, parse)
    # an id with no museum key (a placeholder "BM -" number): held by id, text and photo only, counted (rule 4: never a
    # silent pass). A P-number is keyed through the museum table, which names only the keys it shares with a sealed
    # tablet, so an empty answer for it is a match ruled out, not a missing key.
    unkeyed = sum(1 for p, ks in keys.items() if not ks and not _PNUM.fullmatch(p))
    return by_id, by_key, by_text, unkeyed


def train_problem(cat: Any, bench: Callable[[str], Path], rows: Iterable[dict[str, Any]],
                  keys_of: Callable[[str], set[str]], parse: str | None = None) -> tuple[str | None, dict[str, Any]]:
    """(why training must stop, or None; what the data holds of the sealed sets) for face ROWS ({"pid", "signs"}): a
    sealed tablet or relative by id, the same object by museum key (KEYS_OF a row id), or a text carrying a sealed
    gold. Nothing when no set is sealed."""
    if not cat.sealed():
        return None, {}
    by_id, by_key, by_text, unkeyed = train_hits(cat, bench, rows, keys_of, parse)
    found = {"id": len(by_id), "museum_key": len(by_key), "text": len(by_text)}
    if not any(found.values()):
        return None, found | {"no_museum_key": unkeyed}
    eg = (by_id + by_key + sorted(by_text))[:3]
    return (f"the data holds sealed tablets, their relatives or their text ({found}; e.g. {eg}): rebuild it "
            "(training_exclusions holds the sealed sets), leave them out with EXCLUDE_PIDS, or set PRE_SEAL=1 to "
            "reproduce a model built before the carve, which then never reads a sealed set (cuneiform.sealedsets)"), found


def text_problem(cat: Any, bench: Callable[[str], Path], texts: dict[str, Grams],
                 keys_of: Callable[[str], set[str]]) -> str | None:
    """The build-time guard of a text-only build (an LM: cuneiform.sealedguard.text_problem parses its ATF): TEXTS
    {id: copygrams nl_grams} holding a sealed tablet or a relative by id, the same object by museum key (KEYS_OF an id),
    or a sealed gold's text."""
    if not cat.sealed():
        return None
    own = exclusions(cat, bench, relatives_version())
    by_id = sorted(set(texts) & own)
    by_key = sorted(key_hits(cat, bench, texts, keys_of))
    by_text = text_hits(cat, bench, {q: g for q, g in texts.items() if q not in own})
    if not (by_id or by_key or by_text):
        return None
    return (f"the texts hold {len(by_id)} sealed tablets or relatives, {len(by_key)} matches by museum key (not confirmed same objects) "
            f"and {len(by_text)} texts carrying a sealed gold (e.g. {(by_id + by_key + sorted(by_text))[:3]}): leave "
            "them out (training_exclusions; cuneiform.sealedsets)")


# ---- the read guard ----------------------------------------------------------------------------------------------------


def sealed_of(cat: Any, bench: Callable[[str], Path], read: Iterable[str],
              keys_of: Callable[[str], set[str]]) -> dict[str, tuple[str, str]]:
    """{read id: (code, sealed tablet)} of every read id that is a sealed tablet, one of its records (an eBL id, a
    museum alias) or the same object by museum key (KEYS_OF): a read under any of a sealed tablet's names is a sealed
    read, and scores as that tablet."""
    return tablets_of(docs(cat, bench), read, keys_of)


def tablets_of(frozen: dict[str, dict[str, Any]], read: Iterable[str],
               keys_of: Callable[[str], set[str]]) -> dict[str, tuple[str, str]]:
    """sealed_of over the frozen files FROZEN ({code: file})."""
    names: dict[str, tuple[str, str]] = {}
    keys: dict[str, tuple[str, str]] = {}
    for code, d in frozen.items():
        for p in d["test"]:
            for n in [p, *d["relatives"][p]["records"]]:
                names[n] = (code, p)
            for k in d["museum_keys"][p]:
                keys[k] = (code, p)
    out = {}
    for q in read:
        hit = names.get(q) or next((keys[k] for k in sorted(keys_of(q)) if k in keys), None) if names or keys else None
        if hit:
            out[q] = hit
    return out


def label_teachers(d: Path, resolve: Callable[[str], Path], depth: int = 0) -> list[str] | None:
    """The models whose reads labelled the face dir D (its teachers.json: select_pseudo, wildcard_pseudo), [] when its
    labels are recorded as gold (drops.json "gold_source": a CDLI snapshot, or a texts file that holds no pseudo-labels:
    texts_teachers), the teachers its texts file's sidecar records (atf.pseudo_labels), a relabelled set's gold text
    (_relabelled), a subset's source's (subset.json), else None: the labels' source is not recorded, or a
    pseudo-labelled dir (its name, a selection or wildcard record, a pseudo texts source) names no teachers. RESOLVE: a repo-relative path to its place (evalsets.repo_path). A sealed reader's lineage walks this
    (rule 4: never a pass on what is not known)."""
    if (d / "teachers.json").is_file():
        return list(json.loads((d / "teachers.json").read_text(encoding="utf-8"))["teachers"])
    if pseudo_marked(d) or depth > 8:
        return None
    if (d / "relabel.json").is_file():
        return _relabelled(d, resolve)
    if (d / "subset.json").is_file():          # a subset of another set's rows: its labels
        rec = json.loads((d / "subset.json").read_text(encoding="utf-8"))
        return label_teachers(resolve(Path(rec["source"]).as_posix()), resolve, depth + 1)
    drops = d / "drops.json"
    gs = ODF.FaceSetDrops.read(drops).as_dict().get("gold_source") if drops.is_file() else None
    if not gs:
        return None
    return [] if not gs.get("texts_file") else texts_teachers(gs["texts_file"], resolve)


def pseudo_marked(d: Path) -> bool:
    """Whether the data dir D shows itself pseudo-labelled without saying by whom: named for pseudo-labels, or holding a
    pseudo-label writer's selection or wildcard record (select_pseudo's selection.jsonl, wildcard_pseudo's
    wildcard.json). label_teachers then knows no teachers (None); pseudo_labelled stops."""
    return "pseudo" in d.name or (d / "selection.jsonl").exists() or (d / "wildcard.json").exists()


def pseudo_labelled(d: Path, resolve: Callable[[str], Path]) -> bool:
    """Whether the texts of the face or line set D are pseudo-labels (a model's reads of untransliterated photos) rather
    than corpus transliterations: label_teachers names teachers for it (teachers.json, which every pseudo-label
    writer records, a pseudo texts file's sidecar, a subset's source's). A dir whose labels' source is recorded as gold,
    or not recorded at all and with no mark of pseudo-labels (pseudo_marked; a subset: its source's), is gold. A
    pseudo-marked dir that names no teachers stops (ValueError, rule 4): write its teachers.json (the models whose
    reads made its labels), as the writers do. Read by the corpus table's backlog status (registry.coverage)."""
    t = label_teachers(d, resolve)
    if t is not None and len(t) > 0:
        return True
    if t is None:
        src = d
        for _ in range(9):
            if pseudo_marked(src):
                via = f"its source {src}" if src != d else "its name or its selection / wildcard record"
                raise ValueError(f"{d}: pseudo-labelled ({via}) but no teachers.json names the models whose reads made "
                                 'its labels: write one ({"teachers": [model dirs]}, as select_pseudo / '
                                 "wildcard_pseudo / composite_pseudo do)")
            if not (src / "subset.json").is_file():
                break
            src = resolve(Path(json.loads((src / "subset.json").read_text(encoding="utf-8"))["source"]).as_posix())
    return False


def _relabelled(d: Path, resolve: Callable[[str], Path]) -> list[str] | None:
    """The labels' source of a relabelled set (relabel_faces.py: every target re-derived from the gold text the build
    reads, build_face_dataset.gold_texts(TRAIN_DIR), the images linked from the source set): relabel.json's texts file
    when recorded; a TEXTS_FILE its SOURCE.txt names but relabel.json does not, unknown (None); else TRAIN_DIR's
    texts.jsonl, if it is no newer than the relabel (else unknown); with none, the CDLI corpus (gold: [])."""
    rec = json.loads((d / "relabel.json").read_text(encoding="utf-8"))
    src = (d / "SOURCE.txt").read_text(encoding="utf-8") if (d / "SOURCE.txt").is_file() else ""
    tf = rec.get("texts_file")
    if not tf and "TEXTS_FILE=" in src:
        return None
    if not tf and rec.get("train_dir"):
        f = resolve(Path(rec["train_dir"]).as_posix()) / "texts.jsonl"
        if f.is_file() and f.stat().st_mtime > (d / "relabel.json").stat().st_mtime:
            return None
        tf = str(f) if f.is_file() else None
    elif tf is None or tf == "":
        return None
    return [] if tf is None else texts_teachers(tf, resolve)


LABELS_KEY = "labels"   # a texts sidecar's labels: {"kind": "pseudo", "teachers": [model dir, ...]}


def pseudo_labels(teachers: Iterable[str]) -> dict[str, object]:
    """A pseudo-labelled texts file's sidecar "labels" (atf.write_texts labels=...): the kind and the models whose
    reads made them, which a sealed reader's lineage walks (texts_teachers; the fourth review's H3)."""
    t = sorted({str(x) for x in teachers})
    if not t:
        raise ValueError("pseudo-labels name the models whose reads made them (no teacher given)")
    return {"kind": "pseudo", "teachers": t}


def run_teachers(runs: Iterable[str], runs_dir: Path | str | None = None) -> list[str]:
    """The models (config.json "model") whose reads RUNS (run names under RUNS_DIR, default the checkout's) are,
    sorted: the teachers of labels made from them."""
    from cuneiform.paths import repo_files as AR
    from . import ondisk as OD
    return sorted({str(OD.RunConfig.read(AR.run_dir(r, runs=runs_dir) / "config.json").as_dict()["model"])
                   for r in runs})


def texts_teachers(texts_file: str, resolve: Callable[[str], Path]) -> list[str] | None:
    """The teachers of TEXTS_FILE's labels: [] when they are gold, the models its sidecar's "labels" names when they are
    pseudo-labels (pseudo_labels, which every pseudo-label writer records), None when they may be pseudo-labels
    whose teachers are not recorded: a sidecar whose labels are of no known kind, or without labels whose source says
    "pseudo" anywhere (composite, wildcard, plain: the fourth review's H3), or a file under a dir named for
    pseudo-labels; with no sidecar, the dated rule of atf.texts_converter (no texts file had one before
    CONVERTER_V1_DATE, pseudo_texts.py's always since) clears a file written before that date, and nothing else."""
    import datetime as dt

    from . import atf as A
    f = Path(texts_file) if Path(texts_file).is_absolute() else resolve(Path(texts_file).as_posix())
    m = A.texts_meta_path(f)
    named = any("pseudo" in part.lower() for part in f.parts)
    if m.is_file():
        meta = json.loads(m.read_text(encoding="utf-8"))
        lab = meta.get(LABELS_KEY)
        if isinstance(lab, dict):
            t = lab.get("teachers")
            if lab.get("kind") == "gold" and not named:
                return []
            return [str(x) for x in t] if lab.get("kind") == "pseudo" and isinstance(t, list) and t else None
        return None if named or "pseudo" in str(meta.get("source", "")).lower() else []
    old = f.is_file() and dt.date.fromtimestamp(f.stat().st_mtime) < dt.date.fromisoformat(A.CONVERTER_V1_DATE)
    return [] if old and not named else None


def lineage_models(model_dir: Path, lineage: Callable[[Path], dict[str, Any]], teachers: Callable[[Path], list[str] | None],
                   resolve: Callable[[str], Path], external: Callable[[str], Any]) -> tuple[set[str], list[str]]:
    """(every model in MODEL_DIR's lineage: itself, its inits' and encoder init's lineages, the teachers of its
    pseudo-labelled dirs; what cannot be walked). TEACHERS(dir): the models whose reads labelled a data dir ([] for a
    gold-labelled one), None when its labels' source is not recorded (sealedguard.teachers), which is unwalkable (rule
    4); an encoder init that is neither a pinned external weight file (lineage's "external") nor a model dir is
    unwalkable too (EXTERNAL: evalsets.external_weight)."""
    out: set[str] = set()
    bad: list[str] = []

    def walk(lin: dict[str, Any]) -> None:
        out.add(lin["model"])
        if lin.get("source") == "unknown":
            bad.append(f"{lin['model']}: lineage unknown")
        for d in lin.get("data") or []:
            t = teachers(resolve(str(d.get("dir", ""))))
            if t is None:
                bad.append(f"{lin['model']}: {d.get('dir')}'s labels' source is not recorded (teachers.json for a "
                           "pseudo-labelled dir, drops.json gold_source, or a relabel / subset record's source)")
            for m in t or []:
                if Path(m).name not in out:
                    walk(lineage(resolve(m) if "/" in m else resolve(f"data/models/{m}")))
        enc = lin.get("encoder_init")
        if enc and enc != "none" and not external(enc):
            md = resolve(enc)
            md = md if md.is_dir() else md.parent
            if (md / "meta.json").is_file():
                walk(lineage(md))
            else:
                bad.append(f"{lin['model']}: encoder_init {enc} is neither a pinned external weight nor a model")
        for a in lin.get("ancestors") or []:
            walk(a)
    walk(lineage(model_dir))
    return out, bad


MUSEUM_TABLE = "heldout_museum_v1.json"     # benchmark/guards (the module docstring's museum table)


def table_keys(cat: Any, bench: Callable[..., Path], i: str, union: Callable[[str], set[str]]) -> set[str]:
    """The museum keys the guards match the id I by: a CDLI P-number by the museum table (the keys its catalogue
    records, in every snapshot, share with a benchmark tablet: evalsets.id_museum_keys without reading the catalogue),
    any other id by itself with dots as spaces (UNION: museumkeys.museum_keys_union). A table written for other frozen
    files than the sealed sets of CAT stops (a new or changed set writes it again: sealed_sets.py museum-table)."""
    if not _PNUM.fullmatch(i):
        return union(i.replace(".", " "))
    p = bench(MUSEUM_TABLE, must_exist=False)
    if not p.is_file():
        raise MissingInputError(reason=f"{p} missing: the held-out guards match P-numbers by it "
                                       "(scripts/data/sealed_sets.py museum-table)", path=str(p))
    frozen, keys = _table_at(str(p), p.stat().st_mtime)
    if frozen != (want := excluded_files(cat, bench)):
        sys.exit(f"{p} was written for the frozen files {frozen}, the held-out sets are {want}: write it again "
                 "(scripts/data/sealed_sets.py museum-table)")
    return keys.get(i, set())


@lru_cache(maxsize=2)
def _table_at(path: str, mtime: float) -> tuple[dict[str, str], dict[str, set[str]]]:
    del mtime                                 # the cache key: a rewritten table is read again
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    frozen: dict[str, str] = dict(d["frozen"])
    return frozen, {p: set(ks) for p, ks in d["keys"].items()}


def exclusions_to_train(cat: Any, bench: Callable[[str], Path], version: str = "v4") -> set[str]:
    """The sealed sets' tablets and relatives of guard VERSION in evalsets.training_exclusions (exclusions), but none
    under PRE_SEAL=1: a run that continues or reproduces a lineage built before the sets were frozen (FORWARD_ONLY)
    draws its rows, val split and selection set as that lineage did, and the build-time guard records what it holds of
    the sets (sealedguard.check), so it is never read on them."""
    from cuneiform.settings import feature_flags as FF
    return set() if FF.get("PRE_SEAL") else exclusions(cat, bench, version)


def museum_table(frozen: dict[str, dict[str, Any]], catalogue_keys: Iterable[tuple[str, set[str]]],
                 snapshots: list[str], files: dict[str, str]) -> dict[str, Any]:
    """The museum table of the sealed sets FROZEN ({code: frozen file}, their files' SHA-1s FILES) over
    CATALOGUE_KEYS ((P-number, its museum keys in every snapshot of SNAPSHOTS)): {P-number: the keys it shares with
    a sealed tablet}, for every record that shares one."""
    held = {k for d in frozen.values() for ks in d["museum_keys"].values() for k in ks}
    keys = {p: sorted(ks & held) for p, ks in catalogue_keys if ks & held}
    return {"_note": "The held-out benchmark's museum table (cuneiform.sealedsets, the museum table): every CDLI "
                     "P-number of the snapshots whose museum keys meet a benchmark tablet's, with the keys they share; "
                     "the guards match a P-number by it (table_keys). Written by scripts/data/"
                     "sealed_sets.py museum-table; a new sealed set or snapshot writes it again.",
            "snapshots": list(snapshots), "frozen": dict(sorted(files.items())),
            "keys": dict(sorted(keys.items()))}


def excluded_files(cat: Any, bench: Callable[[str], Path]) -> dict[str, str]:
    """meta.json EXCLUDED_KEY of a run trained now: {code: SHA-1 of the frozen file} of every sealed set."""
    return {c: frozen_sha1(cat, bench, c) for c in cat.sealed()}


def pre_carve(models: set[str], want: dict[str, str], data: Path) -> list[str]:
    """The MODELS whose meta.json does not record each sealed set of WANT ({code: frozen file SHA-1}) as excluded at
    training under that same file (EXCLUDED_KEY)."""
    out = []
    for m in sorted(models):
        f = data / "models" / m / "meta.json"
        got = (OD.ModelMeta.read(f).as_dict() if f.is_file() else {}).get(EXCLUDED_KEY)
        if not isinstance(got, dict) or any(got.get(c) != sha for c, sha in want.items()):
            out.append(m)
    return out


def guard(src: tuple[Any, Callable[[str], Path], Callable[[str], set[str]]], read: Iterable[str],
          model_dir: Path | None, lineage: tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any], Path]) -> str | None:
    """Why MODEL_DIR may not read the ids READ, or None (the module docstring's guard): SRC (the catalogue, the
    benchmark path function, the museum keys of an id), MODEL_DIR the reader (None: nothing to check), LINEAGE
    (evalsets.model_lineage, a dir's teachers, the path resolver, evalsets.external_weight, the data root)."""
    cat, bench, keys_of = src
    codes = sorted({c for c, _p in sealed_of(cat, bench, read, keys_of).values()})
    if not codes or model_dir is None:
        return None
    return lineage_problem((cat, bench), codes, Path(model_dir), lineage)


def lineage_problem(sets: tuple[Any, Callable[[str], Path]], codes: list[str], model_dir: Path,
                    lineage: tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any], Path]) -> str | None:
    """Why MODEL_DIR may not read the held-out benchmark sets CODES: its lineage holds a model trained before the carve
    or without the sets' frozen files excluded, or a part that cannot be walked (guard)."""
    cat, bench = sets
    fn, teachers, resolve, external, data = lineage
    models, bad = lineage_models(model_dir, fn, teachers, resolve, external)
    want = {c: sha for c, sha in excluded_files(cat, bench).items() if c in codes}
    pre = pre_carve(models, want, data)
    if bad or pre:
        return (f"{', '.join(codes)}: held-out benchmark; {model_dir.name}'s lineage holds models trained before the "
                f"carve or without its exclusion ({pre[:4]}; meta.json {EXCLUDED_KEY}) or parts that cannot be walked "
                f"({bad[:3]}): no model trained on the benchmark is an init, a teacher or a reader of it")
    return None


def relatives_stamp_key(version: str | None = None) -> str:
    """The key of meta.json EXCLUDED_KEY under which a training run records the relatives file it trained under
    (sealedguard.meta_fields: {"frozen-relatives-<version>": its SHA-1}, beside the sealed sets' {code: SHA-1});
    VERSION None: the one in force."""
    return f"frozen-relatives-{relatives_version() if version is None else version}"


def relatives_read_problem(bench: Callable[[str], Path], frozen: list[tuple[str, str, list[str], str]], read: set[str],
                           model_dir: Path | None,
                           lineage: tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any],
                                          Path]) -> str | None:
    """required_problem for a read of READ by MODEL_DIR (None: a check before the model is known): FROZEN
    evalsets.frozen_sets(), LINEAGE as guard()'s. The model's whole lineage must record a version of the relatives file
    (RELATIVES, its file as today) in its meta.json (EXCLUDED_KEY, as train_face writes it: sealedguard.meta_fields); a part that cannot be walked
    counts as without it."""
    codes = [c for c, _r, i, _s in frozen if c in RELATIVES_REQUIRED and read & set(i)]
    if not codes:
        return None
    without: list[str] = []
    if model_dir is not None:
        fn, teachers, resolve, external, data = lineage
        models, bad = lineage_models(Path(model_dir), fn, teachers, resolve, external)
        missing: list[set[str]] = [set(pre_carve(models, {relatives_stamp_key(v): stamp(bench, v)["sha1"]}, data))
                                   for v in RELATIVES]
        without = sorted(missing[0].intersection(*missing[1:])) + bad   # without every version's stamp
    return required_problem(bench, codes, without, None)
