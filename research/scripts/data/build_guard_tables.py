"""Write the frozen tables of the composition guard (IDEAS I-474), under benchmark/guards:
  keys     composition_keys_v1.json (cuneiform.compositions.build): both CDLI snapshots' catalogues and ATF >>Q links,
           the eBL chapters' manuscripts (ebl_chapter_manuscripts_v0.json) and the eBL export's CDLI links
  aliases  id_aliases_v1.json (cuneiform.idaliases.build): the eBL export's and the photo selections' CDLI links
  relatives  the relatives file (compositions.RELATIVES_FILE) and its pool file (cuneiform.compositions.relatives_doc):
           per evaluation tablet (evalsets.lm_eval_ids, the sealed sets under v5: EVAL_SEALED) its same-object records (aliases, museum twins and hedged joins:
           compositions.same_object), its near-verbatim texts (copygrams.near_verbatim over the pool) and its flagged
           composition relatives (the text-overlap rule of cuneiform.textoverlap), over every distinct reference text
           of each (cuneiform.evalrefs, IDEAS I-639: gold file, frozen set golds, their converter variants and
           corrections, then an eBL fragment's downloaded text) and every distinct text of each id in a pool of what
           training can hold (Variants; each text tested on its own, hits united by id, the rarity counting ids):
           the corpus texts of $CDLI_SNAPSHOT (required) and of the other snapshots, the texts of the LM --texts files
           --lm-texts names (the NB and NA LMs' eBL texts) and the targets of the face sets --face-dirs names (W's,
           jobs/specs/i404_encoder_trunk.py DIRS, and every lineage of a read of record), all recorded. The catalogue's
           say (class Catalogue): two objects by museum number; a hedged join the same object whatever the period; a
           museum twin the same object when the v2 key (sub-collection prefix kept, placeholders none) or a v3 record
           is shared, out of training for review when the period or provenience then differs, and weak (recorded,
           left in training) with neither; --measure-out PKL keeps the measurement for the sensitivity tables
           (87913c091f:scripts/studies/i474_guard_sensitivity.py), --measure-in PKL reuses one of the same pool
  relatives-from-v4  the relatives file of this code from frozen_relatives_v4.json (compositions.from_v4: v4's
           measurement and same-object records, its derived composites back among the flagged, and the near-verbatim
           scan over v4's pool, read as v4 read it: the registry's golds, each id's first text): frozen_relatives_v5.json
A table is frozen: a new source, rule or set is a new version. tests/leakage/test_compositions.py rebuilds each and
compares (in its slow tests), and fails when the evaluation lists change without a rebuild (eval_ids_sha1).
usage: build_guard_tables.py keys|aliases [OUT]
       CDLI_SNAPSHOT=2026 build_guard_tables.py relatives --face-dirs DIR ... [--lm-texts FILE ...]
       [--measure-out PKL] [--measure-in PKL] --version V OUT   (a new table: OUT and V required, never the table
       in force; its pool's ids go to <OUT stem>_pool.txt; neither file may exist)
       CDLI_SNAPSHOT=2026 build_guard_tables.py relatives-from-v4 [OUT]"""
from typing import Any
import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "src")
from cuneiform.paths import repo_files as BF  # noqa: E402
from cuneiform import compositions as K, copygrams as CG, corpus as C, evalrefs as ER, facetarget as FT  # noqa: E402
from cuneiform.paths import data_root as DR  # noqa: E402
from cuneiform.reader import decode as D  # noqa: E402
from cuneiform import evalsets as E, idaliases as I, museumkeys as MK  # noqa: E402
from cuneiform.registry import rows as RROW  # noqa: E402

MK_PNUM = re.compile(r"P\d{6}")
# the gold parse the texts and golds are read under: frozen_relatives_v4's (built 2026-12-05 under the default then,
# v4), so a rebuild reproduces the frozen table; a new version of the table names its own (IDEAS I-524): `relatives`
# requires --gold-parse (the owner's 2026-12-14 call: v6 is read under v7, the parse the next reader trains on)
GOLD_PARSE = "v4"
# the view of the sealed sets a new table's evaluation list takes (evalsets.lm_eval_ids): v5's, their tablets with
# their same-object records and near-verbatim texts. Under v4's (every text a frozen file names) a sealed tablet's
# composition-only relative was keyed as an evaluation tablet and its own records left training (I-541: 218 in the
# first v7 candidate), against the policy that other manuscripts of a composition train. relatives-from-v4 keeps v4's
# lists, so frozen_relatives v5 rebuilds byte-identical.
EVAL_SEALED = "v5"


def text_lines(pid: str, atf: str) -> list[list[str]]:
    """A text's lines as a sign LM reads them (decode.lm_text_lines under GOLD_PARSE: visible signs not "x")."""
    return [s for _p, _sf, s, _c in D.lm_text_lines([pid], texts={pid: atf}, gold_parse=GOLD_PARSE)]


def face_lines(face_dir: str) -> dict[str, list[list[str]]]:
    """{pid: its faces' target lines} of one face set's index ("signs", lines split at <nl>)."""
    f = E.index_file(DR.data_dir(DR.REPO) / face_dir)
    if f is None:
        sys.exit(f"{face_dir}: no face index under the data root")
    out: dict[str, list[list[str]]] = defaultdict(list)
    with (gzip.open(f, "rt", encoding="utf-8") if str(f).endswith(".gz") else open(f, encoding="utf-8")) as fh:
        for ln in fh:
            r = json.loads(ln)
            cur: list[str] = []
            for s in [*FT.signs_only(r.get("signs") or []), "<nl>"]:   # I-537: <x> is no sign
                if s == "<nl>":
                    if cur:
                        out[r["pid"]].append(cur)
                    cur = []
                else:
                    cur.append(s)
    return out


def lm_text_file(f: str) -> dict[str, str]:
    """{pid: ATF} of an LM build's --texts file (jsonl rows "pid", "atf"; a data/... path resolves under the data
    root); a missing file stops."""
    p = E.repo_path(f)
    if not p.is_file():
        sys.exit(f"{f}: the LM texts file is missing")
    with open(p, encoding="utf-8") as fh:
        return {r["pid"]: r["atf"] for r in map(json.loads, fh) if r.get("pid")}


class Variants:
    """The pool's distinct texts per id (IDEAS I-639): a text is yielded under its id the first time, and under
    "<id>~<k>" (evalrefs.keyed's key) when its lines differ from every earlier text of the id (another snapshot's
    edition, an LM --texts file's converter variant, a face set's targets), never joined to another. SOURCES: {key: its
    source} of every text."""

    def __init__(self) -> None:
        self.lines: dict[str, set[str]] = defaultdict(set)    # id -> hashes of its texts' lines
        self.sources: dict[str, str] = {}

    def key(self, q: str, ls: list[list[str]], source: str) -> str | None:
        """The key Q's text LS (from SOURCE) is yielded under, or None: lines an earlier text of Q holds."""
        if "~" in q:
            raise ValueError(f"{q}: a pool id holding '~' cannot be told from a text variant (evalrefs.keyed)")
        h = hashlib.sha1(json.dumps(ls, ensure_ascii=False).encode("utf-8")).hexdigest()
        if h in self.lines[q]:
            return None
        self.lines[q].add(h)
        k = q if len(self.lines[q]) == 1 else f"{q}~{len(self.lines[q])}"
        self.sources[k] = source
        return k


def pool(face_dirs: list[str], info: dict[str, Any], lm_texts: list[str] | None = None,
         variants: Variants | None = None):
    """(text id, lines) of the corpus ($CDLI_SNAPSHOT), then the other snapshots' texts it lacks (an LM built on the
    2022 dump read them), the LM --texts files' (LM_TEXTS: the eBL texts the NB and NA LMs read), then the face sets'
    tablets none of these holds; INFO counts each. With VARIANTS (a new table, I-639) every distinct text of an id in
    those sources, in that order, under its Variants key: the first text of an id is the one the legacy pool reads."""
    if variants is not None:
        yield from _variant_pool(face_dirs, info, lm_texts or [], variants)
        return
    tx = C.texts()
    info["corpus_texts"] = len(tx)
    seen = set(tx)
    for q in sorted(tx):
        yield q, text_lines(q, tx[q])
    for snap in sorted(set(C.SNAPSHOTS) - {C.snapshot_name()}):
        other = C.texts(snap)
        new = sorted(set(other) - seen)
        info[f"snapshot_{snap}_texts_beyond"] = len(new)
        seen |= set(new)
        for q in new:
            yield q, text_lines(q, other[q])
    for f in lm_texts or []:
        lt = lm_text_file(f)
        new = sorted(set(lt) - seen)
        info.setdefault("lm_texts_beyond", {})[f] = len(new)
        seen |= set(new)
        for q in new:
            yield q, text_lines(q, lt[q])
    extra = 0
    for d in face_dirs:
        for q, ls in sorted(face_lines(d).items()):
            if q not in seen:
                extra += 1
                seen.add(q)
                yield q, ls
    info["face_set_texts_beyond_corpus"] = extra


def _variant_pool(face_dirs: list[str], info: dict[str, Any], lm_texts: list[str], variants: Variants):
    """pool()'s sources with every distinct text of an id (Variants), each text's lines read as it is yielded; INFO
    counts per source ("variant_texts") the ids it adds beyond the sources before it and its further distinct texts of
    ids already held."""
    def atf(texts: dict[str, str]):
        return ((q, lambda q=q: text_lines(q, texts[q])) for q in sorted(texts))

    def faces(d: str):
        fl = face_lines(d)
        return ((q, lambda q=q: fl[q]) for q in sorted(fl))
    snaps = [C.snapshot_name(), *sorted(set(C.SNAPSHOTS) - {C.snapshot_name()})]
    srcs: list[tuple[str, Any]] = [(f"cdli {s}", lambda s=s: atf(C.texts(s))) for s in snaps]
    srcs += [(f"lm {f}", lambda f=f: atf(lm_text_file(f))) for f in lm_texts]
    srcs += [(f"faces {d}", lambda d=d: faces(d)) for d in face_dirs]
    info["corpus_texts"] = len(C.texts())
    held: set[str] = set()
    counts = info.setdefault("variant_texts", {})
    for name, items in srcs:
        beyond = more = 0
        for q, lines in items():
            ls = lines()
            k = variants.key(q, ls, name)
            if k is None:
                continue
            more += q in held
            beyond += q not in held
            held.add(q)
            yield k, ls
        counts[name] = {"ids_beyond": beyond, "variant_texts": more}


def golds(ids: set[str], versioned: bool = True, coverage: dict[str, Any] | None = None
          ) -> dict[str, list[list[str]]]:
    """{gold key: its lines} of the evaluation tablets IDS. VERSIONED (a new table, IDEAS I-639): every distinct
    reference text of a tablet (evalrefs.lookup: gold file, frozen set golds, their converter variants and corrections;
    else an eBL fragment's downloaded text, as the registry; never the corpus text, which the relatives never read for
    a tablet without gold: measuring those is a scope question, not a lookup's) under its evalrefs.keyed key, never
    joined; COVERAGE, when given, gets {"references": evalrefs.VERSION, "missing": [...], "short": [...] (every text
    under the near-verbatim test's 3-gram minimum), "variant_keys": {key: sources} of every text beyond a tablet's
    first}. Not VERSIONED (frozen_relatives v5, from v4): the registry's gold texts, one per tablet (data/gold, and the
    eBL downloads' texts for an eBL fragment). The tablets with none are listed by relatives_doc (no_gold)."""
    data = DR.data_dir(DR.REPO)
    out = {}
    if not versioned:
        ebl = sorted((data / "ext").glob("ebl_photos*/texts.jsonl"))
        for t in sorted(ids):
            g = RROW.gold_text(t, data / "gold", ebl)
            if g is not None and g != "":
                out[t] = text_lines(t, g)
        return out
    refs, missing = ER.lookup(ids, gold_dir=data / "gold", frozen=ER.frozen_texts(E.frozen_sets(), E.bench),
                              ebl=lambda: ER.ebl_download_texts(data))    # no corpus proxy: the registry read none
    keys = ER.keyed(refs)
    out = {k: text_lines(p, r.text) for k, (p, r) in keys.items()}
    if coverage is not None:
        cov = ER.coverage(ids, refs, lambda p, t: len(CG.grams(text_lines(p, t))) >= CG.MIN_GRAMS)
        coverage.update({"references": ER.VERSION, "fingerprint": ER.fingerprint(refs), "missing": sorted(missing),
                         "short": sorted(p for p, r in cov.items() if r == ER.SHORT),
                         "variant_keys": {k: list(r.sources) for k, (p, r) in keys.items() if k != p}})
    return out


class Catalogue:
    """What the catalogue says of an object, by any id of it (idaliases.close): its museum numbers' v2 keys (the
    sub-collection prefix kept; a placeholder such as "Anonymous 100895" or "BM —" is no number), the museum twins
    file's v3 records (a number in a free text or an eBL join note), its period and
    provenience (the $CDLI_SNAPSHOT catalogue, then the 2022 dump)."""

    def __init__(self) -> None:
        self.mus = E.catalogue_museum_numbers()
        self.rows = {**C.catalogue("2022"), **C.catalogue(C.snapshot_name())}
        self.table = I.load()
        self.ebl_cdli = E.ebl_cdli_of()
        v3 = json.loads(E.bench(E.MUSEUM_TWINS).read_text(encoding="utf-8")).get("v3") or {}
        self.v3 = {frozenset((t, q)) for t, v in v3.items() for q in v}   # a number read in a free text or an
        #                                                                   eBL join note: "shares K|3013 (+ K.3013)"

    def keys(self, x: str) -> set[str]:
        out: set[str] = set()
        for y in I.close({x}, self.table):
            nums = self.mus.get(y, set()) if MK_PNUM.fullmatch(y) else {y.replace(".", " ")} | self.mus.get(
                self.ebl_cdli.get(y, ""), set())
            for m in nums:
                if not MK.is_placeholder(m):
                    out |= MK.museum_keys_v2(m)
        return out

    def field(self, x: str, k: str) -> str:
        vals = {str((self.rows.get(y) or {}).get(k) or "").strip() for y in I.close({x}, self.table)}
        vals = {v for v in vals if v}
        return next(iter(vals)) if len(vals) == 1 else ""

    def firm(self, t: str, q: str, hedged: bool) -> tuple[str, str]:
        """(verdict, why) of the museum twin or hedged join Q of T (compositions.FIRM_*; the fourth and fifth reviews'
        F6): a hedged join (HEDGED) is the same object whatever the period (the policy names joins); a museum twin with
        a shared v2 key or a v3 record (the twins file's: a number a free text or an eBL join note gives, K.2936's
        "+ K.3013") is the same object when the period, and the provenience where both name one, agree, and goes out
        of training for review when they differ; a twin with neither is weak (no number shared once the sub-collection
        prefix is kept: v1's folding), recorded and left in training."""
        if hedged:
            return K.FIRM_SAME, ""
        if frozenset((t, q)) not in self.v3 and not self.keys(t) & self.keys(q):
            return K.FIRM_WEAK, ("no museum number shared under the v2 key (sub-collection prefix kept, placeholders "
                                 "none) and no v3 record")
        pt, pq = self.field(t, "period"), self.field(q, "period")
        if pt and pq and pt != pq:
            return K.FIRM_REVIEW, f"periods differ ({pt} / {pq})"
        vt, vq = (_place(self.field(x, "provenience")) for x in (t, q))
        if vt and vq and vt != vq:
            return K.FIRM_REVIEW, f"proveniences differ ({vt} / {vq})"
        return K.FIRM_SAME, ""


def _place(p: str) -> str:
    """A provenience as compared: the ancient name before " (mod. ...)", "" when uncertain."""
    s = p.split(" (mod.")[0].strip()
    return "" if not s or "uncertain" in s.lower() or s.endswith("?") else s


def relatives(face_dirs: list[str], measure_out: Path | None = None, measure_in: Path | None = None,
              lm_texts: list[str] | None = None
              ) -> tuple[dict[str, Any], list[str]]:
    """(RELATIVES_FILE's content, the pool's ids). MEASURE_OUT: a pickle of the measurement (compositions.measure)
    for the sensitivity tables (87913c091f:scripts/studies/i474_guard_sensitivity.py). MEASURE_IN: such a pickle
    reused (it must name the same snapshot and face sets). The near-verbatim scan reads the pool again."""
    import pickle
    ev, rel = E.lm_eval_ids(EVAL_SEALED), E.released_pids()
    keep = E.ob_val_pids() | E.ur3_val_pids()
    e = (ev, rel, keep)
    cov: dict[str, Any] = {}
    gs = golds(ev - rel, coverage=cov)
    info: dict[str, Any] = {"cdli_snapshot": C.snapshot_name(), "face_dirs": sorted(face_dirs),
                  "lm_texts": sorted(lm_texts or []), "references": ER.VERSION,
                  "references_sha1": cov["fingerprint"], "pool_texts": POOL_TEXTS}
    if measure_in is not None:
        m = pickle.loads(measure_in.read_bytes())
        got = {k: m["info"].get(k, []) for k in info}
        if got != info:
            sys.exit(f"{measure_in} measured {got}, not {info}: measure again")
        info = m["info"]
    else:
        m = K.measure(e, gs, pool(face_dirs, info, lm_texts, Variants()), decided_only=measure_out is None)
        m["info"] = info
    nv: dict[tuple[str, str], list[list[str]]] = {}
    pv = Variants()
    near = K.near_verbatim_pairs({t: ls for t, ls in gs.items() if t in m["seqs"]},
                                 pool(face_dirs, {}, lm_texts, pv), nv)
    prot = K.protected(ev, rel)
    cat = Catalogue()
    evidence = K.ObjectEvidence(K.keyed(ev, rel, keep), (E.museum_twins(), E.museum_twins_possible()), cat.firm)
    objects = K.same_object(evidence, prot, prot | keep)
    weak = K.weak_twins(evidence, prot, prot | keep)
    if measure_out is not None:
        measure_out.write_bytes(pickle.dumps(m))
    doc = K.relatives_doc(e, info, m, K.Found(objects, weak), near)
    hits = {k: list(v) for k, v in m["variant_hits"].items()}
    for k, v in nv.items():
        hits.setdefault(k, []).extend(v)
    doc["references"] = reference_record(cov, hits, pv.sources)
    return doc, sorted(m["pool_ids"])


# How a new table reads the pool (IDEAS I-639): every distinct text of an id, each tested on its own (Variants)
POOL_TEXTS = "distinct texts per id"


def reference_record(cov: dict[str, Any], hits: dict[tuple[str, str], list[list[str]]], sources: dict[str, str]
                     ) -> dict[str, Any]:
    """What a new table records of its references and text variants (I-639): the lookup's version, the tablets with
    no reference ("missing") and those whose every text is under the near-verbatim minimum ("short"), the reference
    keys beyond a tablet's first with their sources, and every relative found through a variant key (a reference
    beyond the first, or a pool text beyond its id's first) with the keys and the pool text's source."""
    return {"version": cov["references"], "missing": cov["missing"], "short": cov["short"],
            "variant_keys": cov["variant_keys"],
            "variant_hits": {f"{t} {q}": [[g, x, sources.get(x, "")] for g, x in v]
                             for (t, q), v in sorted(hits.items())}}


def new_table_paths(out: Path, version: str | None) -> tuple[Path, Path]:
    """(OUT, its pool file "<OUT stem>_pool.txt" beside it) of a new relatives table of VERSION. Before I-541 the pool
    file was compositions.POOL_FILE beside OUT, so a table written into benchmark/guards overwrote the pool v4 and v5
    measured, and the table said "version": "v5". Stops (rule 4) on no VERSION, the version in force, or an OUT or
    pool file that exists (a table is frozen: a new one is a new file)."""
    if version is None or version == "":
        sys.exit("relatives: name the new table's version (--version); it is stamped in the table")
    if version == K.RELATIVES_VERSION:
        sys.exit(f"relatives: {version} is the version in force ({K.RELATIVES_FILE}); a new table is a new version")
    pool_out = out.with_name(out.name.removesuffix(".json") + "_pool.txt")
    for p in (out, pool_out):
        if p.exists():
            sys.exit(f"relatives: {p} exists; a frozen table is never overwritten")
    return out, pool_out


def stamp_new_table(rec: dict[str, Any], version: str, pool_out: Path) -> dict[str, Any]:
    """REC (relatives_doc's, which stamps the version in force) stamped as VERSION, its pool's ids file POOL_OUT, and
    the gold parse its texts and golds were read under (GOLD_PARSE) and the sealed view of its evaluation list
    (EVAL_SEALED)."""
    return {**rec, "version": version, "gold_parse": GOLD_PARSE, "eval_sealed": EVAL_SEALED,
            "pool": {**rec["pool"], "ids_file": pool_out.name}}


V4_DAY = "2026-12-05"       # frozen_relatives_v4.json was built on this day (before held-out v1 was frozen)


def from_v4() -> dict[str, Any]:
    """This code's relatives file from frozen_relatives_v4.json (compositions.from_v4): its measurement, pool and
    same-object records, and the near-verbatim scan over its pool (the face sets and LM texts it names; $CDLI_SNAPSHOT
    must be its snapshot). The evaluation lists must be v4's (eval_ids_sha1), read as on V4_DAY, the day v4 was built
    (the forward-only rule, sealedsets.built_before: the held-out sets frozen later carry their relatives in their own
    frozen files, as for v4): a changed list is a full rebuild."""
    from cuneiform import sealedsets as SS
    v4 = json.loads(BF.benchmark_path("frozen_relatives_v4.json", DR.REPO).read_text(encoding="utf-8"))
    later = set(E.CATALOGUE.sealed()) - set(SS.built_before(E.CATALOGUE, E.bench, V4_DAY))
    later |= {c for c, parent in E.SUBSET_OF.items() if parent in later}
    # the frozen sets of the periods with no reader yet (I-541 D6, latesets.PERIOD_SETS), drawn after V4_DAY: like
    # the held-out sets they carry their relatives in their own frozen files (test_compositions'
    # _without_declared_period_sets reads the lists the same way); without this the command stopped since D6
    from cuneiform import latesets as LS, recipefile as RF
    later |= {c for c in E.CATALOGUE.codes() if RF.declared_period_of_set(c) is not None}
    period_files = set(LS.PERIOD_SETS.values())
    docs, frozen = SS.docs, E.frozen_sets
    # the lists as on V4_DAY, for this one-shot command's process only
    SS.docs = lambda cat, bench: {c: d for c, d in docs(cat, bench).items() if c not in later}  # ty: ignore[invalid-assignment]
    E.frozen_sets = lambda: [s for s in frozen() if s[0] not in later]  # ty: ignore[invalid-assignment]
    E.SPLITS = tuple(f for f in E.SPLITS if f not in period_files)  # ty: ignore[invalid-assignment]
    ev, rel = E.lm_eval_ids(), E.released_pids()
    if K.ids_sha1(ev) != v4["eval_ids_sha1"] or K.ids_sha1(rel) != v4["released_sha1"]:
        sys.exit("the evaluation lists are not frozen_relatives v4's: rebuild the relatives in full (relatives)")
    pinfo = v4["pool"]
    if C.snapshot_name() != pinfo["cdli_snapshot"]:
        sys.exit(f"CDLI_SNAPSHOT is {C.snapshot_name()}; v4 measured {pinfo['cdli_snapshot']}: set it to that")
    seen: list[str] = []

    def measured() -> Any:
        for q, ls in pool(pinfo["face_dirs"], {}, pinfo["lm_texts"]):
            seen.append(q)
            yield q, ls
    gs = {t: ls for t, ls in golds(ev - rel, versioned=False).items() if t not in set(v4["no_gold"])}
    near = K.near_verbatim_pairs(gs, measured())
    if K.ids_sha1(seen) != pinfo["ids_sha1"]:
        sys.exit("the pool read today is not the one v4 measured (ids_sha1): rebuild the relatives in full")
    return K.from_v4(v4, near, K.protected(ev, rel))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("table", choices=("keys", "aliases", "relatives", "relatives-from-v4"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--face-dirs", nargs="*", default=None, help="relatives: the face sets of the pool (required)")
    ap.add_argument("--measure-out", type=Path, help="relatives: also pickle the measurement (sensitivity tables)")
    ap.add_argument("--measure-in", type=Path, help="relatives: reuse a pickled measurement of the same pool")
    ap.add_argument("--lm-texts", nargs="*", default=[], help="relatives: LM --texts files the pool also holds")
    ap.add_argument("--version", help="relatives: the new table's version, stamped in it (required; never the one "
                    "in force)")
    ap.add_argument("--gold-parse", help="relatives: the gold parse its texts and golds are read under, stamped in "
                    "it (required; relatives-from-v4 reads v4)")
    a = ap.parse_args()
    if a.table == "relatives-from-v4":
        rec = from_v4()
        out = a.out or BF.benchmark_path(K.RELATIVES_FILE, DR.REPO, must_exist=False)
        out.write_bytes((json.dumps(rec, ensure_ascii=False, indent=0, sort_keys=True) + "\n").encode("utf-8"))
        print(f"wrote {out}: {len(rec['near_verbatim'])} evaluation tablets with near-verbatim texts "
              f"({sum(map(len, rec['near_verbatim'].values()))} records)")
        return
    if a.table == "relatives":
        if not a.face_dirs:
            sys.exit("relatives: name the pool's face sets with --face-dirs (there is no default)")
        if not a.gold_parse:
            sys.exit("relatives: name the gold parse with --gold-parse (there is no default)")
        global GOLD_PARSE  # noqa: PLW0603  (one parse per process, set before any text is read)
        GOLD_PARSE = a.gold_parse
        if a.out is None:       # I-639: a full build is a new table (versioned references, distinct texts), never v5's
            sys.exit(f"relatives: name the output file; {K.RELATIVES_FILE} is the table in force (relatives-from-v4 "
                     "rebuilds it), and a new version is the owner's to adopt")
        out, pool_out = new_table_paths(a.out, a.version)
        rec, ids = relatives(a.face_dirs, a.measure_out, a.measure_in, a.lm_texts)
        rec = stamp_new_table(rec, a.version, pool_out)
        out.write_bytes((json.dumps(rec, ensure_ascii=False, indent=0, sort_keys=True) + "\n").encode("utf-8"))
        pool_out.write_bytes(("\n".join(ids) + "\n").encode("utf-8"))
        print(f"wrote {out}, {pool_out}: {len(rec['same_object'])} evaluation tablets with same-object records, "
              f"{len(rec['flagged'])} with flagged composition relatives, pool {rec['pool']}")
        return
    links = K.ebl_links_from_export(DR.data_dir(DR.REPO) / "ext" / "ebl_api")
    if a.table == "keys":
        extract = json.loads(BF.benchmark_path(K.EBL_CHAPTERS_FILE, DR.REPO).read_text(encoding="utf-8"))
        rec = {**K.build(dict(C.SNAPSHOTS), extract, links), "ebl_chapters_fetched": extract["fetched"]}
        out = a.out or BF.benchmark_path(K.KEYS_FILE, DR.REPO, must_exist=False)
    else:
        rec = I.build(links, E.ebl_cdli_of())
        out = a.out or BF.benchmark_path(I.ALIASES_FILE, DR.REPO, must_exist=False)
    out.write_bytes((json.dumps(rec, ensure_ascii=False, indent=0) + "\n").encode("utf-8"))
    print(f"wrote {out}: sources {rec['sources']}")


if __name__ == "__main__":
    main()
