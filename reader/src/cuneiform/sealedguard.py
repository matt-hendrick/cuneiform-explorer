"""The held-out benchmark's guards as the builders call them (IDEAS I-460; owner 2026-12-05: a public, versioned
held-out benchmark, no read limit): cuneiform.sealedsets holds the rules and is imported by evalsets, so the parts that
need evalsets' catalogue or the ATF parser live here (no import cycle). The benchmark tablets and every relative stay
out of every training build and LM (exclusions, check, text_problem); a model records the sets it kept out
(meta_fields)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import atf as A
from . import evalsets as E  # strict-ok: import-cycle the catalogue's sets and names
from . import museumkeys as MK
from . import ondisk_files as ODF, sealedsets as SS, sealedview as SV
from cuneiform.errors import ConfigError, GuardError
from cuneiform.paths.data_root import data_dir

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


def keys_of(i: str) -> set[str]:
    """The museum keys the held-out benchmark's guards match an id by (sealedsets.table_keys: the museum table)."""
    return SS.table_keys(E.CATALOGUE, E.bench, i, MK.museum_keys_union)


def museum_key_matches(ids: Iterable[str]) -> dict[str, list[str]]:
    """{id: the museum keys it shares with a held-out benchmark tablet} of IDS (sealedsets.key_hits through keys_of):
    the build-time guard's museum-key rule, for a builder to apply to its pool before fitting (I-638); {} when no set
    is sealed. A match under the rule, not a confirmed same object (key_hits)."""
    if not E.CATALOGUE.sealed():
        return {}
    return SS.key_hits(E.CATALOGUE, E.bench, ids, keys_of)


def exclusions() -> set[str]:
    """Every held-out benchmark tablet and relative (sealedsets.exclusions): out of every build, whatever it recorded
    before; the relatives under the sealed view of the relatives file in force (sealedview.eval_sealed: v4, every text
    a frozen file names, for frozen_relatives v5; v5, the near-verbatim texts, for a table that records it, so a
    lmbuild.base_inputs rebuild keeps the composition relatives such a table lets train)."""
    return SS.exclusions(E.CATALOGUE, E.bench, SV.eval_sealed(E.bench))


def sign_list_sha1() -> str:
    """The SHA-1 of the OGSL sign list the gold parse reads (atf.REF): frozen with a benchmark set's gold: a scorer of
    the set can tell whether the gold still parses to the signs it was frozen with."""
    import hashlib
    p = Path(A.REF) / "ogsl" / "ogsl" / "ogsl-sl.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the OGSL sign list the gold parse reads is missing")
    return hashlib.sha1(p.read_bytes()).hexdigest()


def merged_excluded(metas: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """meta.json EXCLUDED_KEY of a model built from others (merge_models: its sources' metas): {code: SHA-1} of the
    sealed sets every source excluded under the same frozen file (a source that did not leaves the set out, so the
    merge reads it only if all did: fails closed)."""
    got: list[dict[str, str]] = []
    for m in metas:
        g = m.get(SS.EXCLUDED_KEY)
        got.append(g if isinstance(g, dict) else {})
    common = set.intersection(*(set(g.items()) for g in got)) if got else set()
    return {SS.EXCLUDED_KEY: dict(sorted(common))}


def gold_signs(atf: str) -> list[str]:
    """A gold's visible signs, an unread "x" left out (the reading's sign names, as build_face_dataset.target writes a
    face's): the frozen file's "gold_signs"."""
    return [x.sign for x in A.parse(atf).signs() if x.visible and x.reading != "x"]


def text_problem(texts: dict[str, str]) -> str | None:
    """sealedsets.text_problem on TEXTS {id: ATF} (an LM's fit texts). Nothing when no set is sealed."""
    if not SS.docs(E.CATALOGUE, E.bench):
        return None
    from . import copygrams as CG
    return SS.text_problem(E.CATALOGUE, E.bench, {q: CG.text_grams(t, q) for q, t in texts.items()}, keys_of)


def guard_version(d: Path) -> str | None:
    """The frozen_relatives version face set D was built under (its drops.json "pipeline" stamp), None for a set built
    before the stamp or with it "off"."""
    f = Path(d) / "drops.json"
    pipe = (ODF.FaceSetDrops.read(f).as_dict() if f.is_file() else {}).get("pipeline")
    v = ((pipe.get("behaviour") or {}).get(SS.RELATIVES_BEHAVIOUR)) if isinstance(pipe, dict) else None
    return None if v in (None, "off") else str(v)


KNOWN_LINEAGE = "# lineage: "      # the line of a known-rows file (SAME_OBJECT_KNOWN) naming the lineage's root model


def known_same_object(name: str | None, out: Path, inits: list[Path | None]) -> frozenset[str]:
    """The same-object records a lineage trained on before the guard (IDEAS I-474, the lead's call of 2026-12-05):
    SAME_OBJECT_KNOWN names a benchmark file ("pid face why" lines, a "# lineage: <root model>" line). Its records may
    train again only in that lineage: OUT is the root model itself (a later stage of it) or one of INITS descends from
    it (evalsets.model_lineage). Any other model naming the file stops: a new lineage drops them (rule 4). Nothing
    named: no record is known."""
    if name is None or name == "":
        return frozenset()
    from .paths import repo_files as BF
    lines = BF.resolve_argument(name).read_text(encoding="utf-8").splitlines()
    roots = [x[len(KNOWN_LINEAGE):].strip() for x in lines if x.startswith(KNOWN_LINEAGE)]
    if len(roots) != 1:
        raise ConfigError(subject=name, reason=f"needs exactly one '{KNOWN_LINEAGE}<model>' line, has {len(roots)}",
                          setting="SAME_OBJECT_KNOWN")
    models = {out.name}
    for d in [i for i in inits if i is not None]:
        stack = [E.model_lineage(d)]
        while stack:
            lin = stack.pop()
            models.add(lin["model"])
            stack += lin.get("ancestors") or []
    if roots[0] not in models:
        raise GuardError(subject=f"SAME_OBJECT_KNOWN={name}", guard="lineage",
                         reason=f"its records are known only in {roots[0]}'s lineage, and {out.name} (inits "
                                f"{sorted(models - {out.name})}) does not descend from it: a new lineage leaves them out "
                                "(EXCLUDE_PIDS or EXCLUDE_FACES)")
    return frozenset(x.split()[0] for x in lines if x.strip() and not x.startswith("#"))


def relatives_hits(rows: list[dict[str, Any]], dirs: list[Path] | None = None,
                   known: frozenset[str] = frozenset()) -> dict[str, Any]:
    """train_face's check of the frozen sets' relatives (IDEAS I-474; sealedsets.relatives_problem): a data row (any of
    its ids: the file is closed over them) that is the same object as an evaluation tablet stops the run (GuardError),
    whatever set holds it, but for KNOWN (known_same_object: the records a lineage trained on before the guard, in that
    lineage only, its evaluation tablets set apart; {"same_object_known": [...]} is then recorded). Then the pool check
    (sealedsets.unmeasured_problem): a row of a set built under the guard that the file never measured stops, but for a
    pseudo-labelled set (teachers.json: its texts are a model's reads of untransliterated tablets, which no pool holds;
    its tablets are left out by id at selection, select_pseudo). DIRS: the rows' "dir" index into it. With KNOWN
    named, {"same_object_known": [...]} is recorded even when empty (the job checks the guard ran); else {} (nothing to
    record: meta_fields writes the file's SHA-1 into meta.json's EXCLUDED_KEY). A row is judged by the guard version
    its set was built under (guard_version: v5 from I-472 on; v4 for a set built before, or without the guard), so
    the sets built before v5 train as they did."""
    from . import idaliases as I
    dirs = dirs or []
    versions = {i: guard_version(d) for i, d in enumerate(dirs)}
    under = {i for i, v in versions.items() if v is not None}
    pids = {r["pid"] for r in rows}
    by_version: dict[str, set[str]] = {}
    for r in rows:
        v = versions.get(r.get("dir"))
        # v5 rows by v5; every other row by v4, as main judged them all: a set built before the stamp (None), under
        # an earlier stamp, or a row with no "dir" (an EXCLUDE list's or a test's)
        by_version.setdefault("v5" if v == "v5" else "v4", set()).add(r["pid"])
    for v, ps in sorted(by_version.items()):
        why, _n = SS.relatives_problem(E.bench, ps - known, v)
        if why is not None:
            raise GuardError(reason=why, guard="relatives")
    kept = sorted(pids & known)
    if kept:
        print(f"SAME_OBJECT_KNOWN: {len(kept)} same-object records of this lineage train again ({kept}); their "
              "evaluation tablets are set apart for it (I-474)", flush=True)
    new = {r["pid"] for r in rows if r.get("dir") in under and not (dirs[r["dir"]] / "teachers.json").is_file()}
    why, _out = SS.unmeasured_problem(E.bench, new, SS.relatives_version(), I.close)
    if why is not None:
        raise GuardError(reason=why, guard="unmeasured")
    return {"same_object_known": kept} if known else {}   # named: recorded even when none trains (I-421 S, 2026-12-11)


def lm_unmeasured(pids: Iterable[str], version: str | None = None) -> None:
    """An LM build's pool check (IDEAS I-474, the review's F2; train_face's in relatives_hits): a text it is fitted on
    that the relatives file never measured (sealedsets.unmeasured_problem, by any id of it) stops the build
    (ValueError): it may be a record of an evaluation tablet that no one compared. The fix is a rebuild of the file
    over a pool that holds it (scripts/data/build_guard_tables.py relatives --lm-texts FILE). VERSION: the relatives
    version the build reads (None: the one in force; a registered candidate's pool for a candidate build)."""
    from . import idaliases as I
    why, _out = SS.unmeasured_problem(E.bench, set(pids), version or SS.relatives_version(), I.close)
    if why is not None:
        raise ValueError(f"the LM's texts: {why}")


def measured_lm(recipe: Mapping[str, Any], ids: list[str], texts: dict[str, str] | None) -> None:
    from . import idaliases, leakguard, relativescandidate, lmcoverage as LC

    record = LC.stamp(recipe["period"])
    if (recipe["gold_parse"] != "v7" or recipe["lm_coverage"] != record or SS.relatives_version() != "v5"
            or texts is None or len(ids) != len(set(ids))):
        raise ValueError("Supplemental LM measurement requires the recorded v7 inputs under v5")
    pairs = sorted((pid, texts[pid]) for pid in ids)
    if hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest() != record["fit_sha256"]:
        raise ValueError("Sign LM training texts differ from the measured variants")
    table = data_dir() / LC.TABLE
    pool = table.with_name(table.stem + "_pool.txt")
    if (hashlib.sha1(table.read_bytes()).hexdigest() != LC.TABLE_SHA1
            or hashlib.sha256(pool.read_bytes()).hexdigest() != LC.POOL_SHA256):
        raise ValueError("Supplemental LM measurement files changed")
    version = record["version"]
    registered = version in SS.CANDIDATES
    try:
        if relativescandidate.register(table) != version:
            raise ValueError("Wrong supplemental LM measurement version")
        lm_unmeasured(ids, version)
        blocked = leakguard.exclusions(True) | leakguard.exclusions(True, version)
        if idaliases.close(set(ids)) & idaliases.close(blocked):
            raise ValueError("Supplemental measurement excludes a training object")
    finally:
        if not registered:
            SS.CANDIDATES.pop(version, None)

def check(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Every trainer's sealed check (train_face, train_recog, train_coldet, average_checkpoints / merge_models' BN_DATA:
    sealedsets.train_problem on its rows, {"pid", "signs" (none for a detector's)}): {} when the data is clean;
    {"sealed": counts} when it is not and PRE_SEAL=1 reproduces a model built before the carve (recorded; such a model
    never reads a sealed set); otherwise the run stops (GuardError)."""
    from cuneiform.settings import feature_flags as FF
    rows = list(rows)
    why, found = SS.train_problem(E.CATALOGUE, E.bench, [{"pid": r["pid"], "signs": r.get("signs") or []}
                                                         for r in rows], keys_of)
    photo = photo_problem(rows)
    if photo:
        why, found = (why or "") + photo, {**found, "photo": photo}
    if why is not None and not FF.get("PRE_SEAL"):
        raise GuardError(reason=why, guard="sealed")
    if int(found.get("no_museum_key") or 0) > 0:
        print(f"held-out benchmark guard: {found['no_museum_key']} training ids without a museum key (a placeholder number): held "
              "by id, text and photo, not by museum key", flush=True)
    return {"sealed": found} if why is not None else {}


def dhash_cache(d: Path) -> Path:
    """Where D's crop hashes are cached: the data root's derived/dhash_cache for a dir in the data root, else beside
    D (a test's tmp dir, so its hashes never land in the real data root, keyed by a dir name a real dir may share)."""
    root, d = data_dir(E.ROOT), Path(d)
    inside = d.absolute().is_relative_to(root.absolute())
    return root / "derived" / "dhash_cache" if inside else d.parent / "dhash_cache"


def photo_problem(rows: list[dict[str, Any]]) -> str:
    """The photo half of the build-time guard: a crop of the face dirs of ROWS ({"path": dir/crops/<file>}) within
    photohash.DHASH_MAX bits of a sealed tablet's crop or source photo (the frozen file's "photo_hashes"), less the
    reviewed allowlist; "" when none. Rows without a crop path (a detector's page rows) and dirs without an index are
    not hashed, and how many is printed (rule 4: never a silent pass)."""
    from . import photohash as PH
    docs = SS.docs(E.CATALOGUE, E.bench)
    test = {k: v for d in docs.values() for k, v in (d.get("photo_hashes") or {}).items()}
    if not test:
        return ""
    dirs = {Path(r["path"]).parent.parent for r in rows if r.get("path")}
    unindexed = sorted(str(d) for d in dirs if not (d / "index.jsonl").is_file())
    nopath = sum(1 for r in rows if not r.get("path"))
    if nopath or unindexed:
        print(f"held-out benchmark photo guard: {nopath} rows without a crop path and the dirs "
              f"{unindexed[:3]} without an index are not photo-checked (their ids, museum keys and text are)",
              flush=True)
    allow = json.loads(E.bench(PH.ALLOW).read_text(encoding="utf-8"))["allow"]
    hits = [h for d in sorted(dirs) if (d / "index.jsonl").is_file()
            for h in PH.allowed(PH.duplicates(test, PH.dir_hashes(d, dhash_cache(d))), allow)]
    return (f" {len(hits)} training crops near-duplicate a held-out benchmark tablet's photo (e.g. {hits[:2]}; review them into "
            f"benchmark/records/{PH.ALLOW} only if they are different objects)") if hits else ""


def meta_fields(carved: dict[str, Any], prod: dict[str, Any] | None) -> dict[str, Any]:
    """What a training run writes to meta.json for the sealed sets: sealedsets.EXCLUDED_KEY, {code: SHA-1 of the frozen
    file} of the sets whose exclusion it kept (none for a PRE_SEAL run that trained on them, CARVED's "sealed", or a
    production model, which trains on every set); the read guard compares it with the files in force. Beside them the
    frozen sets' relatives file it trained under (IDEAS I-474: {sealedsets.relatives_stamp_key(): its SHA-1}), which
    relatives_read_problem reads."""
    if bool(prod) or carved.get("sealed"):
        return {SS.EXCLUDED_KEY: {}}
    return {SS.EXCLUDED_KEY: {**SS.excluded_files(E.CATALOGUE, E.bench),
                              SS.relatives_stamp_key(): SS.stamp(E.bench)["sha1"]}}
