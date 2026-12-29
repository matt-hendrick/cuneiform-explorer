"""Each scored set on all its tablets and on its clean subset (IDEAS I-474; the owner's policy of 2026-12-05).

The same-object records of an evaluation tablet and the composites derived from it never train
(cuneiform.sealedsets.frozen_exclusions); its other manuscripts of the same composition do, flagged in the relatives
file (sealedsets.flagged). A read's CLEAN subset is its tablets none of whose records (sealedsets.unclean_records: a
flagged relative, and a same-object record or composite a lineage kept, such as W's K.3013) is in a training input of
the model that read it, nor the tablet itself under any id: the face data of
its whole lineage (evalsets.lineage_exposure: every model and data dir it trained on, less held-out splits) and the
sign LM it decoded with (its source pool, the sidecar, less lm.excluded). Out of scope: the detectors' training data
(the eBL DETR's inputs, detr_inputs; the column detector's): they learn boxes and sign classes, not transliteration,
so a detector that saw a relative does not count against the clean subset (said in benchmark/README.md's note). A comparison's clean subset is the tablets clean
for every run compared. The headline is the all-tablet number with the clean one beside it; decisions on val use all
tablets and say so when the clean subset disagrees.

Nothing is assumed: a lineage part whose data cannot be told (a deleted dir with no bound, an unknown model or data), an
LM with no source pool, an input the relatives file never measured (unmeasured), or a tablet the file does not cover
(not a protected evaluation tablet) makes the clean subset unknown or leaves that tablet out of it, said in words
(UNKNOWN). relatives_apart / read_apart: the tablets a read reports apart because its lineage or LM trained on their
same object (the trunk's ctl_trained, the catch-up's report-apart lists). One source for every scorer: paired_ci,
seed_gate, the registry's headline rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

UNKNOWN = "clean subset unknown"


@dataclass(frozen=True)
class Inputs:
    """The ids a read's model and LM trained on (None: unknown) and how they were told, or why not. BOUNDED: those of
    IDS not known trained on, only within the bound of a deleted data part (counted as trained on; said apart)."""
    ids: frozenset[str] | None
    how: str
    bounded: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Clean:
    """A clean subset: TABLETS (None: unknown), the tablets asked about, and the words that say how (or why unknown)."""
    tablets: frozenset[str] | None
    asked: int
    how: str

    def line(self) -> str:
        """One line for a report: "CLEAN n of N tablets (how)", or the unknown with its reason."""
        if self.tablets is None:
            return f"CLEAN: {UNKNOWN}: {self.how}"
        return f"CLEAN {len(self.tablets)} of {self.asked} tablets ({self.how})"


def lineage_inputs(model_dir: str | Path) -> Inputs:
    """What MODEL_DIR's whole lineage trained on (evalsets.lineage_exposure): the known ids, and each bounded unknown
    part's bound; an unbounded unknown part (no data recorded, a deleted dir with no bound) makes it unknown."""
    from . import evalsets as E
    ex = E.lineage_exposure(model_dir)
    ids: set[str] = set()
    for v in ex["trained"].values():
        ids |= set(v)
    open_parts, bound = [], set()
    for key, (ub, why) in ex["possible"].items():
        if ub is None:
            open_parts.append(f"{key}: {why}")
        else:
            bound |= set(ub)
    if open_parts:
        return Inputs(None, f"the lineage of {Path(model_dir).name} has parts whose data cannot be told "
                            f"({'; '.join(open_parts[:2])}{' ...' if len(open_parts) > 2 else ''})")
    return Inputs(frozenset(ids | bound), f"{Path(model_dir).name}'s lineage ({len(ex['chain'])} models)",
                  frozenset(bound - ids))


@lru_cache(maxsize=8)
def _lm_inputs(path: str, mtime: float) -> Inputs:
    del mtime
    from . import evalsets as E
    from .reader import decode as D
    lm = D.load_lm(path)
    build = getattr(lm, "build", None) or {}
    if not E.lm_sources_path(path).is_file():
        return Inputs(None, f"its LM {Path(path).name} has no source pool ({E.lm_sources_path(path).name})")
    try:
        src = E.read_lm_sources(path, build)
    except (ValueError, KeyError) as e:
        return Inputs(None, f"its LM {Path(path).name}'s source pool does not check: {e}")
    return Inputs(frozenset(src - set(getattr(lm, "excluded", None) or ())), f"LM {Path(path).name}")


def lm_inputs(lm_path: str | Path) -> Inputs:
    """The texts the sign LM at LM_PATH was fitted on: its checked source pool less its exclusions."""
    from . import evalsets as E
    p = E.repo_path(str(lm_path))
    if not p.is_file():
        return Inputs(None, f"its LM {lm_path} is not on disk")
    return _lm_inputs(str(p), p.stat().st_mtime)


def run_inputs(run: str, runs_dir: str | Path = "runs") -> Inputs:
    """What the model and LM of RUN's read trained on (its config.json "model" and "lm"); a read with no LM has the
    model's alone. A run with no recorded model is unknown."""
    from . import evalsets as E, ondisk as OD, runs as RU
    rc = OD.RunConfig.read_if(RU.run_dir(run, runs_dir) / "config.json")
    cfg = rc.as_dict() if rc is not None else {}
    if not cfg.get("model"):
        return Inputs(None, f"{run} records no model (config.json)")
    m = lineage_inputs(E.repo_path(cfg["model"]))
    lm = (cfg.get("lm") or {}).get("path") if isinstance(cfg.get("lm"), dict) else None
    if m.ids is None or lm is None:
        return m
    li = lm_inputs(lm)
    if li.ids is None:
        return li
    return Inputs(m.ids | li.ids, f"{m.how} and {li.how}", m.bounded - li.ids)


def words_inputs(model_path: str | Path) -> Inputs:
    """The texts the word model at MODEL_PATH trained on (IDEAS I-597): every text of the pair file its meta.json names
    ("pairs", checked against "pairs_sha1"). A trainer that left the re-screen's hits out trained on fewer, so this
    is a bound (counted as trained on, as a deleted data part's). A word score's clean subset is clean() over the
    read's run_inputs and this: the pairs teach the words, not the signs, so run_inputs never holds them."""
    from . import wordpairs as W
    from .paths.data_root import data_dir
    from . import evalsets as E
    mp = Path(str(model_path))
    meta = mp.with_suffix(".meta.json")
    if not meta.is_file():
        return Inputs(None, f"its word model {mp.name} has no {meta.name}")
    m = json.loads(meta.read_text(encoding="utf-8"))
    if not m.get("pairs"):
        return Inputs(None, f"its word model {mp.name} names no pair file (meta.json \"pairs\")")
    pairs = data_dir(E.ROOT) / "derived" / "reading_pairs" / Path(m["pairs"]).name
    if not pairs.is_file():
        return Inputs(None, f"its word model {mp.name}'s pairs {pairs.name} are not on disk")
    if not m.get("pairs_sha1"):
        return Inputs(None, f"its word model {mp.name} records no pairs_sha1: the pairs it trained on cannot be told")
    if W.sha1_file(pairs) != m["pairs_sha1"]:
        return Inputs(None, f"its word model {mp.name}'s pairs {pairs.name} differ from the file it trained on")
    return Inputs(frozenset(str(r["pid"]) for r in W.read_pairs(pairs)), f"word pairs {pairs.name}")


def unmeasured(ids: Iterable[str]) -> list[str]:
    """The training inputs IDS the relatives file never measured (its pool, by any id of them: idaliases.close): their
    texts may be a relative the file does not name."""
    from . import evalsets as E, idaliases as I, sealedsets as SS
    pool = SS.pool_ids(E.bench, SS.relatives_version())
    table = I.load()
    return sorted(p for p in set(ids) if p not in pool and not I.close({p}, table) & pool)


def clean(tablets: Iterable[str], inputs: list[Inputs]) -> Clean:
    """The clean subset of TABLETS (read ids: a view pseudo-tablet counts as its tablet) under every one of INPUTS (one
    per run compared): a tablet the relatives file covers none of whose records (sealedsets.unclean_records: the same
    object, a derived composite, a flagged relative) any of them trained on. An input the file never measured
    (unmeasured) makes the subset unknown: never clean on a text no one compared."""
    from . import compositions as K, evalsets as E, idaliases as I, sealedsets as SS
    asked = sorted(set(tablets))
    unknown = [i.how for i in inputs if i.ids is None]
    if unknown:
        return Clean(None, len(asked), "; ".join(unknown))
    ids = frozenset().union(*(i.ids or frozenset() for i in inputs))
    never = unmeasured(ids)
    if never:
        return Clean(None, len(asked), f"unknown: {len(never)} inputs never measured by the relatives file (e.g. "
                                       f"{never[:3]}; {'; '.join(dict.fromkeys(i.how for i in inputs))})")
    records = SS.unclean_records(E.bench)
    covered = K.protected(E.lm_eval_ids(), E.released_pids())
    read = {t: next(iter(E.read_ids([t]))) for t in asked}
    table = I.load()

    def keep(t: str, ids: frozenset[str]) -> bool:       # nor the tablet itself, by any id
        return read[t] in covered and not records.get(read[t], set()) & ids and not I.close({read[t]}, table) & ids
    out = frozenset(t for t in asked if keep(t, ids))
    n_out = sum(1 for t in asked if read[t] not in covered)
    how = "; ".join(dict.fromkeys(i.how for i in inputs))
    bounded = frozenset().union(*(i.bounded for i in inputs)) - frozenset().union(
        *((i.ids or frozenset()) - i.bounded for i in inputs))
    known = sum(1 for t in asked if read[t] in covered and not keep(t, ids - bounded))
    more = sum(1 for t in asked if read[t] in covered) - len(out) - known
    if more:                     # the inputs known trained on apart from a deleted part's bound (the sixth check)
        how += (f"; {known} tablets out by inputs known trained on, {more} more only because the bound of a deleted "
                "data part holds them (counted as trained on)")
    if n_out:
        how += f"; {n_out} tablets the relatives file does not cover left out of it"
    return Clean(out, len(asked), f"neither the tablet nor a record of it (same object, derived composite, "
                                  f"composition relative) in {how}")


def relatives_apart(tablets: Iterable[str], inputs: list[Inputs]) -> tuple[dict[str, list[str]], list[str]]:
    """({tablet of TABLETS: [why]}, [why unknown]): the tablets to report apart from a read whose model lineage and LM
    trained on INPUTS (lineage_inputs, lm_inputs): those one of which trained on a record of the tablet that never
    trains (sealedsets.out_of_training: the same object, a derived composite), e.g. K.2936 for every model descending
    from mp-face-30 (its data held K.3013) and every tablet whose record an LM built before the guard holds (the
    review's F3, F4). A view pseudo-tablet counts as its tablet. An input that cannot be told is listed as unknown."""
    from . import evalsets as E, sealedsets as SS
    rec = SS.out_of_training(E.bench)
    out: dict[str, list[str]] = {}
    unknown = [i.how for i in inputs if i.ids is None]
    for t in sorted(set(tablets)):
        r = next(iter(E.read_ids([t])))
        for i in inputs:
            hit = rec.get(r, set()) & (i.ids or frozenset())
            if hit:
                out.setdefault(t, []).append(f"{' '.join(sorted(hit)[:3])} (the same object or a composite derived "
                                             f"from it) in {i.how}")
    return out, unknown


LISTED_APART = "report_apart_i474"      # I-474's set-apart list: its README.json (the lead's calls, by lineage)


def listed_apart(tablets: Iterable[str], model_dir: str | Path) -> dict[str, list[str]]:
    """{tablet of TABLETS: [why]} that I-474's set-apart list names for a read by a model of its lineage
    (benchmark/reports/report_apart_i474/README.json: "lineage", the root model; "set_apart": {set: {tablet: [{"kind",
    "other", ...}]}}): what the lead set apart for that lineage beyond the rule (relatives_apart), e.g. a near-copy
    the guard's lists do not hold yet (I-510). A tablet is matched by its read id, in any set; a model is of the
    lineage when the root is in its chain (evalsets.lineage_exposure). The file missing stops (ValueError)."""
    from cuneiform.paths import repo_files as BF
    from . import evalsets as E
    f = BF.benchmark_path(LISTED_APART, must_exist=False) / "README.json"
    if not f.is_file():
        raise ValueError(f"{f} missing: I-474's set-apart list (the report-apart lists read it)")
    d = json.loads(f.read_text(encoding="utf-8"))
    listed: dict[str, list[dict[str, str]]] = {}
    for ents in (d.get("set_apart") or {}).values():
        for t, why in ents.items():
            listed.setdefault(t, []).extend(why)
    hit = {t: listed[r] for t in sorted(set(tablets)) if (r := next(iter(E.read_ids([t])))) in listed}
    if not hit or d["lineage"] not in E.lineage_exposure(model_dir)["chain"]:
        return {}
    return {t: [f"{w.get('kind', 'set apart')} {w.get('other', '?')} in the lineage of {d['lineage']} "
                f"(benchmark/reports/{LISTED_APART})" for w in why] for t, why in hit.items()}


def read_apart(tablets: Iterable[str], model_dir: str | Path, lm_path: str | Path) -> dict[str, list[str]]:
    """relatives_apart for one planned read (the model's lineage, its LM: cuneiform.jobs.catchup's and testapart's
    report-apart lists), plus what I-474's set-apart list names for the model's lineage (listed_apart); an input that
    cannot be told stops (ValueError): a test read's list is never left incomplete."""
    got, unknown = relatives_apart(tablets, [lineage_inputs(model_dir), lm_inputs(lm_path)])
    if unknown:
        raise ValueError(f"the same-object records to report apart cannot be told: {'; '.join(unknown)}")
    for t, why in listed_apart(tablets, model_dir).items():
        got.setdefault(t, []).extend(why)
    return {t: [f"I-474: {w}" for w in why] for t, why in sorted(got.items())}


def for_runs(runs: list[str], tablets: Iterable[str], runs_dir: str | Path = "runs") -> Clean:
    """clean() over the runs compared (each run's run_inputs)."""
    return clean(tablets, [run_inputs(r, runs_dir) for r in runs])


def recorded() -> dict[str, dict[str, object]]:
    """{run: {n_all, f1_all, n_clean, f1_clean, clean_how}} of the reads of record (I-474's clean subsets,
    python -m cuneiform.clean_subset_table); a file computed under a relatives file no version holds today is said stale in
    clean_how (sealedsets.stamped)."""
    from . import evalsets as E, sealedsets as SS
    f = E.bench("clean_subsets_i474.json", must_exist=False)
    if not f.is_file():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    stale = SS.records_stale(d, E.bench)
    return {run: {"n_all": e["n_all"], "f1_all": e["f1_all"], "n_clean": None if stale else e["n"],
                  "f1_clean": None if stale else e["f1"],
                  "clean_how": ("stale: computed under another relatives file or confirmed same-object list; run "
                                "python -m cuneiform.clean_subset_table"
                                if stale else e["how"])} for run, e in d["runs"].items()}


def with_clean(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The reads of record ROWS (records.rows) each with its all-tablet and clean-subset numbers (recorded()); a run
    the file does not hold says so in clean_how."""
    clean = recorded()
    missing = {"clean_how": "not in benchmark/records/clean_subsets_i474.json: run python -m cuneiform.clean_subset_table"}
    return [{**r, **clean.get(str(r["run"]), missing)} for r in rows]
