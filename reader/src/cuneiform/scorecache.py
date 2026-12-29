"""The per-tablet score cache of a run (runs/<run>/tablet_scores.parquet, predstore.SCORES: derived, not in git) as the
scripts that pool or pair tablets read it: rebuilt on demand by re-scoring when a scored tablet has none or when it was
scored under something else than the run's summary.json (IDEAS I-524: a stamp of the gold parse, gold revision, gold
set and per-tablet numbers, written with the cache by runs.score_run, in the Parquet file's metadata:
scorestamp)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from cuneiform.errors import CheckFailedError, ConfigError, MissingInputError, StaleArtifactError
from . import ondisk_files as ODF
from . import predstore as PS, provisional as PV, runs as RU, scorestamp as ST
from .portable import guards as PG


RESCORE_HINT = "regenerate them: uv run python -m cuneiform.score_cache_rebuild RUN (or cuneiform.runs.score_run)"


def summary_stamp(sm: dict[str, Any], level: str) -> str:
    """score_stamp of summary.json SM's LEVEL scores: the stamp a cache that matches it carries."""
    return ST.score_stamp(sm.get("gold_parse", "v0"), RU.summary_gold_revision(sm), sm.get("gold_set"),
                       sm[level]["per_tablet"])


def scored_now(run_dir: Path) -> str | None:
    """None if RUN_DIR's summary.json is scored under today's gold parse and revision (as a fresh read is), else what
    differs: a replay check that compares the run with a fresh read stops on it (I-453's NB base, scored under v4)."""
    from cuneiform import atf
    sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    have = (sm.get("gold_parse", "v0"), RU.summary_gold_revision(sm))
    if have == (atf.GOLD_PARSE, RU.GOLD_REVISION):
        return None
    return (f"{run_dir.name} is scored under gold parse {have[0]}, revision {have[1]}, a fresh read under "
            f"{atf.GOLD_PARSE}, {RU.GOLD_REVISION}: re-score it first (python -m cuneiform.gold_rescore {run_dir.name})")


def tablet_scores(run: str, level: str = "sign", runs_dir: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Per-tablet scores of RUN at LEVEL ({pid: score.score_dict}), for the scripts that pool or pair tablets
    (cached_tablet_scores), rebuilt on demand: when a tablet the run's summary.json scored has no cached score, the run
    is re-scored first (score_run under the summary's gold parse, writing the cache and not the summary), and the new
    per-tablet F1 must equal the summary's, else it stops (the gold or the scorer changed since: re-score the run). A
    cache scored under something else than the summary (cache_matches: e.g. the summary was re-scored under a new
    gold parse and the cache left from the old one) is rebuilt the same way (IDEAS I-524).
    runs_dir defaults to runs.RUNS; a run elsewhere is not re-scored (it stops, naming the command). A read made with a
    provisional checkpoint (cuneiform setup --provisional, IDEAS I-518) stops: no tool pairs or pools its tablets; so does a
    portable read made without the research guards (cuneiform.portable.guards, IDEAS I-586)."""
    what = "a tool that pairs or pools tablets' scores"
    root = PG.refused(PV.refused(RU.run_dir(run, runs_dir), what), what)     # nor a portable read's (I-586)
    sj = root / "summary.json"
    if sj.exists():
        sm = ODF.RunSummary.read(sj).as_dict()
        pt = sm.get(level, {}).get("per_tablet")
        if (pt is not None and _stale(root, level, sm, pt)
                and root.resolve() == RU.run_dir(run).resolve()):    # a run elsewhere is not re-scored: it stops below
            _rebuild_scores(run, root, level, sm)
    return cached_tablet_scores(run, level, runs_dir)


def sign_counts(run: str, runs_dir: Path | str | None = "runs") -> dict[str, tuple[Any, ...]]:
    """{tablet: (pred signs, matched pred, visible gold, matched visible)} of RUN's sign scores (tablet_scores): the
    count rows the paired comparisons pool (cuneiform.widened_pairs, cuneiform.power; paired_ci.py)."""
    return {p: (s["pred_signs"], s["matched_pred"], s["gold_visible"], s["matched_visible"])
            for p, s in tablet_scores(run, "sign", runs_dir=runs_dir).items()}


def paired_rows(run_a: str, run_b: str, runs_dir: Path | str, only: set[str] | None = None,
                exclude: set[str] | frozenset[str] = frozenset()) -> tuple[Any, Any]:
    """Paired count rows (numpy arrays, one row per tablet in name order) of two reads; a tablet the two do not both
    cover stops, as in paired_ci. ONLY: the declared subset (each of its tablets must be in the reads); else every
    tablet less EXCLUDE."""
    import numpy as np
    a, b = sign_counts(run_a, runs_dir), sign_counts(run_b, runs_dir)
    if set(a) != set(b):
        raise CheckFailedError(reason=f"{run_a} and {run_b} cover different tablets ({len(set(a) ^ set(b))} not in both)",
                               check="agreement", ids=tuple(sorted(set(a) ^ set(b))))
    pids = sorted(set(a) - exclude) if only is None else sorted(set(a) & only)
    if only is not None and len(pids) != len(only):
        raise ConfigError(subject="--only", reason=f"{len(only - set(a))} of its tablets are not in the reads",
                          setting="--only")
    return np.array([a[p] for p in pids], float), np.array([b[p] for p in pids], float)


def cached_tablet_scores(run: str, level: str = "sign", runs_dir: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Per-tablet scores of RUN at LEVEL from the run's cache only (never re-scored). The cache is derived and not in
    git: runs/<run>/tablet_scores.parquet (predstore.SCORES; before 2026-11-30 one tablets/<pid>/score_<level>.json
    per tablet, still read where no table exists). The run's summary.json says which tablets were scored: if any of
    them has no cached score, this stops and names the command that makes them, rather than comparing the tablets that
    happen to have one (rule 4); so does a cache scored under something else than the summary (cache_matches;
    tablet_scores rebuilds it). A run with no summary.json (a test fixture) uses the scores it has; with none, it
    stops. runs_dir defaults to runs.RUNS."""
    root = RU.run_dir(run, runs_dir)
    have = PS.read_scores(root, level) or {}
    sj = root / "summary.json"
    if sj.exists():
        pt = ODF.RunSummary.read(sj).as_dict().get(level, {}).get("per_tablet")
        if pt is None:
            raise MissingInputError(subject=str(run), reason=f"summary.json has no {level}-level per-tablet scores; score "
                                                             "the run (cuneiform.runs.score_run) at that level",
                                    path=str(sj))
        missing = sorted(set(pt) - set(have))
        if missing:
            raise MissingInputError(subject=str(run), reason=f"{len(missing)} of {len(pt)} scored tablets have no "
                                                             f"cached {level} score (e.g. {missing[:3]}); per-tablet "
                                                             f"scores are not in git: {RESCORE_HINT}",
                                    ids=tuple(missing))
        if not cache_matches(root, level, ODF.RunSummary.read(sj).as_dict(), have):
            raise StaleArtifactError(subject=str(run), reason=f"the cached {level} scores were not scored under what "
                                                              "summary.json was (its gold parse, gold revision or "
                                                              f"per-tablet scores differ): {RESCORE_HINT}")
        return {p: have[p] for p in sorted(pt)}   # a score left from an earlier scoring is not part of the run's score
    if not have:
        raise MissingInputError(subject=str(run), reason=f"not scored (no summary.json and no {level} per-tablet scores "
                                                         f"under {root}); score it with cuneiform.runs.score_run",
                                path=str(root))
    return dict(sorted(have.items()))


# summary.json per_tablet key -> the score cache's (score.score_dict) field
_PER_TABLET = (("p", "precision"), ("r", "recall"), ("f1", "f1"), ("cer", "cer"), ("fab", "fabrication_rate"),
               ("lines_g", "n_gold_lines"), ("lines_p", "n_pred_lines"))


def cache_matches(root: Path, level: str, sm: dict[str, Any], have: dict[str, dict[str, Any]]) -> bool:
    """Whether the score cache HAVE ({pid: score dict}) of run folder ROOT was scored under what summary SM's LEVEL
    was: its stamp (score_stamp, written with the cache since 2026-12-06) equals summary_stamp; a cache without one
    must hold the summary's per-tablet numbers (p, r, f1, cer, fab, line counts, as score_run rounds them) for every
    tablet. A cache left from another gold parse or revision fails either way (IDEAS I-524)."""
    stamp = ST.read_score_stamp(root, level)
    if stamp is not None:
        return stamp == summary_stamp(sm, level)
    for p, want in sm[level]["per_tablet"].items():
        got = have.get(p)
        if got is None or any(k in want and c in got and round(got[c], 3) != want[k] for k, c in _PER_TABLET):
            return False
    return True


def _stale(root: Path, level: str, sm: dict[str, Any], pt: dict[str, Any]) -> bool:
    """Whether ROOT's LEVEL score cache must be rebuilt for summary SM (per-tablet scores PT): a scored tablet has no
    cached score, or the cache was scored under something else (cache_matches)."""
    have = PS.read_scores(root, level) or {}
    return bool(set(pt) - set(have)) or not cache_matches(root, level, sm, have)


def _rebuild_scores(run: str, root: Path, level: str, sm: dict[str, Any]) -> None:
    """Re-score RUN (folder ROOT) at LEVEL into its score cache, under the gold parse its summary SM was scored under.
    The gold files must be at the revision the summary was scored under (else stop before scoring), and every
    per-tablet number the summary holds (p, r, f1, cer, fab, line counts) must come out the same (else the gold or
    the scorer changed since: stop)."""
    if Path(root).resolve() != RU.run_dir(run).resolve():
        raise MissingInputError(subject=str(run), reason=f"no cached per-tablet {level} scores under {root}, and only "
                                                         f"runs under {RU.RUNS} are re-scored here: {RESCORE_HINT}",
                                path=str(root))
    pt = sm[level]["per_tablet"]
    want_rev, now_rev = RU.summary_gold_revision(sm), RU.gold_revision_of(list(pt))
    if want_rev != now_rev and set(pt) & RU.revised_pids(want_rev, now_rev):
        raise StaleArtifactError(subject=str(run), reason=f"summary.json was scored under gold revision {want_rev}, the "
                                                          f"gold files are at {now_rev}: re-score the run (python -m "
                                                          f"cuneiform.gold_rescore {run}), not just its cache",
                                 path=str(Path(root) / "summary.json"))
    print(f"{run}: per-tablet {level} scores missing or stale (derived, not in git): re-scoring the run",
          file=sys.stderr, flush=True)
    out = RU.score_run(run, levels=(level,), write_summary=False, gold_parse=sm.get("gold_parse", "v0"))
    have = PS.read_scores(root, level) or {}
    new = out[level]["per_tablet"]
    bad = sorted(p for p in pt if p not in have or new.get(p) != pt[p])
    if bad:
        raise StaleArtifactError(subject=str(run), reason=f"re-scored per-tablet {level} F1 differs from summary.json "
                                                          f"on {len(bad)} tablets (e.g. {bad[:3]}): the gold or the "
                                                          "scorer changed since it was scored; re-score the run "
                                                          f"(python -m cuneiform.gold_rescore {run})", ids=tuple(bad))
