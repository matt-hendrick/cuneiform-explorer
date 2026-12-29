"""Experiment run management.

Layout:
  runs/<run_name>/config.json
  runs/<run_name>/tablets/<pid>/views/*.jpg      reader inputs (never contain gold)
  runs/<run_name>/tablets/<pid>/context.json     metadata the reader may see
  runs/<run_name>/preds.parquet                  reader output, every tablet (IDEAS I-312; cuneiform.predstore has the
                                                 format). Until 2026-11-30 runs/<run_name>/tablets/<pid>/pred.json, one
                                                 file per tablet: still read, the same way. Read and write predictions
                                                 only through pred / preds / pred_pids / has_pred / write_preds /
                                                 pred_writer (tests/registry/test_predstore.py checks no script opens the files)
  runs/<run_name>/tablet_scores.parquet          per-tablet scores, written by score_run; derived, not in git, rebuilt
                                                 on demand by tablet_scores (until 2026-11-30 tablets/<pid>/score_<level>.json)
  runs/<run_name>/summary.json / summary.md

Gold lives in data/gold/<pid>.atf. score_run reads it, and every script that compares a run with gold reads it through
RunGold (the parse and revision the run was scored under; IDEAS I-314).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError, MissingInputError, StaleArtifactError
from cuneiform.paths import repo_files as _AR
from . import atf as A
from cuneiform.paths import repo_files as _BF
from . import cdli, http, imaging
from . import predstore as PS, scorestamp as ST
from . import score as S
from . import strata as STR, tokenoptions as TO
from .evalsets import data_dir as _data_root
from . import evalsets as _E
from .evalsets import repo_path
from .paths.data_root import is_portable_home
from . import ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Unpack

    from .imaging import ViewOptions

RUNS = http.ROOT / "runs"
# gold and photos from the data root (CUNEIFORM_DATA, else this checkout's data/), the root a run's FACES_DIR resolves
# under (faces_dir): one data root for everything score_run reads (IDEAS I-229)
GOLD = _data_root() / "gold"
IMG = _data_root() / "img"

READER_CONTEXT_KEYS = ("period", "genre", "language", "provenience")

# Parsed gold, per process (IDEAS I-228): score_run parses each gold file four times (two levels, in the scores and in
# the pooled calibration), and the golden tests re-score ~320 runs over the same gold. The key is the file's path, pid,
# mtime_ns and size, the sign list the parse named signs with (atf.REF and its file's mtime_ns and size) and gold parse
# v7's rules on (tokenoptions.active_rules: a study turns them on one at a time), so an edited gold file, another OGSL
# or another rule set is parsed again. A hit returns the same Text: nothing on the scoring path writes to
# gold (score, line_count_error, readable_recall and _pooled_calibration only read it; tests/scoring/test_score_cache.py
# checks it), so callers must not modify it. A hit does not count atf.QUALIFIER_UNKNOWN again (no scorer reads it).
_GOLD_CACHE: dict[tuple[str, str, str], tuple[tuple, A.Text]] = {}   # (path, pid, gold parse version)
GOLD_CACHE_MAX = 20000          # entries; ~3,000 gold files in data/gold


def _osl_state() -> tuple:
    p = Path(A.REF) / "ogsl" / "ogsl" / "ogsl-sl.json"
    st = p.stat() if p.exists() else None
    return str(A.REF), st and st.st_mtime_ns, st and st.st_size


def parsed_gold(path: Path, pid: str, gold_parse: str | None = None) -> A.Text:
    """atf.parse of the gold file at PATH (read as UTF-8, errors replaced) under gold parse version GOLD_PARSE
    (atf.GOLD_PARSES; default atf.GOLD_PARSE, the current one), cached per process (see _GOLD_CACHE)."""
    gp = A.GOLD_PARSE if gold_parse is None else gold_parse
    opts = A.gold_parse_options(gp)
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size, _osl_state(), TO.active_rules())
    key = (str(path), pid, gp)
    hit = _GOLD_CACHE.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    t = A.parse(path.read_text(encoding="utf-8", errors="replace"), pid, **opts)
    if len(_GOLD_CACHE) >= GOLD_CACHE_MAX:
        _GOLD_CACHE.clear()
    _GOLD_CACHE[key] = (stamp, t)
    return t


def parsed_prediction(raw: dict, pid: str, memo: dict, gold_parse: str) -> A.Text:
    """S.load_prediction of tablet PID's prediction RAW under GOLD_PARSE (the version the gold is read with), parsed
    once per score_run (memo: one version per score_run). A repeat replays the lines the first parse added to
    S.CONF_MISMATCH, so the count score_run reports is the same as with a parse per use."""
    hit = memo.get(pid)
    if hit is None:
        n0 = len(S.CONF_MISMATCH)
        t = S.load_prediction(raw, gold_parse)
        memo[pid] = (t, S.CONF_MISMATCH[n0:])
        return t
    S.CONF_MISMATCH.extend(hit[1])
    return hit[0]


# ---- predictions (IDEAS I-312): every reader and writer goes through these -------------------------------------
# RUN is a run name (under RUNS, or RUNS_DIR when given) or a Path to the run's folder. Both layouts are read the same
# way (cuneiform.predstore): runs/<run>/preds.parquet, and the old runs/<run>/tablets/<pid>/pred.json.

def run_dir(run: str | Path, runs_dir: Path | str | None = None) -> Path:
    """The folder of RUN: RUN itself when a Path, else where the run of that name sits under RUNS_DIR (default RUNS):
    runs/record/, runs/active/, runs/archive/<yyyy-mm>/ or the top (cuneiform.paths.repo_files.run_dir; IDEAS I-369); a new
    run is written to runs/active/<run>."""
    if isinstance(run, Path):
        return run
    return _AR.run_dir(run, runs=runs_dir if runs_dir is not None else RUNS)


def pred(run: str | Path, pid: str, runs_dir: Path | str | None = None) -> dict:
    """Tablet PID's prediction in RUN (the pred.json dict: pid, reader, lines, ...). A missing one stops."""
    return PS.pred(run_dir(run, runs_dir), pid)


def preds(run: str | Path, runs_dir: Path | str | None = None, pids: Iterable[str] | None = None) -> dict[str, dict]:
    """{pid: prediction} of every tablet of RUN that has one, in predstore.order; PIDS: only these (a missing one
    stops)."""
    return PS.preds(run_dir(run, runs_dir), pids)


def pred_pids(run: str | Path, runs_dir: Path | str | None = None) -> list[str]:
    """The tablets of RUN with a prediction, in predstore.order ([] for a run with none, or no folder)."""
    return PS.pids(run_dir(run, runs_dir))


def has_pred(run: str | Path, pid: str, runs_dir: Path | str | None = None) -> bool:
    return PS.has(run_dir(run, runs_dir), pid)


def has_preds(run: str | Path, runs_dir: Path | str | None = None) -> bool:
    """Whether RUN holds any prediction (a read, as opposed to a prepared input run or a refused start)."""
    return PS.layout(run_dir(run, runs_dir)) is not None


def tablet_dirs(run: str | Path, runs_dir: Path | str | None = None) -> list[str]:
    """The tablet folders of RUN (runs/<run>/tablets/<pid>/: views, context.json; a read made from a prepared run
    has them), sorted; [] without a tablets folder."""
    t = run_dir(run, runs_dir) / "tablets"
    return PS.order(d.name for d in t.iterdir() if d.is_dir()) if t.is_dir() else []


def run_tablets(run: str | Path, runs_dir: Path | str | None = None) -> list[str]:
    """Every tablet RUN was given or read (predstore.tablet_ids: its tablet folders and its predictions)."""
    return PS.tablet_ids(run_dir(run, runs_dir))


def unread_tablets(run: str | Path, runs_dir: Path | str | None = None) -> list[str]:
    """The tablet folders of RUN with no prediction: tablets the reader was given and did not read (IDEAS I-284)."""
    have = set(pred_pids(run, runs_dir))
    return [p for p in tablet_dirs(run, runs_dir) if p not in have]


def write_preds(run: str | Path, by_pid: dict, runs_dir: Path | str | None = None, replace: bool = False) -> Path:
    """Write RUN's predictions {pid: pred dict}, all of them: runs/<run>/preds.parquet (predstore.write: an empty
    BY_PID stops, and so does a run that has the file already unless REPLACE)."""
    return PS.write(run_dir(run, runs_dir), by_pid, replace=replace)


def pred_writer(run: str | Path, runs_dir: Path | str | None = None, resume: bool = False,
                flush_s: float = 30.0) -> PS.Writer:
    """A writer that adds RUN's predictions tablet by tablet (predstore.Writer: flushed every FLUSH_S s and on close;
    RESUME keeps those already written). Use as a context manager so the last tablets are written on any exit."""
    return PS.Writer(run_dir(run, runs_dir), resume=resume, flush_s=flush_s)


def fetch_photo(pid: str, kind: str = "photo") -> Path | None:
    p = IMG / f"{pid}{'' if kind == 'photo' else '_' + kind}.jpg"
    if p.exists():
        return p
    b = cdli.image(pid, kind)
    if not b:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
    return p


GOLD_FETCH_ENV = "GOLD_FETCH"           # =1: fetch_gold downloads a missing gold file from CDLI, recorded (IDEAS I-269)
GOLD_FETCH_LOG = "_fetched.jsonl"       # under GOLD: one line per fetch (pid, result, rev, when)
NO_GOLD_SUFFIX = ".nogold"              # GOLD/<pid>.nogold: a recorded fetch found no CDLI text for pid


def _gold_fetch_on(fetch: bool | None) -> bool:
    if fetch is not None:
        return fetch
    v = os.environ.get(GOLD_FETCH_ENV, "")
    if v not in ("", "0", "1"):
        raise ConfigError(subject=f"{GOLD_FETCH_ENV}={v!r}", reason="1 (fetch missing gold from CDLI, recorded) or "
                                                                    "unset/0 (stop)", setting=GOLD_FETCH_ENV)
    return v == "1"


def fetch_gold(pid: str, fetch: bool | None = None) -> Path | None:
    """GOLD/<pid>.atf, the frozen gold text. None only when a recorded fetch found no CDLI text for pid
    (GOLD/<pid>.nogold): the tablet has no gold and the scorer skips it, counted in coverage().

    A gold file that is missing stops (rule 4). Until 2026-11-29 this fetched today's CDLI text silently, so a fresh
    clone scored against a later revision of the text than this machine's gold with no error (IDEAS I-269, the I-251
    smoke test). Fetching happens only on request: fetch=True, or GOLD_FETCH=1 in the environment (fetch=None). A fetch
    writes <pid>.atf and <pid>.rev (the CDLI inscription id), or <pid>.nogold when CDLI has no text, and appends what
    it got and when to GOLD/_fetched.jsonl, and says so on stdout."""
    p = GOLD / f"{pid}.atf"
    if p.exists():
        return p
    if (GOLD / f"{pid}{NO_GOLD_SUFFIX}").exists():
        return None
    if not _gold_fetch_on(fetch):
        raise MissingInputError(subject=str(pid), reason=f"no gold file {p} (and no {pid}{NO_GOLD_SUFFIX} record of a "
                                                         "fetch that found none). Restore the frozen gold (data/gold "
                                                         "is not in git), or fetch today's CDLI text, recorded in "
                                                         f"{GOLD / GOLD_FETCH_LOG}, with {GOLD_FETCH_ENV}=1: it may be "
                                                         "a later revision than the gold the committed scores used",
                                path=str(p), ids=(pid,))
    if not re.fullmatch(r"P\d{6}", pid):
        raise MissingInputError(subject=str(pid), reason=f"no gold file {p}, and {GOLD_FETCH_ENV} fetches CDLI "
                                                         "P-numbers only (an eBL fragment's gold comes from the eBL "
                                                         "downloads)", path=str(p), ids=(pid,))
    t = cdli.text(pid)
    GOLD.mkdir(parents=True, exist_ok=True)
    when = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec = {"pid": pid, "fetched_at": when, "source": "cdli", "result": "text" if t else "no text",
           "rev": t.rev if t else None}
    if t:
        p.write_text(t.atf, encoding="utf-8")
        (GOLD / f"{pid}.rev").write_text(str(t.rev), encoding="utf-8")
    else:
        (GOLD / f"{pid}{NO_GOLD_SUFFIX}").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with open(GOLD / GOLD_FETCH_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"GOLD FETCH {pid}: {rec['result']}" + (f" (CDLI inscription {t.rev})" if t else "") +
          f" at {when}, recorded in {GOLD / GOLD_FETCH_LOG}", flush=True)
    return p if t else None


def prepare(run: str, rec: dict, enhance: tuple[str, ...] = ("clahe",), image_kind: str = "photo",
            **kw: Unpack[ViewOptions]) -> Path | None:
    pid = rec["pid"]
    d = run_dir(run) / "tablets" / pid
    src = fetch_photo(pid, image_kind)
    if not src:
        return None
    if image_kind.startswith("lineart"):
        views = imaging.prepare_lineart(src, d / "views")
    else:
        views = imaging.prepare(src, d / "views", enhance=enhance, **kw)
    ctx = {k: rec.get(k) for k in READER_CONTEXT_KEYS}
    ctx["image_kind"] = image_kind
    ctx["views"] = {k: str(Path(v).resolve()) for k, v in views.items()}
    (d / "context.json").write_text(json.dumps(ctx, indent=1, ensure_ascii=False), encoding="utf-8")
    return d


# Gold revisions (IDEAS I-270, owner decision 2026-11-29): a recorded change of gold FILES (gold parse versions change how
# the files are read, atf.GOLD_PARSES). Revision v1 regenerated the eBL gold files whose text the eBL converter v0
# mis-wrote (atf.EBL_CONVERTER; lines labelled "a+1.", the brackets of a dropped alternative) from the raw eBL export:
# benchmark/gold_revision_v1.json names each changed file with its old and new SHA-1 (scripts/data/gold_revision.py
# wrote it and applies it). Every other gold file is the same under every revision. score_run records the revision of
# the files it scored as summary.json "gold_revision" (a summary without it was scored under v0), read from the files
# themselves (gold_revision_of): a revised file with neither SHA-1 stops, so a half-applied or hand-edited revision is
# never scored as either.
GOLD_REVISIONS = {"v1": "benchmark/gold_revision_v1.json",      # revision -> its manifest (stable name; repo_files)
                  "v2": "benchmark/gold_revision_v2.json"}      # registered (goldbuild.BUILDS v2), not the recipe's
GOLD_REVISION = "v1"                                            # the revision scored (benchmark/current_recipe.json)


@cache
def gold_revision_manifest(revision: str) -> dict:
    """{pid: {"old_sha1", "new_sha1", ...}} of the gold files REVISION changed (GOLD_REVISIONS); unknown stops."""
    if revision not in GOLD_REVISIONS:
        raise ValueError(f"gold revision {revision!r}: not a revision ({', '.join(GOLD_REVISIONS)})")
    from .evalsets import ROOT as _ROOT
    return json.loads(_BF.benchmark_path(GOLD_REVISIONS[revision], _ROOT).read_text(encoding="utf-8"))["files"]


def revised_pids(a: str, b: str) -> set[str]:
    """The tablets whose gold files differ between gold revisions A and B (v0 is the files before any revision)."""
    order = ["v0", *GOLD_REVISIONS]
    for v in (a, b):
        if v not in order:
            raise ValueError(f"gold revision {v!r}: not a revision ({', '.join(order)})")
    lo, hi = sorted((order.index(a), order.index(b)))
    return {p for v in order[lo + 1:hi + 1] for p in gold_revision_manifest(v)}


def gold_revision_of(pids: Iterable[str], gold_dir: Path | None = None) -> str:
    """The gold revision the gold files of PIDS are at. A revised file's SHA-1 names the revisions it is the text of
    (its first manifest's old text before that revision, each change's new text from it on: a file revision v1 changed
    and v2 did not is at v1 or v2); the files' revision is one they all share: GOLD_REVISION when it is among them
    (files no revision changed are the same under all), else the latest. A revised file holding none of its texts, or
    files with no revision in common (a revision half applied), stops (rule 4)."""
    gdir = Path(gold_dir) if gold_dir is not None else GOLD
    order = ["v0", *GOLD_REVISIONS]
    mans = {v: gold_revision_manifest(v) for v in GOLD_REVISIONS}
    possible = set(order)
    for p in sorted({x for x in pids if any(x in m for m in mans.values())}):
        if not (f := gdir / f"{p}.atf").exists():
            continue
        h = hashlib.sha1(f.read_bytes()).hexdigest()
        touched = [v for v in GOLD_REVISIONS if p in mans[v]]
        text, at = mans[touched[0]][p]["old_sha1"], set()
        for v in order:
            if v in touched:
                text = mans[v][p]["new_sha1"]
            if h == text:
                at.add(v)
        if not at:
            raise ValueError(f"gold file {f}: SHA-1 {h} is neither gold revision {touched[-1]}'s "
                             f"({mans[touched[-1]][p]['new_sha1']}) nor the one before it "
                             f"({mans[touched[-1]][p]['old_sha1']}): edited by hand? "
                             "(scripts/data/gold_revision.py status)")
        if not possible & at:
            raise ValueError(f"gold files under {gdir} are at gold revisions {sorted(possible)} and {sorted(at)} ({p}): "
                             "a revision half applied (scripts/data/gold_revision.py apply)")
        possible &= at
    return GOLD_REVISION if GOLD_REVISION in possible else max(possible, key=order.index)


def gold_converter(pids: Iterable[str], gold_dir: Path | None = None) -> str:
    """The eBL converter the gold files of PIDS were written with, for a texts file copied from them (its sidecar's
    ebl_converter, IDEAS I-298): the converter of the gold revision they are at (gold_revision_of; v0 before any
    revision, else the one the revision's manifest names). A file no revision changed is the same under every one."""
    rev = gold_revision_of(pids, gold_dir)
    if rev == "v0":
        return "v0"
    from .evalsets import ROOT as _ROOT
    return json.loads(_BF.benchmark_path(GOLD_REVISIONS[rev], _ROOT).read_text(encoding="utf-8"))["converter"]


# Gold versions (IDEAS I-367): a forward version of a frozen set that keeps its base's tablets and corrects some of
# their gold texts (nb-ebl-valv2: nb-ebl-val with BM.48770 less the lines of a join its photo does not show and
# BM.47185's column 4 on the reverse; benchmark/sets/forward_sets_v3.json, python -m cuneiform.forward_gold_versions). The
# corrected texts are files of their own (benchmark/sets/forward_gold_texts_v3/), never data/gold, so every other read
# of those tablets keeps the gold files. A run named after such a version (runs/nb-ebl-valv2.<model>...; a read of it
# under another name stops before reading, records.config_set_code) is scored on them: score_run records the set as
# summary.json "gold_set", RunGold reads the same files, and goldcheck stops a comparison across two golds.
def gold_corrections() -> dict[str, dict[str, dict]]:
    """{set code: {pid: correction}} of every evalsets.FORWARD_SETS file's "gold": the versions that correct a gold
    text, each correction {"base_sha1", "sha1", "file", "text", "change", "why", ...}."""
    out: dict[str, dict[str, dict]] = {}
    for f in _E.FORWARD_SETS:
        for code, fix in json.loads(_E.bench(f).read_text(encoding="utf-8")).get("gold", {}).items():
            if code in out or code not in _E.FORWARD_OF:
                raise ValueError(f"benchmark/{f}: gold for {code}, twice or not a forward version (FORWARD_OF)")
            out[code] = fix
    return out


def set_gold(code: str) -> dict[str, dict]:
    """{pid: correction} of the gold texts a read of CODE is scored on in place of the gold files: the corrections of
    CODE and of every set it is a forward version of (a newer correction of a tablet replaces an older one), for CODE's
    tablets; {} for a set that corrects none (every base set, every version that only leaves tablets out)."""
    fixes, out = gold_corrections(), {}
    for c in reversed(_E.forward_chain(code)):
        out.update(fixes.get(c, {}))
    ids = next((set(i) for c, _r, i, _s in _E.frozen_sets() if c == code), set()) if out else set()
    return {p: v for p, v in out.items() if p in ids}


def gold_set_of_run(run: str | Path) -> str | None:
    """The gold version RUN is scored on: the set its name reads (evalsets.frozen_set_of_run) when that set corrects
    gold (set_gold), else None (the gold files)."""
    fs = _E.frozen_set_of_run(Path(run).name)
    return fs[0] if fs and set_gold(fs[0]) else None


def set_gold_files(code: str | None, gold_dir: Path | None = None) -> dict[str, Path]:
    """{pid: the corrected gold file} a read of CODE is scored on (set_gold; {} for None), each checked: the tablet's
    gold file under GOLD_DIR (default GOLD) must be the text the correction was made from (its base_sha1), and the
    corrected file the version's text (its sha1). Either differing stops (rule 4): a changed gold file needs a new
    version."""
    out: dict[str, Path] = {}
    for pid, fix in sorted(set_gold(code).items()) if code else ():
        f, g = Path(gold_dir if gold_dir is not None else GOLD) / f"{pid}.atf", repo_path(fix["file"])
        h = hashlib.sha1(f.read_bytes()).hexdigest() if f.exists() else "no file"
        if h != fix["base_sha1"] or not g.is_file() or hashlib.sha1(g.read_bytes()).hexdigest() != fix["sha1"]:
            raise StaleArtifactError(subject=str(code), reason=f"{pid}'s gold was corrected from the file with SHA-1 "
                                                               f"{fix['base_sha1']} ({f} is {h}) into {g} (SHA-1 "
                                                               f"{fix['sha1']}): one of them changed since; a changed "
                                                               "gold file needs a new gold version (python -m "
                                                               "cuneiform.forward_gold_versions check)",
                                     path=str(f), ids=(pid,))
        out[pid] = g
    return out


def score_run(run: str, levels: tuple[str, ...] = ("sign", "reading"), write_summary: bool = True, gold_parse: str | None = None,
              write_tablets: bool = True) -> dict:
    """Score every tablet of RUN that has a pred.json and gold.
    Which tablets (the rule, IDEAS I-284): a tablet folder without pred.json (the reader did not read it) and a tablet
    without gold (fetch_gold None: a GOLD/<pid>.nogold record of a fetch that found no CDLI text) are left out of every
    number; a missing gold file without that record stops (fetch_gold, rule 4). Neither skip is silent: summary.json
    "coverage" (coverage()) counts them, "n_unread" / "unread" and "n_no_gold" / "no_gold" (the first 20 pids), and
    prints a WARNING for unread folders and for a frozen set's missing or extra tablets. Metric scripts that re-score a
    run take the same tablets through scored_tablets(), which stops on an unread folder instead.
    Writes the per-tablet scores (the run's tablet_scores.parquet, predstore.write_scores) and, unless write_summary is
    False (python -m cuneiform.score_cache_rebuild, which only regenerates the per-tablet scores), the run's
    summary.json. The registry (cuneiform.registry.database) reads the new scores the next time it is queried.
    gold_parse: the gold parse version (atf.GOLD_PARSES) the gold is read with, default atf.GOLD_PARSE (the current
    one); recorded as summary.json "gold_parse" (IDEAS I-260). cuneiform.score_cache_rebuild and the golden test pass the version a
    summary was scored under, so what they write matches it. The gold files' revision (gold_revision_of: GOLD_REVISION
    unless a revised file is still at its old text) is recorded as "gold_revision" (IDEAS I-270). A run of a gold
    version (gold_set_of_run, IDEAS I-367) is scored on its corrected files for the tablets it corrects, recorded as
    "gold_set" (absent: the gold files throughout).
    write_tablets: False writes no per-tablet score file either (a dry run: rescore_gold_parse.py --dry-run)."""
    gp_version = A.GOLD_PARSE if gold_parse is None else gold_parse
    A.gold_parse_options(gp_version)            # an unknown version stops here
    if not has_preds(run):          # a run with no prediction at all is never scored as 0 tablets (rule 4)
        raise MissingInputError(subject=str(run), reason=f"no prediction under {run_dir(run)} (neither {PS.PREDS} nor "
                                                         f"tablets/*/{PS.OLD}): nothing to score",
                                path=str(run_dir(run)))
    raw = preds(run)                                 # every tablet with a prediction, by pid
    g_revision = gold_revision_of(list(raw))
    g_set = gold_set_of_run(run)                     # a gold version's corrected files (IDEAS I-367)
    fixed = set_gold_files(g_set)
    S.CONF_MISMATCH.clear()
    out, memo = {}, {}              # memo: each prediction parsed once (parsed_prediction)
    n_mismatch = 0                  # len(CONF_MISMATCH) after the first level's scoring loop (see below)
    scores: list[S.Score] = []      # the last level's (every level scores the same tablets)
    strata_items: dict = {}         # (level, pid): (gold, prediction, Score, raw): the strata file's (I-519)
    for lvl in levels:
        scores, line_errs = [], []                  # line_errs: line_count_error of each of scores
        for pid, pr in raw.items():
            gp = fetch_gold(pid)
            if not gp:
                continue
            gold = parsed_gold(fixed.get(pid, gp), pid, gp_version)
            pred_t = parsed_prediction(pr, pid, memo, gp_version)
            sc = S.score(gold, pred_t, lvl)
            line_errs.append(line_count_error(gold, pred_t))
            scores.append(sc)
            strata_items[(lvl, pid)] = (gold, pred_t, sc, pr)
        if lvl == levels[0]:
            n_mismatch = len(S.CONF_MISMATCH)
        agg = out[lvl] = S.aggregate(scores)
        agg["per_tablet"] = {s.pid: {"p": round(s.precision, 3), "r": round(s.recall, 3),
                                 "f1": round(s.f1, 3), "cer": round(s.cer, 3),
                                 "fab": round(s.fabrication_rate, 3),
                                 "lines_g": s.n_gold_lines, "lines_p": s.n_pred_lines,
                                 "line_err": e} for s, e in zip(scores, line_errs)}
        if write_tablets:
            PS.write_scores(run_dir(run), lvl, {s.pid: S.score_dict(s, True) for s in scores},
                            ST.score_stamp(gp_version, g_revision, g_set, agg["per_tablet"]))
        rg, rm = readable_recall(run, scores)
        agg["recall_readable"] = round(rm / max(1, rg), 4)       # recall on surfaces the reader was shown (§86)
        agg["gold_readable_share"] = round(rg / max(1, sum(s.gold_visible for s in scores)), 4)
        agg["mean_abs_line_count_err_per_tablet"] = round(
            sum(line_errs) / max(1, len(scores)), 2)
        agg["mean_rel_line_count_err"] = round(
            sum(e / max(1, s.n_gold_lines) for s, e in zip(scores, line_errs)) / max(1, len(scores)), 3)
        # pooled calibration
        agg["calibration"] = _pooled_calibration(raw, lvl, memo, gp_version, fixed)
    # confidences that fit neither tokens nor signs: line-level estimate used (score.py). The count is of predicted lines,
    # each scored pred.json counted once: the first level's scoring loop parses (or replays) every scored prediction
    # exactly once. Until 2026-11-27 it was len(CONF_MISMATCH) / len(levels) at the end, but each level's pooled
    # calibration replays the predictions too, so committed summaries hold twice the real number (IDEAS I-229).
    if n_mismatch:
        out["sign_conf_mismatch_lines"] = n = n_mismatch
        print(f"WARNING {run}: {n} predicted lines have a sign_conf list that fits neither their tokens nor their "
              f"signs; their signs got the line-level confidence (e.g. {S.CONF_MISMATCH[0]!r})")
    # gold with no text line (only `$` lines, e.g. P216542 "$ (misplaced)"): scored, but every predicted sign is a false
    # positive and the tablet's F1 is 0 whatever the reader does; named, never dropped (IDEAS I-226, rule 4)
    empty = sorted(s.pid for s in scores if s.n_gold_lines == 0) if levels else []
    if empty:
        out["gold_without_text_lines"] = empty
        print(f"WARNING {run}: {len(empty)} tablets have gold with no text line (only $ lines), scored as F1 0: "
              f"{' '.join(empty[:10])}")
    # the per-stratum diagnostics beside the scores, from the same sign-level Scores (cuneiform.strata, I-519)
    STR.write_scored(run_dir(run) if write_tablets else None, strata_items,
                     lambda pid, pr: shown_surfaces(run, pid, pred=pr), out, (gp_version, g_revision, g_set))
    out["coverage"] = coverage(run)
    out["gold_parse"] = gp_version
    out.update(gold_revision=g_revision, **({"gold_set": g_set} if g_set else {}))
    out["scored_at"] = time.strftime("%Y-%m-%d %H:%M")
    if not write_summary:
        return out
    ODF.RunSummary.write(run_dir(run) / "summary.json", out)     # checked, through a temporary file (I-418)
    return out


def gold_parse_of(run: str, runs_dir: Path | str | None = None) -> str | None:
    """The gold parse version RUN's summary.json was scored under ("gold_parse"; a summary without it was scored before
    the field existed, under v0), None for a run with no summary.json (IDEAS I-260)."""
    sj = run_dir(run, runs_dir) / "summary.json"
    if not sj.exists():
        return None
    return ODF.RunSummary.read(sj).as_dict().get("gold_parse", "v0")


def gold_revision_from_summary(run: str, runs_dir: Path | str | None = None) -> str | None:
    """The gold revision RUN's summary.json was scored under ("gold_revision"; missing: v0), None with no summary."""
    sj = run_dir(run, runs_dir) / "summary.json"
    if not sj.exists():
        return None
    return ODF.RunSummary.read(sj).as_dict().get("gold_revision", "v0")


def summary_gold_revision(sm: dict) -> str:
    """The gold revision a summary.json (SM) was scored under: its "gold_revision"; for a summary without the field
    (scored before 2026-11-29: the v0 files), v0 if it scored a file a revision changed, else GOLD_REVISION (its
    files are the same under every revision)."""
    if "gold_revision" in sm:
        return sm["gold_revision"]
    pt = sm.get("sign", {}).get("per_tablet", {})
    return "v0" if set(pt) & revised_pids("v0", GOLD_REVISION) else GOLD_REVISION


@cache
def ever_revised() -> frozenset:
    """The tablets any recorded gold revision changed (their file differs between v0 and GOLD_REVISION)."""
    return frozenset(revised_pids("v0", GOLD_REVISION))


class RunGold:
    """The gold of RUN's tablets as RUN was scored (IDEAS I-314): every metric or study script that compares a run's
    predictions with gold parses the gold through this, never through atf.parse or a bare parsed_gold, so its numbers
    are the scorer's even after the next gold parse version or gold revision (tests/scoring/test_gold_parse_routing.py checks
    the scripts; tests/gold_parse_allowlist.json names the exceptions and why).

      G = RunGold(run)          # stops if RUN has no summary.json (nothing records how its gold was read)
      gold = G(pid)             # parsed_gold(G.gold_dir / <pid>.atf, pid, G.version)
      gold = G(pid, path)       # the same for a gold file the caller located (fetch_gold, scored_tablets)

    version: the gold parse version RUN's summary.json was scored under ("gold_parse"; a summary without it: v0).
    revision: the gold revision it was scored under (summary_gold_revision). The files on disk are only ever at one
    revision, so a tablet whose file differs between the run's revision and the files' (revised_pids) stops (rule 4):
    the run must be re-scored (python -m cuneiform.gold_rescore RUN) before a metric can agree with its summary.
    unscored_parse: the parse to read an unscored run's gold with (no summary.json), named by a caller that scores a
    read before score_run has (cuneiform.wrong_tablet); None, the default, stops. It is never used for a scored run.
    gold_dir: default GOLD (the data root's, the scorer's).
    gold_set: the gold version RUN was scored on (summary.json "gold_set", IDEAS I-367; an unscored run's
    gold_set_of_run): its corrected files stand in for those tablets' gold files, wherever the caller found them."""

    def __init__(self, run: str | Path, runs_dir: Path | str | None = None, gold_dir: Path | str | None = None,
                 unscored_parse: str | None = None) -> None:
        d = run_dir(run, runs_dir)
        self.run = str(run)
        self.gold_dir = Path(gold_dir) if gold_dir is not None else GOLD
        sj = d / "summary.json"
        if sj.exists():
            sm = ODF.RunSummary.read(sj).as_dict()
            self.version, self.revision, self.scored, self.gold_set = (sm.get("gold_parse", "v0"),
                                                                       summary_gold_revision(sm), True,
                                                                       sm.get("gold_set"))
        elif unscored_parse is not None:
            # Installed homes have no frozen sets, even when a local read is still
            # writing its exports and has yet to publish portable.json.
            self.version, self.revision, self.scored, self.gold_set = (
                unscored_parse, None, False,
                None if is_portable_home(self.gold_dir.parent) else gold_set_of_run(d),
            )
        else:
            raise MissingInputError(subject=str(run), reason=f"no summary.json under {d}: the run was never scored, so "
                                                             "nothing records the gold parse to read its gold with; "
                                                             "score it first (cuneiform.runs.score_run)", path=str(sj))
        A.gold_parse_options(self.version)        # an unknown version stops here
        self.fixed = set_gold_files(self.gold_set, self.gold_dir)

    def check_revision(self, pid: str, gold_dir: Path | None = None) -> None:
        """Stop when PID's gold file (under GOLD_DIR, default self.gold_dir) is not at the revision RUN was scored
        under and the two revisions' files differ for PID."""
        if self.revision is None or pid not in ever_revised():
            return
        gdir = Path(gold_dir) if gold_dir is not None else self.gold_dir
        if not (gdir / f"{pid}.atf").exists():
            return
        now = gold_revision_of([pid], gdir)
        if now != self.revision and pid in revised_pids(self.revision, now):
            raise StaleArtifactError(subject=str(self.run), reason=f"scored under gold revision {self.revision}, but "
                                                                   f"{pid}'s gold file under {gdir} is at {now}, and "
                                                                   "the two differ: re-score the run first (python -m "
                                                                   f"cuneiform.gold_rescore {self.run})", ids=(pid,))

    def __call__(self, pid: str, path: Path | str | None = None) -> A.Text:
        p = self.fixed.get(pid) or (Path(path) if path is not None else self.gold_dir / f"{pid}.atf")
        self.check_revision(pid, p.parent)
        return parsed_gold(p, pid, self.version)

    def text(self, pid: str, path: Path | str | None = None) -> str:
        """The gold file's text (UTF-8, errors replaced, as parsed_gold reads it), after the same revision check: for
        a caller that needs the raw text beside the parse."""
        p = self.fixed.get(pid) or (Path(path) if path is not None else self.gold_dir / f"{pid}.atf")
        self.check_revision(pid, p.parent)
        return p.read_text(encoding="utf-8", errors="replace")

    def parse_text(self, text: str, pid: str) -> A.Text:
        """A gold TEXT held elsewhere (a frozen set file's copy of the gold) parsed under RUN's gold parse version."""
        return A.parse(text, pid, **A.gold_parse_options(self.version))

    def prediction(self, raw: dict | str) -> A.Text:
        """A prediction of RUN (a pred.json dict, its JSON text, or one built from it) read for scoring under RUN's
        gold parse version, as its gold is read (score.load_prediction; IDEAS I-524): v5 splits a predicted 35(disz)
        only where the gold's 35 is split too."""
        return S.load_prediction(raw, self.version)


@cache
def run_gold(run: str | Path, runs_dir: Path | str | None = None, gold_dir: Path | str | None = None) -> RunGold:
    """RunGold(RUN, RUNS_DIR, GOLD_DIR), made once per process: for worker functions called once per tablet."""
    return RunGold(run, runs_dir, gold_dir)


def coverage(run: str) -> dict:
    """What score_run scored against what it should have (§86 item 21): the run's tablets with a prediction, those
    without gold (skipped by the scorer), and, for a run of a frozen evaluation set, the frozen tablets it lacks and
    the tablets it holds outside the list. A difference is printed, so a run prepared from a stale list or stopped
    part-way is never scored as if it were the set (runs/_nb-cdli-test held 134 tablets instead of v1's 105).
    "unread": the tablet folders without a prediction (the first 20; "n_unread" counts them), printed (IDEAS I-284)."""
    from .evalsets import frozen_set_of_run
    read = set(pred_pids(run))
    unread = unread_tablets(run)
    no_gold = sorted(p for p in read if not fetch_gold(p))
    out = {"read": len(read), "no_gold": no_gold[:20], "n_no_gold": len(no_gold), "unread": unread[:20],
           "n_unread": len(unread)}
    if unread:
        print(f"WARNING {run}: {len(unread)} tablet folders have no prediction (not read, not scored; e.g. "
              f"{unread[:3]})", flush=True)
    fs = frozen_set_of_run(run)
    if fs:
        code, ids = fs
        missing, extra = sorted(ids - read), sorted(read - ids)
        out.update(frozen_set=code, frozen=len(ids), missing=missing[:20], n_missing=len(missing),
                   extra=extra[:20], n_extra=len(extra))
        if missing or extra:
            print(f"WARNING {run}: {len(read)} tablets read; frozen {code} has {len(ids)}: {len(missing)} missing "
                  f"(e.g. {missing[:3]}), {len(extra)} not in the list (e.g. {extra[:3]})", flush=True)
    return out


def scored_tablets(run: str | Path, runs_dir: Path | str | None = None,
                   only: set[str] | None = None) -> tuple[list[tuple[str, dict, Path]], list[str]]:
    """The tablets of RUN that score_run scores, for a metric that re-scores the run (IDEAS I-284, rule 4):
    ([(pid, prediction dict, gold file)] in pid order, [the pids left out for having no gold]). A tablet without gold
    (fetch_gold None: GOLD/<pid>.nogold) is left out as score_run leaves it out; the caller reports the count
    (say_no_gold). Stops when RUN has no prediction, when a tablet folder has no prediction (the run did not read it:
    a metric over the rest would score part of the set as the whole), when a gold file is missing without a .nogold
    record (fetch_gold), and when no tablet is left to score. runs_dir: default RUNS. only: the tablets to consider
    (a subset chosen by the caller, e.g. a --pids list); the others are not looked at."""
    d = run_dir(run, runs_dir)
    if not has_preds(d):
        raise MissingInputError(reason=f"{d} holds no prediction: no read of {run} on disk (rule 4)", path=str(d))
    unread = [p for p in unread_tablets(d) if only is None or p in only]
    if unread:
        raise MissingInputError(subject=str(d), reason=f"no prediction for {unread[0]}: the run did not read it (rule "
                                                       "4: no silent skip)", path=str(d), ids=tuple(unread))
    keep = [p for p in pred_pids(d) if only is None or p in only]
    raw = preds(d, pids=keep)
    out, no_gold = [], []
    for pid in keep:
        gp = fetch_gold(pid)
        if gp is None:
            no_gold.append(pid)
        else:
            out.append((pid, raw[pid], gp))
    if not out:
        raise MissingInputError(subject=str(run), reason=f"no tablet with a prediction and gold ({len(no_gold)} "
                                                         "without gold)")
    return out, no_gold


def say_no_gold(run: str, no_gold: list[str]) -> None:
    """Print the tablets of RUN that scored_tablets left out for having no gold (nothing when there are none)."""
    if no_gold:
        print(f"{run}: {len(no_gold)} tablets without gold left out, as score_run leaves them out "
              f"(GOLD/<pid>{NO_GOLD_SUFFIX}): {' '.join(no_gold[:10])}{' ...' if len(no_gold) > 10 else ''}",
              flush=True)


def shown_surfaces(run: str, pid: str, runs_dir: Path | None = None, pred: dict | None = None) -> set[str]:
    """The surfaces the reader was given an image of: the prediction's "faces_read" (face_infer.py since 2026-11-24),
    else the run's FACES_DIR crops <pid>_o / <pid>_r, else obverse and reverse (what segment_faces looks for).
    runs_dir: default RUNS; pred: the tablet's prediction already read (else it is read, when there is one)."""
    rd = run_dir(run, runs_dir)
    if pred is None and PS.has(rd, pid):
        pred = PS.pred(rd, pid)
    if pred is not None:
        fr = pred.get("faces_read")
        if fr is not None:
            return set(fr)
    fd = faces_dir(run, runs_dir)
    if fd:
        return {nm for nm in ("obverse", "reverse")
                if any((fd / f"{pid}_{nm[0]}{e}").exists() for e in (".png", ".jpg"))}
    return {"obverse", "reverse"}


def faces_dir(run: str, runs_dir: Path | None = None) -> Path | None:
    """The run's config.json env FACES_DIR as a directory: data/... under the data root (CUNEIFORM_DATA, else this
    checkout's data/), any other relative path under the repository (evalsets.repo_path), never against the working
    directory. Until 2026-11-27 it was the working directory's: scored from a worktree no crop was found and
    recall_readable fell to 0 on 23 runs without an error (IDEAS I-229). None when the run records no FACES_DIR; a
    recorded directory that does not exist stops (rule 4)."""
    from . import ondisk as OD
    cfg = run_dir(run, runs_dir) / "config.json"
    fd = OD.RunConfig.read(cfg).as_dict().get("env", {}).get("FACES_DIR") if cfg.exists() else None
    if not fd:
        return None
    d = repo_path(fd)
    if not d.is_dir():
        raise FileNotFoundError(f"{run}: config.json FACES_DIR {fd!r} resolves to {d}, which does not exist; readable "
                                f"recall needs the face crops the reader was given (CUNEIFORM_DATA names the data root)")
    return d


def readable_recall(run: str, scores: Iterable[S.Score]) -> tuple[int, int]:
    """Pooled (gold, matched) over gold on surfaces the reader was shown. Seals, edges, envelopes and faces with no
    image cannot be read by construction; on OB val they hold ~8% of the gold (§86).
    Gold written as one `@surface a` or `@face a` (cones, barrels, single-sided objects; 18-21% of ob-genres gold)
    has no obverse or reverse: it counts as the obverse when the reader was shown one. Until 2026-11-24 it was left
    out, which made about a fifth of ob-genres gold look unreadable (I-097)."""
    g = m = 0
    for s in scores:
        gv, mv = readable_counts(s, shown_surfaces(run, s.pid))
        g += gv; m += mv
    return g, m


def readable_counts(sc: S.Score, shown: set[str]) -> tuple[int, int]:
    """One tablet's (gold, matched) on the surfaces SHOWN (readable_recall's rule, from its Score's by_surface)."""
    g = m = 0
    bys = dict(sc.by_surface)
    if not ({"obverse", "reverse"} & bys.keys()):
        single = [k for k in bys if k in ("surface", "face")]
        if len(single) == 1:
            bys["obverse"] = bys.pop(single[0])
    for surf, (gv, mv) in bys.items():
        if surf in shown:
            g += gv; m += mv
    return g, m


def line_count_error(gold: A.Text, pred: A.Text) -> int:
    """Sum over main surfaces of |#gold lines - #pred lines| (edges merged into faces
    because editions differ on where edge lines go)."""
    def counts(t: A.Text) -> dict[str, int]:
        c = {"obverse": 0, "reverse": 0}
        for L in t.lines:
            s = L.surface.split()[0]
            if s in ("envelope", "seal"):            # not the tablet's faces (§86 item 11)
                continue
            c["obverse" if s in ("obverse", "bottom") else "reverse"] += L.span   # a range label covers span lines
        return c
    g, p = counts(gold), counts(pred)
    return sum(abs(g[k] - p[k]) for k in g)


def _pooled_calibration(raw: dict, level: str, memo: dict | None = None, gold_parse: str | None = None,
                        fixed: dict[str, Path] | None = None) -> list[tuple[float, float]]:
    """The pooled calibration of the predictions RAW ({pid: prediction}, by pid) at LEVEL; FIXED: a gold version's
    corrected files, read in place of those tablets' gold files (set_gold_files). GOLD_PARSE: the version the gold
    and the predictions are both read under (default atf.GOLD_PARSE, for both)."""
    hits = []
    memo = {} if memo is None else memo
    gold_parse = A.GOLD_PARSE if gold_parse is None else gold_parse
    for pid, pr in raw.items():
        gp = GOLD / f"{pid}.atf"
        if not gp.exists():
            continue
        gold = parsed_gold((fixed or {}).get(pid, gp), pid, gold_parse)
        pred = parsed_prediction(pr, pid, memo, gold_parse)
        g_lines, p_lines = S.ordered(gold), S.ordered(pred)
        for gi, pi, _ in S.align_lines(g_lines, p_lines, level):
            if pi is None:
                continue
            p_signs = [x for x in p_lines[pi].signs if x.reading != "x"]
            matched = set()
            if gi is not None:
                g_signs = [x for x in g_lines[gi].signs if x.status != "omitted" and x.reading != "x"]
                gk = [x.sign if level == "sign" else x.reading for x in g_signs]
                pk = [x.sign if level == "sign" else x.reading for x in p_signs]
                matched = {j for _, j in S.align_signs(gk, [x.visible for x in g_signs], pk)}
            for j, x in enumerate(p_signs):
                hits.append((S.conf_of(x, pid, p_lines[pi].key), j in matched))     # none assumed (I-459)
    return S.calibration(hits)
