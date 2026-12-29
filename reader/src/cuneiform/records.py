"""The read of record of each evaluation set (IDEAS I-223): benchmark/reads_of_record.json, one recorded answer to
"which run is this set's current read?", for comparisons, job gates (BASE_*), studies and the README checks.

Each entry of "sets" is keyed by a set code (evalsets.frozen_sets, or a benchmark of its own such as iclr34):
  run, model, lm, decode, since, finding    the read of record: the run every new comparison on the set starts from
  role                                      headline (a README headline row) | val (the baseline for val work)
  readme_row                                historical test label, shared by the viewer and the benchmark guide
  report                                    order, wrong-tablet F1, and any external benchmark scores
  readme_tablets                            the named tablet subset (cuneiform.ser.SUBSETS) the README row is scored
                                            on, when it is not the whole run (mc-ur3-test: its multi-column tablets)
  headline                                  {run, model, readme_row, ...}: the README headline row's run when it is
                                            not the read of record (it lags: the README is updated after review)
  also_reported                             [{run, model, readme_row, finding}]: other systems in the README table
                                            on the same set (baselines, comparisons)
  pending, open_question, note              what is waiting on a decision, and disagreements found and not settled
  next_version                              {set, since, from, finding}: the set's forward version (evalsets.
                                            FORWARD_OF, IDEAS I-275) and from which read on it is the one read
                                            (next_version(set_code) gives it; the version itself is pending). A
                                            version superseded before its first read names the set read instead: a
                                            later version, or its base set when every tablet it left out returned
                                            (ob-valv2 -> ob-val, IDEAS I-325 v2)
  scored_by                                 a run scored by a scorer of its own (no per-tablet sign scores)
next_version is binding (IDEAS I-325): a set that names one gets no NEW read of record; its newest version
(newest_version: the chain of next_version entries) takes it. New is judged by day, from two dates: the record's
"since" (records() refuses one on or after the version's "since", the freeze: a read made on the freeze day cannot be
told from one made after it) and the day the record's run was read (config.json "written"; superseded_run_problems,
for callers that have the runs: reg.py records and the tests). A record made before the freeze stays: it is the
set's history, the control later reads pair with (under EXCLUDE). record_refusal(set_code) is what a job asks before it
proposes a read of record (the job library's catch-up, test-read and first-read flows), and config_set_code records
"set_superseded" in a read's config.json (face_infer.py and recog_infer.py warn).
A set frozen and not read yet has "status": "pending first read" (PENDING) with run, model, lm and decode null, and
role, since (the freeze), finding: read_of_record stops on it, check_control accepts a control on it only with a
reason, and rows() leaves it out. Record its first adopted read in the usual fields and drop the status.
read_of_record(set_code) raises on an unknown set: there is no default read.
A gold version (corrects_gold, IDEAS I-367: nb-ebl-valv2) is read of record only by a run scored on its corrected
texts (summary.json "gold_set"), and every other set by one scored on the gold files (gold_set_problems, for callers
that have the runs: gold_set_lines, reg.py records).

Also the set code of a run from its tablet ids (infer_set_code): the frozen set whose tablets are exactly the run's,
else the only frozen set that holds all of them; anything else (no set, or two sets that fit) is no code, with the
reason. face_infer.py and recog_infer.py record it in config.json; the registry infers it for older runs."""
from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from cuneiform.errors import CheckFailedError, ConfigError
from cuneiform.paths import repo_files as _BF
from . import ondisk as OD
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Iterable

ROOT = REPO
FILE = PurePosixPath("benchmark/reads_of_record.json")   # its stable name; repo_files finds the file (IDEAS I-287)
ENTRY_FIELDS = ("run", "model", "lm", "decode", "since", "finding", "role")
ROLES = ("headline", "val")
PENDING = "pending first read"
PENDING_FIELDS = ("since", "finding", "role")
NEXT_VERSION_FIELDS = ("set", "since", "from", "finding")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _path(root: Path | str | None) -> Path:
    return _BF.benchmark_path(FILE, root or ROOT, must_exist=False)


def records(root: Path | str | None = None) -> dict[str, dict]:
    """set code -> its entry (as in the file), checked: every entry names every field; a missing file stops."""
    p = _path(root)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the reads of record (IDEAS I-223)")
    sets = OD.ReadsOfRecord.read(p).as_dict()["sets"]          # the fields' types (cuneiform.ondisk); the rules here
    for code, e in sets.items():
        nv = e.get("next_version")
        if nv is not None and (set(nv) != set(NEXT_VERSION_FIELDS) or nv["set"] not in sets):
            raise ValueError(f"{p}: {code} next_version needs exactly {', '.join(NEXT_VERSION_FIELDS)} and a set "
                             f"with an entry of its own (got {nv})")
        if nv is not None and not DATE.match(str(nv["since"])):
            raise ValueError(f"{p}: {code} next_version since {nv['since']!r} is not a date (YYYY-MM-DD)")
        if e.get("status") == PENDING:
            missing = [f for f in PENDING_FIELDS if not e.get(f)]
            filled = [f for f in ("run", "model", "lm", "decode") if e.get(f)]
            if missing or filled:
                raise ValueError(f"{p}: {code} is {PENDING!r}: needs {', '.join(PENDING_FIELDS)} and no run, model, lm "
                                 f"or decode (missing {missing}, filled {filled})")
            continue
        if "status" in e:
            raise ValueError(f"{p}: {code} status {e['status']!r}: the only status is {PENDING!r}")
        missing = [f for f in ENTRY_FIELDS if f not in e]
        if missing:
            raise ValueError(f"{p}: {code} has no {', '.join(missing)}")
        if e["role"] not in ROLES:
            raise ValueError(f"{p}: {code} role {e['role']!r} is not one of {', '.join(ROLES)}")
    bad = superseded_record_problems(sets)
    if bad:
        raise ValueError(f"{p}: a new read of record on a superseded set (IDEAS I-325):\n  " + "\n  ".join(bad))
    return sets


def newest_version(set_code: str, sets: dict) -> str:
    """The set a new read of record of SET_CODE is made on: SET_CODE itself, or the end of its chain of next_version
    entries (ur3-val-readv2 -> ur3-val-readv3; ob-valv2 -> ob-val). A loop stops."""
    seen = [set_code]
    while (sets.get(seen[-1]) or {}).get("next_version"):
        nxt = sets[seen[-1]]["next_version"]["set"]
        if nxt in seen:
            raise ValueError(f"next_version loop: {' -> '.join([*seen, nxt])}")
        seen.append(nxt)
    return seen[-1]


def superseded_record_problems(sets: dict) -> list[str]:
    """One line per read of record on a set that names a next_version and dated ("since") on or after the version's
    freeze (next_version "since"): a new read of record on a superseded set. A pending set has no read: nothing to
    judge."""
    out = []
    for code, e in sets.items():
        nv = e.get("next_version")
        if nv is None or e.get("status") == PENDING:
            continue
        since = str(e.get("since"))
        if not DATE.match(since):
            out.append(f"{code}: since {since!r} is not a date, so it cannot be told from {nv['set']}'s freeze "
                       f"({nv['since']})")
        elif since >= nv["since"]:
            out.append(f"{code}: read of record {e.get('run')} since {since}, on or after {code} was superseded by "
                       f"{nv['set']} ({nv['since']}): record it on {newest_version(code, sets)}")
    return out


def run_written(run: str, runs_dir: Path | str) -> str | None:
    """The day RUN was read: its config.json "written" (YYYY-MM-DD), None when the run or its config.json is not under
    RUNS_DIR or names no date."""
    from cuneiform.paths import repo_files as AR
    f = AR.run_dir(run, runs=runs_dir) / "config.json"
    if not f.is_file():
        return None
    w = OD.RunConfig.read(f).as_dict().get("written")
    return str(w)[:10] if w else None


def superseded_run_problems(written: dict[str, str | None], root: Path | str | None = None) -> tuple[list[str],
                                                                                                     list[str]]:
    """(problems, unchecked) for the runs read of record of superseded sets: a problem when the run was read
    (WRITTEN[run], YYYY-MM-DD or longer) on or after the version's freeze, whatever the record's "since" says;
    unchecked names each such run WRITTEN has no date for (the caller says so: the check is not made for it)."""
    sets = records(root)
    bad, unchecked = [], []
    for code, e in sets.items():
        nv = e.get("next_version")
        if nv is None or e.get("status") == PENDING:
            continue
        w = written.get(e["run"])
        if not w:
            unchecked.append(f"{code}: {e['run']}")
        elif str(w)[:10] >= nv["since"]:
            bad.append(f"{code}: read of record {e['run']} was read {str(w)[:10]}, on or after {code} was superseded "
                       f"by {nv['set']} ({nv['since']}): record it on {newest_version(code, sets)}")
    return bad, unchecked


def corrects_gold(code: str) -> bool:
    """Whether CODE is a gold version (IDEAS I-367): it, or a set it is a forward version of, corrects gold texts in
    its forward-sets file ("gold"; the texts themselves: runs.set_gold)."""
    from . import evalsets as E
    fixed = {c for f in E.FORWARD_SETS for c in json.loads(E.bench(f).read_text(encoding="utf-8")).get("gold", {})}
    return bool(fixed & set(E.forward_chain(code)))


def run_gold_set(run: str, runs_dir: Path | str) -> tuple[bool, str | None]:
    """(scored, gold set): whether RUN has a summary.json under RUNS_DIR, and the gold version it was scored on (its
    "gold_set", IDEAS I-367; None: the gold files)."""
    from cuneiform import ondisk_files as ODF
    from cuneiform.paths import repo_files as AR
    f = AR.run_dir(run, runs=runs_dir) / "summary.json"
    if not f.is_file():
        return False, None
    return True, ODF.RunSummary.read(f).as_dict().get("gold_set")


def gold_set_problems(scored: dict[str, str | None], root: Path | str | None = None) -> tuple[list[str], list[str]]:
    """(problems, unchecked) for the gold the reads of record were scored on (IDEAS I-367): a set that corrects gold
    (corrects_gold: nb-ebl-valv2) needs a read of record scored on its corrected texts (summary.json "gold_set"
    naming it), and a set that corrects none one scored on the gold files. SCORED: {run: its "gold_set"} of the runs
    with a summary.json; a gold version's run of record missing from it is named in unchecked."""
    bad, unchecked = [], []
    for code, e in records(root).items():
        if e.get("status") == PENDING or not e.get("run"):
            continue
        want = code if corrects_gold(code) else None
        if e["run"] not in scored:
            if want:                        # a set on the gold files: a run without a summary has no gold to judge
                unchecked.append(f"{code}: {e['run']}")
            continue
        if scored[e["run"]] != want:
            bad.append(f"{code}: read of record {e['run']} was scored on "
                       f"{scored[e['run']] or 'the gold files'}, the set's gold is {want or 'the gold files'}")
    return bad, unchecked


def gold_set_lines(runs_dir: Path | str, root: Path | str | None = None) -> list[str]:
    """gold_set_problems over the runs of record under RUNS_DIR (their summary.json "gold_set"): a problem stops
    (SystemExit, naming each); the lines returned name the gold versions' runs of record it could not judge (reg.py
    records, beside the next_version check)."""
    scored = {}
    for e in records(root).values():
        has, g = run_gold_set(e["run"], runs_dir) if e.get("run") else (False, None)
        if has:
            scored[e["run"]] = g
    bad, unchecked = gold_set_problems(scored, root)
    if bad:
        raise CheckFailedError(reason="a read of record scored on another set's gold (IDEAS I-367):\n  " + "\n  ".join(bad),
                               check="agreement")
    return [f"gold set: not judged for {', '.join(unchecked)} (no summary.json under {Path(runs_dir).as_posix()})"
            ] if unchecked else []


def record_refusal(set_code: str, root: Path | str | None = None) -> str | None:
    """None when a new read of record may be filed under SET_CODE; else why not, naming the set to record on (the
    newest version). A set with no entry yet has no next_version (its first entry is the job's proposal)."""
    sets = records(root)
    nv = (sets.get(set_code) or {}).get("next_version")
    if nv is None:
        return None
    to = newest_version(set_code, sets)
    from . import evalsets as E
    how = f" (its source run: python -m cuneiform.forward_versions prepare {to})" if to in E.FORWARD_OF else ""
    return (f"{set_code} is superseded by {nv['set']} since {nv['since']} ({nv['finding']}): no new read of record "
            f"on {set_code}; read and record {to} instead{how}")


def read_of_record(set_code: str, root: Path | str | None = None) -> dict:
    """The read of record of SET_CODE: its entry with "set" added. An unknown set raises KeyError (no default)."""
    sets = records(root)
    if set_code not in sets:
        raise KeyError(f"{set_code!r} has no read of record in {FILE.as_posix()} (sets: {', '.join(sorted(sets))})")
    if sets[set_code].get("status") == PENDING:
        raise KeyError(f"{set_code!r} has no read of record yet ({PENDING}, frozen {sets[set_code]['since']}; "
                       f"{FILE.as_posix()})")
    return {"set": set_code, **sets[set_code]}


def pending(set_code: str, root: Path | str | None = None) -> bool:
    """True when SET_CODE is frozen and not read yet (status PENDING); an unknown set raises KeyError."""
    sets = records(root)
    if set_code not in sets:
        raise KeyError(f"{set_code!r} has no read of record in {FILE.as_posix()} (sets: {', '.join(sorted(sets))})")
    return sets[set_code].get("status") == PENDING


def next_version(set_code: str, root: Path | str | None = None) -> dict | None:
    """SET_CODE's "next_version" entry ({set, since, from, finding}: the version its next read of record, or for a test
    its next headline read, is made on), or None. An unknown set raises KeyError."""
    sets = records(root)
    if set_code not in sets:
        raise KeyError(f"{set_code!r} has no entry in {FILE.as_posix()} (sets: {', '.join(sorted(sets))})")
    return sets[set_code].get("next_version")


def refusals(codes: Iterable[str], root: Path | str | None = None) -> list[str]:
    """record_refusal of each of CODES (the sets a job will propose reads of record on), the refused ones only: what a
    job library flow's validate() adds to its problems, so the job stops before any GPU work."""
    return [m for c in dict.fromkeys(codes) if (m := record_refusal(c, root))]


def split_proposals(rec: dict[str, dict], root: Path | str | None = None) -> tuple[dict[str, dict], dict[str, str]]:
    """(kept, refused) of a job's proposed reads_of_record entries {set: entry}: refused {set: why} for a set
    superseded since the job started (its validate() refused it at the start), never proposed."""
    kept, refused = {}, {}
    for code, e in rec.items():
        why = record_refusal(code, root)
        if why:
            refused[code] = why
        else:
            kept[code] = e
    return kept, refused

def rows(root: Path | str | None = None) -> list[dict]:
    """One row per run the file names: role record (the read of record), headline or also_reported."""
    out = []
    for code, e in records(root).items():
        if e.get("status") == PENDING:
            continue
        base = {k: e.get(k) for k in ("model", "lm", "decode", "since", "finding")}
        out.append({"set_code": code, "role": "record", "set_role": e["role"], "run": e["run"], **base,
                    "report": e.get("report"), "readme_row": e.get("readme_row"), "note": _notes(e),
                    "readme_tablets": e.get("readme_tablets")})
        h = e.get("headline")
        if h:
            out.append({"set_code": code, "role": "headline", "set_role": e["role"], "run": h["run"],
                        **{k: h.get(k) for k in ("model", "lm", "decode", "since", "finding")},
                        "report": h.get("report"), "readme_row": h.get("readme_row"), "note": _notes(h),
                        "readme_tablets": h.get("readme_tablets")})
        for a in e.get("also_reported", []):
            out.append({"set_code": code, "role": "also_reported", "set_role": e["role"], "run": a["run"],
                        **{k: a.get(k) for k in ("model", "lm", "decode", "since", "finding")},
                        "report": a.get("report"), "readme_row": a.get("readme_row"), "note": _notes(a),
                        "readme_tablets": a.get("readme_tablets")})
    return out


def report_info(row: dict) -> dict | None:
    """Display metadata shared by the historical comparison and the dashboard."""
    if not row.get("readme_row"):
        return None
    if "index" not in (row.get("report") or {}):
        raise ConfigError(reason=f"{row['run']}: missing historical report metadata")
    info = row["report"]
    return {**info, "label": row["readme_row"], "system": row["model"] + info.get("system_note", "")}


def _notes(e: dict) -> str | None:
    parts = [f"{k}: {e[k]}" for k in ("pending", "open_question", "note", "scored_by") if e.get(k)]
    nv = e.get("next_version")
    if nv:
        parts.append(f"next_version: {nv['set']} from {nv['from']} (frozen {nv['since']}, {nv['finding']})")
    return " | ".join(parts) or None


def runs_of_record(root: Path | str | None = None) -> set[str]:
    """Every run the file names (rows(): each set's read of record, its README headline run, the systems reported
    beside it): the runs a clone must hold (committed_problems)."""
    return {r["run"] for r in rows(root) if r["run"]}


def committed_problems(root: Path | str | None = None) -> list[str]:
    """One line per run of record (runs_of_record) that a clone of ROOT's git would not hold as it is here (IDEAS
    I-444, the rule: every run the file names is committed). Its folder is tracked with its about.json (the run's row in
    the runs index; a `_` name is indexed for this, scripts/docs/build_runs_index.py) and its predictions (preds.parquet,
    or the old layout's tablets/<pid>/pred.json); and no file of its folder is left out that git would keep (a file
    .gitignore does not exclude and git does not track: config.json, summary.json, ser.json, words.json, ...): what
    .gitignore keeps out (score caches, views, crops) is derived and stays local. Until 2026-12-03 eight reads of
    record were local only (F-0177's review): a clone could not see the reads every comparison starts from."""
    import subprocess

    from cuneiform.paths import repo_files as AR
    from . import predstore as PS
    base = Path(root or ROOT)

    def git(*args: str) -> set[str]:
        r = subprocess.run(["git", *args], cwd=base, capture_output=True, text=True, encoding="utf-8", check=True)
        return {ln for ln in r.stdout.splitlines() if ln}
    out = []
    for run in sorted(runs_of_record(base)):
        d = AR.find_run(run, base)
        if d is None:
            out.append(f"{run}: not under runs/ (a read of record must be committed)")
            continue
        rel = d.relative_to(base).as_posix()
        tracked = git("ls-files", "--", rel)
        need = [f"{rel}/about.json"] + ([p.relative_to(base).as_posix() for p in PS.source_files(d)]
                                        if PS.layout(d) else [])
        missing = [f for f in need if f not in tracked]
        if not PS.layout(d):
            missing.append(f"{rel}/preds.parquet (no predictions)")
        loose = sorted(git("ls-files", "--others", "--exclude-standard", "--", rel))
        if missing or loose:
            out.append(f"{run}: " + "; ".join(
                ([f"not committed: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}"] if missing else [])
                + ([(f"files git would keep, not committed: {', '.join(loose[:6])}"
                     f"{f' (+{len(loose) - 6} more)' if len(loose) > 6 else ''}")] if loose else [])))
    return out


def check_control(set_code: str, run: str, why: str = "", root: Path | str | None = None) -> str:
    """A job's hand-set control (BASE_*) must be SET_CODE's read of record, or say why it is a different control
    (WHY non-empty). Returns the line to print; raises SystemExit otherwise."""
    if not run:
        raise ConfigError(subject=str(set_code), reason="no control run given")
    if pending(set_code, root):
        if why:
            return f"{set_code}: no read of record yet ({PENDING}); control {run}: {why}"
        raise ConfigError(subject=str(set_code), reason=f"no read of record yet ({PENDING}, {FILE.as_posix()}): a "
                                                        f"control {run} on it must say why it is the control (or "
                                                        "record the set's first adopted read)")
    rec = read_of_record(set_code, root)["run"]
    if run == rec:
        return f"{set_code}: control {run} is the read of record" + (f" (note given: {why})" if why else "")
    if why:
        return f"{set_code}: control {run} is a different control from the read of record {rec}: {why}"
    raise ConfigError(subject=str(set_code), reason=f"control {run} is not the read of record {rec} "
                                                    f"({FILE.as_posix()}). If {run} is now the read of record, record "
                                                    "it there (with its finding); if it is a different control on "
                                                    "purpose, say why in the job")


def tablet_ids(run_dir: Path) -> list[str]:
    """The tablet ids of a run: its tablet folders and its predictions (predstore.tablet_ids: a new-layout read may
    have no tablets/ folder, IDEAS I-312), a "__vN" view suffix dropped."""
    from . import predstore as PS
    return sorted({re.sub(r"__v\d+$", "", p) for p in PS.tablet_ids(Path(run_dir))})


def infer_set_code(pids: Iterable[str], sets: list[tuple[str, str, list[str], str]] | None = None,
                   source: str | None = None) -> tuple[str | None, str]:
    """(set code, how) of a run reading PIDS: the frozen set with exactly these tablets ("exact"), else the only
    frozen set holding all of them ("subset: N of M"); otherwise (None, why). A forward version (evalsets.FORWARD_OF)
    is read whole, so a run holding part of it and of its base is its base's, as before the version was frozen.
    A gold version (corrects_gold, IDEAS I-367) has its base's tablets: a read of them is the version's only when
    its source run is the version's own, runs/_<version> (SOURCE, the source run's name: python -m cuneiform.forward_versions
    prepare <version>), and its base's otherwise, said so.
    sets: [(code, role, ids, src)] as evalsets.frozen_sets() (the default)."""
    pids = set(pids)
    if not pids:
        return None, "no tablets"
    if sets is None:
        from . import evalsets as E
        sets = E.frozen_sets()
    exact = sorted({c for c, _r, ids, _s in sets if set(ids) == pids})
    if exact:
        return _exact_code(exact, source)
    sup = sorted({(c, len(set(ids))) for c, _r, ids, _s in sets if pids <= set(ids)})
    from . import evalsets as E
    if len(sup) > 1:              # a forward version is read whole: a part of it is a read of its base (IDEAS I-275)
        sup = [x for x in sup if E.FORWARD_OF.get(x[0]) not in {c for c, _n in sup}]
    if len(sup) == 1:
        return sup[0][0], f"subset: {len(pids)} of {sup[0][1]}"
    if sup:
        return None, f"ambiguous: {len(pids)} tablets all in each of {', '.join(c for c, _ in sup)}"
    best = max(((c, len(pids & set(ids))) for c, _r, ids, _s in sets), key=lambda x: x[1], default=(None, 0))
    return None, (f"no frozen set holds all {len(pids)} tablets" +
                  (f" (most in {best[0]}: {best[1]})" if best[1] else ""))


def _exact_code(exact: list[str], source: str | None) -> tuple[str | None, str]:
    """infer_set_code for the frozen sets EXACT whose tablets are exactly the run's: the one set; with several, the
    one runs/SOURCE is the source run of (runs/_<code>), else the base whose other sets are its versions with the same
    tablets (gold versions, IDEAS I-367); otherwise (None, ambiguous)."""
    from . import evalsets as E
    if len(exact) == 1:
        return exact[0], "exact"
    if source and source.startswith("_") and source[1:] in exact:
        return source[1:], f"exact: its source run is {source} (the same tablets as {', '.join(exact)})"
    bases = [c for c in exact if E.FORWARD_OF.get(c) not in exact]
    if len(bases) == 1:        # the rest are versions of it with the same tablets: gold versions
        return bases[0], (f"exact (the same tablets as {', '.join(c for c in exact if c != bases[0])}, read only from "
                          "a source run of its own, runs/_<code>)")
    return None, f"ambiguous: the same tablets as {', '.join(exact)}"


def config_set_code(source_run_dir: Path | str, root: Path | str | None = None, run: str | None = None) -> dict:
    """The fields face_infer.py / recog_infer.py write into config.json: the set code of the tablets they read
    (the source run's tablets), and "set_superseded" when that set names a next_version ({by, since, use}: the read is
    a diagnostic or a paired control, never a new read of record; record_refusal says why). The scripts warn.
    RUN, the read's name: a gold version (corrects_gold, IDEAS I-367) is scored on its corrected gold by the run's
    name (runs.gold_set_of_run), so a read named after one is that version's (its tablets are its base's), and a read
    of a gold version's own source run under another name stops before reading (rule 4)."""
    code, how = read_set_code(tablet_ids(Path(source_run_dir)), Path(source_run_dir).name, run)
    out = {"set_code": code, "set_code_how": how}
    sets = records(root)
    nv = (sets.get(code) or {}).get("next_version") if code else None
    if nv and code:
        out["set_superseded"] = {"by": nv["set"], "since": nv["since"], "use": newest_version(code, sets)}
    return out


def read_set_code(pids: Iterable[str], source: str | None, run: str | None,
                  sets: list[tuple] | None = None) -> tuple[str | None, str]:
    """(set code, how) of a read named RUN of the tablets PIDS of the source run named SOURCE: infer_set_code given
    the source run, then the read's name (a read named after a gold version is that version's: config_set_code). The
    one rule for the set a read reads: config_set_code's set_code and edges.read_period's period_how (2026-12-02,
    I-401: read_period inferred from the tablets alone and named a read of nb-ebl-valv2 "set nb-ebl-val").
    sets: as evalsets.frozen_sets() (the default)."""
    code, how = infer_set_code(pids, sets, source)
    return _gold_version_named(code, how, run, sets)


def _gold_version_named(code: str | None, how: str, run: str | None,
                        sets: list[tuple] | None = None) -> tuple[str | None, str]:
    """config_set_code's (code, how) given the read's name RUN (see there). sets: as evalsets.frozen_sets()."""
    from . import evalsets as E
    fs = E.frozen_set_of_run(run) if run else None
    named = fs[0] if fs and corrects_gold(fs[0]) else None
    ids_of = {c: set(ids) for c, _r, ids, _s in (E.frozen_sets() if sets is None else sets)}
    if named and code and named != code and ids_of[named] == ids_of.get(code):
        return named, f"{how}; named {named}, a gold version of these tablets (runs.gold_set_of_run)"
    if code and corrects_gold(code) and named != code:
        raise ConfigError(subject=str(run), reason=f"reads {code}, a gold version (IDEAS I-367), whose gold the scorer "
                                                   f"finds by the run's name: name the read {code}.<model>.<decode> (rule 4)",
                          ids=(code,))
    return code, how


def superseded_warning(cfg: dict) -> str | None:
    """The line a read prints when config_set_code found its set superseded (None otherwise)."""
    s = cfg.get("set_superseded")
    if not s:
        return None
    return (f"WARNING: {cfg['set_code']} is superseded by {s['by']} since {s['since']} (benchmark/reads_of_record.json "
            f"next_version, IDEAS I-325): this read can be a diagnostic or a paired control, never a new read of "
            f"record; the set's next read of record is made on {s['use']}")


def held_by_run(runs_dir: Path | str | None = None) -> dict[str, tuple[Path, frozenset[str]]]:
    """{run name: (its folder, the tablets it holds a prediction for)} for every run under the runs root, of any name,
    wherever it is filed (a versioned id P123__v2 counts as P123)."""
    from cuneiform.paths import repo_files as AR
    from . import predstore as PS
    out = {}
    for d in AR.live_run_dirs(runs=runs_dir):
        p = PS.pids(d)
        if p:
            out[d.name] = (d, frozenset(re.sub(r"__v\d+$", "", x) for x in p))
    return out


def runs_holding(ids: Iterable[str], runs_dir: Path | str | None = None) -> dict[str, int]:
    """{run: how many of IDS it holds a prediction for}, over every run of any name: a set builder draws a new set from
    tablets no run has read, so that no choice was ever made on them."""
    want = set(ids)
    return {r: n for r, (_d, p) in held_by_run(runs_dir).items() if (n := len(p & want))}
