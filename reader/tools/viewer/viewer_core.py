"""Data layer of the local run viewer: runs, tablets, scorer-based sign diff (overlays and images: viewer_images.py;
corrections: viewer_edits.py; run B against run A: viewer_compare.py).

Everything here is read-only with respect to `runs/` and the data directory. The only writes go
to the corrections directory (default `<repo>/corrections/<run>/<pid>.json`).

Configuration (environment, read once at import; tests override the module globals):
  CUNEIFORM_DATA         data dir (photos in img/, gold in gold/, models/, ext/); default <repo>/data
  CUNEIFORM_RUNS         runs dir; default <repo>/runs
  CUNEIFORM_CORRECTIONS  corrections dir; default <repo>/corrections
  VIEWER_CACHE           the viewer's caches (default tools/viewer/.cache): the photos fetched from their source
                         when there is no local copy (photosrc.py) among them
"""

from __future__ import annotations

from typing import Any
import json
import os
import re
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cuneiform.paths import repo_files as AR  # noqa: E402
from cuneiform.archiving import keep as KP  # noqa: E402
from cuneiform import atf as A  # noqa: E402
from cuneiform import ondisk as OD  # noqa: E402
from cuneiform import ondisk_files as ODF, predstore as PS  # noqa: E402
from cuneiform import photo_identity as PI  # noqa: E402
from cuneiform.portable import viewer as PORT  # noqa: E402
from cuneiform import provenance as PROV  # noqa: E402
from cuneiform import reading as RD  # noqa: E402
from cuneiform import runwords as RW  # noqa: E402
from cuneiform import signnames as SN  # noqa: E402
from cuneiform.calibration import p_right  # noqa: E402
from cuneiform.paths.data_root import data_dir, is_portable_home  # noqa: E402
from cuneiform import score as S  # noqa: E402
import photosrc as PH  # noqa: E402  (tools/viewer/photosrc.py)
from viewer_drafts import rows_empty, run_role  # noqa: E402  (tools/viewer/viewer_drafts.py)

DATA = data_dir().resolve()
RUNS = Path(os.environ.get("CUNEIFORM_RUNS") or ROOT / "runs").resolve()
CORR = Path(os.environ.get("CUNEIFORM_CORRECTIONS") or ROOT / "corrections").resolve()
# The lite viewer (server.py --lite; IDEAS I-333, I-335): runs, images and gold only, no registry. Its photos follow
# the same rule as the full viewer's (photo_source: local first, the source's photo as the fallback).
LITE: bool = False

SAFE = re.compile(r"^[A-Za-z0-9_.,-]+$")          # comma: eBL museum numbers (BM 1876,1117.2629)
ACTIONS = ("accept", "reject", "edit", "add")


def use_ogsl_from(data: Path) -> None:
    """atf.py looks for the OGSL sign list next to the package; in a worktree point it at DATA.
    Without OGSL, sign identity degrades to READING.upper() and the diff becomes meaningless."""
    j = Path("ogsl") / "ogsl" / "ogsl-sl.json"
    if (data / "ref" / j).exists() and not (A.REF / j).exists():
        A.REF = data / "ref"
        A._osl_index.cache_clear()


use_ogsl_from(DATA)


def safe(name: str) -> str:
    if not name or not SAFE.match(name) or name in (".", ".."):
        raise ValueError(f"bad name {name!r}")
    return name


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8", errors="replace"))


# ------------------------------------------------------------------ runs and tablets

def reader_kind(reader: str) -> str:
    """'line' (CRNN line model), 'face' (FaceCTC), 'detr' (eBL DETR boxes) or 'other' (VLM readers)."""
    r = reader or ""
    if r.startswith("crnn:"):
        return "line"
    if r.startswith("facectc:"):
        return "face"
    if r.startswith("ebl-detr"):
        return "detr"
    return "other"


def run_written(d: Path) -> str | None:
    """When the run was made: config.json "written" (face_infer.py and later scripts), else the modification time
    of its predictions (predstore.written_at: the run's file, or the newest pred.json), as "YYYY-MM-DD HH:MM"
    local time."""
    import time
    try:
        w = OD.RunConfig.read(d / "config.json").as_dict().get("written") if (d / "config.json").exists() else None
    except (OSError, ValueError):
        w = None
    if w:
        return str(w)
    try:
        t = PS.written_at(d)
        return None if t is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
    except (OSError, ValueError):
        return None


def mtime_ns(p: Path) -> int | None:
    try:
        return Path(p).stat().st_mtime_ns
    except OSError:
        return None


def _scan_run(d: Path) -> dict[str, Any] | None:
    """One run's listing entry (None if it has no prediction), plus "_tablets": a hash of its sorted
    tablet names, which says which evaluation set it was run on."""
    import hashlib
    pids = sorted(PS.pids(d))
    if not pids:
        return None
    try:
        reader = PS.head(d, pids[0]).get("reader", "")
    except (OSError, ValueError):
        reader = ""
    summ = {}
    if (d / "summary.json").exists():
        try:
            s = ODF.RunSummary.read(d / "summary.json").as_dict().get("sign", {})
            summ = {k: s.get(k) for k in ("precision", "recall", "f1")}
        except (OSError, ValueError):
            pass
    sig = hashlib.sha1("\n".join(pids).encode()).hexdigest()[:16]
    return {"run": d.name, "n_tablets": len(pids), "reader": reader, "kind": reader_kind(reader),
            "sign": summ, "written": run_written(d), "_tablets": sig}


# run dir -> (key, entry). A cached entry is reused while the run's predictions keep their stamp (predstore.stamp:
# the run's file, or in the old layout its tablets/ dir's mtime and entry count) and summary.json and config.json
# their mtimes. In the old layout a pred.json written into an existing tablet dir is not noticed until one of those
# changes (it changes neither the tablet set nor, normally, the count).
_RUN_SCAN: dict[str, tuple[tuple[Any, ...], dict[str, Any] | None]] = {}
# The server keeps _RUN_SCAN on disk too (IDEAS I-333: the cold scan of ~400 old-layout runs took 6-13 s, the first
# Explorer page's wait), as SCAN_FILE in its cache dir, with the same keys: a restarted viewer rescans only the runs
# whose stamp changed. None (tests, scripts): in memory only.
SCAN_FILE: Path | None = None
_SCAN_LOADED, _SCAN_LOCK = set(), threading.Lock()   # the files read; one scan at a time (list_runs)


def _load_scan() -> None:
    if SCAN_FILE is None or SCAN_FILE in _SCAN_LOADED:
        return
    _SCAN_LOADED.add(SCAN_FILE)
    try:
        saved = json.loads(SCAN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for d, (key, entry) in saved.items():
        _RUN_SCAN.setdefault(d, (_tupled(key), entry))


def _tupled(x):
    return tuple(_tupled(v) for v in x) if isinstance(x, list) else x


def _save_scan(runs_dir: Path) -> None:
    if SCAN_FILE is None:
        return
    keep = {d: [k, e] for d, (k, e) in _RUN_SCAN.items() if Path(d).is_relative_to(runs_dir)}
    SCAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCAN_FILE.with_name(f"{SCAN_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(keep), encoding="utf-8")
    tmp.replace(SCAN_FILE)


def run_prefix(run: str) -> str:
    return run.split(".", 1)[0]


def is_oracle(run: str) -> bool:
    """Settings start with `oracle` (gold line counts as the scale): an upper bound, not a reading."""
    return any(p.startswith("oracle") for p in run.split(".")[1:])


# ------------------------------------------------------------------ evaluation sets (IDEAS I-286)
# The viewer's test-set list is built from the records, not by hand: every frozen set (evalsets.frozen_sets: code, role,
# size, file), its period (benchmark/current_recipe.json "sets", names from "periods") and the reads of record
# (benchmark/reads_of_record.json). Runs are named <set code>.<model>.<settings> (runs/renames_2026-11-23.json).
FROZEN_SETS = None      # tests replace it: a function returning [(code, role, ids, source)]; None = evalsets.frozen_sets
# Sets that are not frozen evaluation lists, each with why: (label, period or None, unseen-line LM key or None, reason).
# A run on a code in neither list is shown as "unregistered set: <code>", never folded into another set.
PROBE_SETS = {
    "iclr34": ("ICLR 2027 source-disjoint renderings (34)", "ur3", None,
               "a benchmark of its own with its own gold and scorer (§49): a read of record, not an evalsets list"),
    "ur3-dev": ("Ur III dev photos (20)", "ur3", "ur3",
                "the recogniser-development photos (Tier C, §19): read many times while developing, never frozen"),
    "ur3-p5": ("Ur III P5 tablets, photos and line art (15-20)", "ur3", "ur3",
               "the early VLM / CRNN probe tablets (§6, §21), read before any set was frozen"),
    "ur3-p5m": ("Ur III P5 matched tablets (15)", "ur3", "ur3",
                "the 15 P5 tablets with both a photo and line art (§6, §9): a subset of ur3-p5"),
    "ur3-ep": ("Ur III error-detection probe (91)", "ur3", "ur3",
               "flag precision of the draft corpus, scored by 4fd99a9e0e:scripts/studies/errprobe_score.py (§30), not a reading set"),
    "ur3-target": ("Ur III untransliterated target pool (no gold)", "ur3", None,
                   "1,736 photos with no gold (the draft corpus, §25): nothing to score"),
    "tierb-akk": ("Tier B Akkadian line art (20)", None, None,
                  "a VLM transfer probe over two periods (8 OB letters, 6 NB letters, 6 NB administrative; §14)"),
    "mem": ("memorisation probe (40)", None, None,
            "VLM recall from metadata only (20 P10 texts + 20 dev tablets, §8): no reading is scored"),
}
# Run-name suffixes of a set code that read the same tablets with another view choice (runs/README.md): nb-ebl-val-seld.*
# is NB val. Any other suffix is a different name, so it is unregistered until it is a set or listed here.
VARIANTS = {"-sel": "views chosen by sign confidence (python -m cuneiform.view_select, IDEAS I-075)",
            "-seld": "views chosen by eBL DETR boxes (VIEW_SCORE=detr, IDEAS I-037)"}
# The unseen-line bucket's LM (relative to the data dir) and the frozen sets it may bucket. These two LMs record no
# exclusions (SignLM has no .excluded), so which sets they leave out is stated here from their builds: signlm_ur3_4g
# was built without test150 (§30, §86), signlm_ob_4g without the evaluation tablets, Tier B among them (§64). Only
# these two: the later LMs are bucketed by no viewer set yet. Probe sets name their LM key in PROBE_SETS.
UNSEEN_LMS = {"ur3": ("derived/signlm_ur3_4g.pkl", ("ur3-t150",)), "ob": ("derived/signlm_ob_4g.pkl", ("ob-tierb",))}
UNREGISTERED = "unregistered set: {}"
_SETS_MEMO: dict[str, Any] = {}


def prefix_code(prefix: str, codes) -> tuple[str | None, str]:
    """(set code, variant) of a run-name prefix: the code itself, or a code plus one of VARIANTS; else (None, "")."""
    if prefix in codes:
        return prefix, ""
    for v in VARIANTS:
        if prefix.endswith(v) and prefix[:-len(v)] in codes:
            return prefix[:-len(v)], v
    return None, ""


SETS_CHECK_S = 2.0


def _sets_key() -> tuple[Any, ...]:
    files = [AR.benchmark_path("reads_of_record.json", ROOT, must_exist=False), AR.benchmark_path("current_recipe.json", ROOT, must_exist=False),
             *sorted(p for p in (ROOT / "benchmark").rglob("*") if p.is_dir()), ROOT / "benchmark"]   # role folders
    return (FROZEN_SETS, os.environ.get("CUNEIFORM_DATA"), *(mtime_ns(p) for p in files))   # the function itself: no id reuse


def eval_sets() -> dict[str, dict[str, Any]]:
    """{code: {code, label, period, period_name, kind (frozen | probe), role, n, lm, source, reason, record}} in display
    order: each period of the recipe (its order) with its frozen sets (evalsets order) then its probe sets, then the
    probe sets of no single period. A frozen set in no recipe period stops (recipe.period_of_set)."""
    # the key stats every benchmark folder (~13 ms): checked at most every SETS_CHECK_S, since a page asks for the set
    # of every run (the runs table: ~700 calls, 9 s before IDEAS I-333)
    if "sets" in _SETS_MEMO and time.time() - _SETS_MEMO.get("checked", 0) < SETS_CHECK_S:
        return _SETS_MEMO["sets"]
    key = _sets_key()
    if _SETS_MEMO.get("key") == key:
        _SETS_MEMO["checked"] = time.time()
        return _SETS_MEMO["sets"]
    from cuneiform import evalsets as E, periods as PER, recipefile as RF, records as RC
    rec, reads = RF.load(ROOT), RC.records(ROOT)
    names = PER.names(tuple(PER.PERIODS))         # a declared period's frozen sets too (I-541 D6: no recipe period yet)
    lm_of = {c: k for k, (_p, cs) in UNSEEN_LMS.items() for c in cs}
    rows: list[dict[str, Any]] = []
    for code, role, ids, src in (FROZEN_SETS or E.frozen_sets)():
        p = RF.period_of_set(rec, code)
        n = len(set(ids))
        rows.append({"code": code, "kind": "frozen", "period": p, "period_name": names[p], "role": role, "n": n,
                     "label": f"{names[p]} {role} set, {n} tablets ({src})", "lm": lm_of.get(code), "source": src,
                     "reason": None})
    for code, (label, p, lm, why) in PROBE_SETS.items():
        rows.append({"code": code, "kind": "probe", "period": p, "period_name": names[p] if p is not None else None,
                     "role": "probe", "n": None, "label": label, "lm": lm, "source": None, "reason": why})
    order = list(rec["sets"])
    rows.sort(key=lambda r: (order.index(r["period"]) if r["period"] in order else len(order), r["kind"] != "frozen"))
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        e = reads.get(r["code"])
        r["record"] = None if e is None else (e.get("status") or e.get("role"))
        out[r["code"]] = r
    _SETS_MEMO.update(key=key, sets=out, checked=time.time())
    return out


def set_of(run: str) -> dict[str, Any]:
    """The evaluation set of a run, from its name: eval_sets()' entry plus "variant", or an unregistered entry."""
    sets = eval_sets()
    code, variant = prefix_code(run_prefix(run), sets)
    if code is None:
        p = run_prefix(run)
        return {"code": p, "kind": "unregistered", "period": None, "period_name": None, "role": None, "n": None,
                "label": UNREGISTERED.format(p), "lm": None, "source": None, "reason": None, "record": None,
                "variant": ""}
    return dict(sets[code], variant=variant)


def record_sets(root: Path | None = None) -> set[str]:
    """The set codes of benchmark/reads_of_record.json (pending first reads too): the sets the viewer shows by default."""
    from cuneiform import records as RC
    return set(RC.records(root or ROOT))


def record_runs(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{run: {"set", "role", "readme"}} of every run benchmark/reads_of_record.json names (records.rows): role headline
    (a README headline row, or a test set's read of record), val (a validation read of record) or comparison (another
    system in the README table on the same set, also_reported); readme: the run has a README headline row. The one
    source of the viewer's record marks and of each set's first run (IDEAS I-351: benchmark/current_sets.json, which
    the viewer starred before, is no longer read)."""
    from cuneiform import records as RC
    out: dict[str, dict[str, Any]] = {}
    for r in RC.rows(root or ROOT):
        role = "comparison" if r["role"] == "also_reported" else "headline" if r["role"] == "headline" else r["set_role"]
        cur = out.get(r["run"])
        if cur is None or (cur["role"] == "comparison" and role != "comparison"):
            out[r["run"]] = {"set": r["set_code"], "role": role, "readme": bool(r.get("readme_row"))}
        elif r.get("readme_row"):
            cur["readme"] = True
    return out


def group_runs(runs: list[dict[str, Any]], records: dict[str, Any] | None = None, shown: set[str] | None = None) -> list[dict[str, Any]]:
    """Group runs by evaluation set and mark the first run of each group (in place; returns `runs`).

    A group is the runs over the identical set of tablets ("_tablets": runs/<run>/tablets/* names), so
    nb-ebl-val.* / nb-ebl-val-sel.* / nb-ebl-val-seld.* (the same 150 fragments, different view
    selection) are one group, while a run over a subset or superset of those tablets is another.
    Runs named `_*` are inputs (or diagnostic reads): they form their own groups and are never first, unless a read of
    record (a `_diag` val read of record is one).
    Adds: "set" (the group's label: its most common name prefix, ties to the shortest), "variant"
    (the run's own prefix when it differs from the label, else ""), "rank" (0 = first), "best" (rank 0, not an input)
    and "record" (records[run]["role"], else None), "readme" (it has a README headline row), "headline" (a headline
    run: the read of record of a README headline row, role headline with readme, what the Results page's headline
    table shows and the run picker lists by default, IDEAS I-368; another system's row, a comparison, is not one),
    "set_record" (the read of record of the group's set code, wherever it is: a `_diag` read is a group of its own).
    Order: the reads of record (records: record_runs) first, comparisons after them, then the highest summary.json
    sign F1 (oracle runs and unscored runs after scored ones, newest first). Without records (None) nothing is
    archived; with them a group is archived unless it holds a read of record or its plain label is a set code of
    shown (record_sets: the reads of record, pending first reads too) or one plus a VARIANTS suffix (IDEAS I-286).
    """
    from collections import Counter
    recs = records or {}
    groups: dict[tuple[bool, str], list[dict[str, Any]]] = {}
    for r in runs:
        groups.setdefault((r["run"].startswith("_"), r.get("_tablets") or r["run"]), []).append(r)
    labels = {}
    for k, g in groups.items():
        c = Counter(run_prefix(r["run"]) for r in g)
        labels[k] = min(c, key=lambda p: (-c[p], len(p), p))
    # two tablet sets under one label (ur3-t150 with 150 and with 140 tablets): the group with the most
    # runs keeps the plain label, the others get their tablet count
    by_label: dict[str, list[tuple[bool, str]]] = {}
    for k in groups:
        by_label.setdefault(labels[k], []).append(k)
    for lab, ks in by_label.items():
        ks.sort(key=lambda k: (-len(groups[k]), -groups[k][0]["n_tablets"]))
        for k in ks[1:]:
            labels[k] = f"{lab} ({groups[k][0]['n_tablets']} tablets)"
    order = {"headline": 0, "val": 0, "comparison": 1}
    set_record = {i["set"]: run for run, i in recs.items() if i["role"] != "comparison"}
    for (inputs, sig), g in groups.items():
        label = labels[(inputs, sig)]
        base = label.split(" (", 1)[0]
        g.sort(key=lambda r: r["run"])                                    # stable sorts: last key wins
        g.sort(key=lambda r: r.get("written") or "", reverse=True)
        g.sort(key=lambda r: (r["sign"].get("f1") is None, is_oracle(r["run"]), -(r["sign"].get("f1") or 0)))
        g.sort(key=lambda r: order.get((recs.get(r["run"]) or {}).get("role"), 2))   # the reads of record first
        has_record = any(r["run"] in recs for r in g)
        code = prefix_code(base, set_record)[0]
        for i, r in enumerate(g):
            p = run_prefix(r["run"])
            rec = recs.get(r["run"])
            r.update(set=label, variant=p.removeprefix(base),
                     rank=i, best=i == 0 and (not inputs or rec is not None),
                     record=rec["role"] if rec else None, readme=bool(rec and rec["readme"]),
                     headline=bool(rec and rec["role"] == "headline" and rec["readme"]),
                     set_record=set_record.get(code) if code is not None else None,
                     archived=records is not None and not has_record
                     and (inputs or prefix_code(label, shown or ())[0] is None))
    return runs


def list_runs(runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every directory with at least one prediction (predstore: either layout), by name, grouped (group_runs)."""
    runs_dir = runs_dir or RUNS
    out = []
    if not runs_dir.exists():
        return out
    # An installed home has no research records or notebook with which to select archived runs.
    portable = LITE and is_portable_home(DATA)
    dirs = AR.current_run_dirs(runs=runs_dir) if portable else KP.scanned_run_dirs(runs=runs_dir)
    # one scan at a time: the server's start-up scan and the first page's /api/runs ran together, each scanning every
    # run and writing _RUN_SCAN while the other's _save_scan iterated it; the page's call now waits for that scan
    with _SCAN_LOCK:
        _load_scan()
        changed = False
        for d in dirs:
            st = PS.stamp(d)        # the old layout: the entry count too (two tablet dirs made in one clock tick)
            if st[0] is None:
                continue
            key = (st, mtime_ns(d / "summary.json"), mtime_ns(d / "config.json"))
            if (hit := _RUN_SCAN.get(str(d))) and hit[0] == key:
                entry = hit[1]
            else:
                entry = _scan_run(d)
                _RUN_SCAN[str(d)] = (key, entry)
                changed = True
            if entry is not None:
                out.append(dict(entry, sign=dict(entry["sign"]), words=(d / "words.json").is_file(),
                                **PORT.run_details(d, installed=portable, home_runs=runs_dir == DATA.parent / "runs"),
                                role=run_role(d)))
        if changed:
            _save_scan(runs_dir)
    group_runs(out, None if portable else record_runs(), None if portable else record_sets())
    for r in out:
        r.pop("_tablets", None)
    return out


def run_dir(run: str, runs_dir: Path | None = None) -> Path:
    """A run's folder by its name under RUNS_DIR (default RUNS, the viewer's runs root), wherever the archive filed it
    (cuneiform.paths.repo_files.run_dir)."""
    return AR.run_dir(safe(run), runs=runs_dir or RUNS)


def runs_readme(runs_dir: Path | None = None) -> Path:
    """The runs index, runs/README.md: kept at the top of the runs root (archive.RUNS_TOP_FILES)."""
    return (runs_dir or RUNS) / "README.md"


def existing_run_dir(run: str) -> Path:
    d = run_dir(run)
    if not ((d / "tablets").is_dir() or (d / PS.PREDS).is_file()):
        raise FileNotFoundError(f"no run {run} in {RUNS}")
    return d


def gold_path(pid: str) -> Path:
    return DATA / "gold" / f"{safe(pid)}.atf"


_RUN_GOLD: dict[str, tuple[tuple[int | None, str], Any]] = {}


def run_gold(d: Path):
    """How run folder D's gold is read (runs.RunGold, IDEAS I-314): the gold parse and revision its summary.json was
    scored under, so the view's scores and diff are the scorer's; a run not yet scored (a read in progress) is shown
    under today's parse (atf.GOLD_PARSE). Kept per run folder until its summary.json or the data root changes."""
    from cuneiform import runs as RU
    sj = d / "summary.json"
    key = (sj.stat().st_mtime_ns if sj.exists() else None, str(DATA))
    hit = _RUN_GOLD.get(str(d))
    if hit is None or hit[0] != key:
        hit = _RUN_GOLD[str(d)] = (key, RU.RunGold(d, gold_dir=DATA / "gold", unscored_parse=A.GOLD_PARSE))
    return hit[1]


def photo_path(pid: str) -> Path:
    """data/img/<pid>.jpg: every evaluation set keeps its photos there (the prepare scripts and build_crops.py stage
    them), so the viewer shows the photo the readers read."""
    return DATA / "img" / f"{safe(pid)}.jpg"


# ------------------------------------------------------------------ the photo: local first, the source as the fallback
# One rule for the full and the lite viewer (photosrc.py, IDEAS I-351): the local photo when it exists, else the
# source's photo fetched once into the viewer's photo cache, else none. The page always loads it from this server.
PhotoUnavailable = PH.PhotoUnavailable


def photo_source(pid: str, local: Path | None = None) -> dict[str, Any] | None:
    """{"kind": "local", "path"} when data/img/<pid>.jpg exists; else {"kind": "remote", "url", "source", "cached"}
    when a URL rule knows the photo (photosrc.remote_source); else None: photosrc.choose in its "local" mode (a
    published page uses its "browser" mode: viewer_images.browser_photo). LOCAL: the caller's own path of the local
    photo in place of data/img/<pid>.jpg, named from a verified record (the release builder's cohort image folder,
    I-544); never searched for."""
    return PH.choose(pid, photo_path(pid) if local is None else local, "local")


def photo_file(pid: str) -> Path:
    """The file to show: the local photo, else the source's photo (fetched now if not cached: PhotoUnavailable says
    why it could not be). FileNotFoundError when there is neither."""
    s = photo_source(pid)
    if s is None:
        raise FileNotFoundError(f"no photo of {pid}: none in data/img and no source rule knows it")
    return Path(s["path"]) if s["kind"] == "local" else PH.fetch(pid, s)


def photo_provenance(pid: str, local: Path | None = None) -> dict[str, Any] | None:
    """Provenance of the photo shown: the local photo's sidecar, else inferred by the registered rules (never a
    network lookup from the viewer); for a fetched photo, the source's URL with the cached file's sha1 and size.
    None without either. LOCAL: as photo_source's."""
    p = photo_path(pid) if local is None else local
    if p.exists():
        return PROV.get(p, network=False)
    s = photo_source(pid, local)
    if s is None:
        return None
    rec = PROV.infer(p, network=False) or {}        # CDLI's page URL and credit, by the id alone
    got = PH.record(pid) or {}
    return {**rec, "source": rec.get("source") or s["source"], "image_url": s["url"], "kind": s["image_kind"],
            "sha1": got.get("sha1"), "width": got.get("width"), "height": got.get("height"),
            "retrieved": got.get("fetched"), "fetched_by_viewer": True}


def shown_photo(pid: str) -> Path | None:
    """The file /img/photo serves for PID (the local photo, else the source's in the viewer's cache), as photo_file
    finds it but never fetching; None when neither is on disk yet."""
    p = photo_path(pid)
    return p if p.is_file() else PH.cached(pid)


def web_url(u) -> str | None:
    """Only http(s) URLs from provenance records reach the page as links."""
    return u if isinstance(u, str) and re.match(r"^https?://", u) else None


def recorded_crops(pred_raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """The run's record of where each face was cut from the photo (face_infer "crops", IDEAS I-333):
    {"photo": [W, H], "frame": "photo", "faces": {surface: [x0, y0, x1, y1]}}, or None (not recorded: FACES_DIR crops,
    routed views, other readers, runs before 2026-11-30)."""
    c = pred_raw.get("crops") if isinstance(pred_raw, dict) else None
    ok = isinstance(c, dict) and c.get("frame") == "photo" and isinstance(c.get("faces"), dict) and c.get("photo")
    return c if ok else None


def crops_on(crops: dict[str, Any], size: list[int]) -> tuple[dict[str, Any] | None, float, str | None]:
    """The recorded crops ({surface: [x, y, w, h]}) in the pixels of the photo shown (SIZE [W, H]), the scale (1.0) and
    a note: a photo of the size the run read gives the boxes as recorded; any other size is another photo, so None and
    the note says so (I-705: nothing is rescaled onto a photo of another size; the same size alone is no proof that it
    is the photo read: viewer_images.overlay asks photo_identity first)."""
    W, H = (int(v) for v in crops["photo"])
    w, h = (int(v) for v in size)
    if (w, h) != (W, H):
        return None, 1.0, (f"The photo shown ({w}×{h}) is not the size of the one the run read ({W}×{H}): its "
                           "crops and sign positions are not drawn.")
    out = {f: [round(x0), round(y0), round(x1 - x0), round(y1 - y0)] for f, (x0, y0, x1, y1) in crops["faces"].items()}
    return out, 1.0, None


def image_info(pid: str, pred_raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the page needs to show and credit the full photo: provenance record, credit line, where it comes from
    (local, or the source's photo fetched by the server: "fetched" says whether it is in the cache yet), the URL to
    load it from (always this server) and the run-vs-shown mismatch warning (photo_identity.mismatch: the photo on disk is
    hashed only for a run whose prediction records the photo it read)."""
    s = photo_source(pid) or {}
    rec = photo_provenance(pid)
    shown = shown_photo(pid) if PI.recorded_hash(pred_raw or {}) is not None else None
    got = PI.file_facts(shown) if shown is not None else None
    return {"provenance": rec, "credit": PROV.credit_line(rec) if rec is not None else "",
            "source": (rec or {}).get("source"), "page_url": web_url((rec or {}).get("page_url")),
            "from": s.get("kind"), "remote_url": s.get("url"), "fetched": s.get("cached"),
            "photo_url": f"/img/photo/{safe(pid)}.jpg",
            "mismatch": PI.mismatch(pred_raw or {}, got)}


def _sign_confs(pred: dict[str, Any]) -> list[float]:
    t = S.load_prediction(pred, A.GOLD_PARSE)   # confidences only: no gold
    return [s.conf for L in t.lines for s in L.signs if s.reading != "x" and s.conf is not None]


# ------------------------------------------------------------------ edition sidecar: words and review flags

_EDITION_CACHE: dict[str, tuple[float | None, dict[str, Any] | None]] = {}
_READING_MODELS: dict[str, object] = {}


def edition(run: str) -> dict[str, Any] | None:
    """runs/<run>/edition.json (cuneiform.edition_sidecar) with its reading model loaded, or None.
    The model file lives in DATA/derived; a sidecar whose model is missing gives flags but no words."""
    f = existing_run_dir(run) / "edition.json"
    mt = f.stat().st_mtime if f.exists() else None
    hit = _EDITION_CACHE.get(run)
    if hit and hit[0] == mt:
        return hit[1]
    ed = None
    if mt is not None:
        ed = read_json(f)
        mp = DATA / "derived" / Path(ed.get("reading_model") or "-").name
        if mp.exists() and mp.name not in _READING_MODELS:
            _READING_MODELS[mp.name] = RD.ReadingModel.load(mp)
        ed["_model"] = _READING_MODELS.get(mp.name)
    _EDITION_CACHE[run] = (mt, ed)
    return ed


_WORDS_CACHE: dict[str, tuple[float | None, dict[str, Any] | None]] = {}


def recorded_words(run: str) -> dict[str, Any] | None:
    """runs/<run>/words.json (python -m cuneiform.word_layer, IDEAS I-293): the words the period's word model of record
    gave each predicted line, recorded with the run; None when the run has none. Preferred over edition.json's backoff
    words: any word model (a BiLSTM tagger too) can write them, and the viewer never loads the model."""
    f = existing_run_dir(run) / "words.json"
    mt = f.stat().st_mtime if f.exists() else None
    hit = _WORDS_CACHE.get(run)
    if hit and hit[0] == mt:
        return hit[1]
    w = RW.words_file(f.parent) if mt is not None else None    # checked (cuneiform.ondisk_reads.RunWords)
    _WORDS_CACHE[run] = (mt, w)
    return w


_WSTATUS: dict[str, tuple[tuple[int | None, ...], dict[str, Any]]] = {}


def words_status(run: str) -> dict[str, Any]:
    """What the viewer says about RUN's words (cuneiform.runwords.status: has words, from which model, the period's
    word model of record, why a run without words cannot get them, the command that adds them), cached per run on the
    mtimes of words.json, config.json and the word models file. A status that cannot be worked out says why (a
    missing recipe, reads of record or word models file) instead of hiding the switch."""
    d = existing_run_dir(run)
    key = (mtime_ns(d / "words.json"), mtime_ns(d / "config.json"), mtime_ns(d / "portable.json"), mtime_ns(RW.path(ROOT)))
    hit = _WSTATUS.get(run)
    if hit and hit[0] == key:
        return hit[1]
    try:
        # Imported folders and unfinished reads have no portable record. Never infer their period
        # from a research set in an installed home, which has no evaluation lists.
        st = (PORT.unrecorded_words(d) if LITE and is_portable_home(DATA) and not (d / "portable.json").is_file()
              else RW.status(d, ROOT))
    except (OSError, ValueError, KeyError) as e:
        st = {"has": (d / "words.json").is_file(), "model": None, "period": None, "how": None, "record_model": None,
              "current": None, "why": f"the words' status cannot be worked out ({e})", "command": RW.command(run, None)}
    _WSTATUS[run] = (key, st)
    return st


def _cal_map(ed: dict[str, Any], pid: str) -> dict[str, Any]:
    c = ed["calibration"]
    return c["maps"][c.get("fold", {}).get(pid, 0)]


def sign_p(ed: dict[str, Any] | None, pid: str, conf: float | None) -> tuple[float | None, bool]:
    """(calibrated P(right), flagged for review) for one sign confidence."""
    if ed is None or conf is None:
        return None, False
    return sign_prob(ed, pid, conf), conf <= _cal_map(ed, pid)["flag_below"]


def sign_prob(ed: dict[str, Any], pid: str, conf: float) -> float:
    """The calibrated P(right) of one sign confidence (ED's calibration map of PID's fold)."""
    m = _cal_map(ed, pid)
    return round(p_right(conf, (m["edges"], m["p"])), 3)


def line_words(ed: dict[str, Any] | None, signs: list[A.Sign]) -> list[dict[str, Any]] | None:
    """Transliteration words for one predicted line: {'w' (C-ATF), 'k' (sign indices), 'parts', 'ok'}, each
    part {'sep', 't', 'tu' (Unicode), 'det', 'k'}. 'ok' is set by the row's word alignment (align_words)."""
    if ed is None or ed.get("_model") is None:
        return None
    out = []
    for w in RD.sign_words(names := [s.sign for s in signs], ed["_model"].predict(names)):
        ps = [{"sep": sep, "t": v, "tu": A.to_unicode(v), "det": det, "k": k} for sep, v, det, k in w["parts"]]
        out.append({**w, "parts": ps, "ok": None})
    return out


def gold_words_of(L: A.Line) -> list[dict[str, Any]]:
    """The gold line's words as its parse reads them (cuneiform.reading.line_words, the words word F1 scores; IDEAS
    I-350): normalised as cuneiform.reading writes them ('n') and written with the parse's marks ('t', 'tu'):
    restored signs in [...], omitted ones in <...>, a damaged sign with '#'. The line as the editor wrote it is the
    row's 'atf'."""
    return [{"t": t, "tu": A.to_unicode(t), "n": n} for t, n in map(RD.written_word, RD.line_words(L))]


def align_words(a: list[str], b: list[str]) -> list[tuple[int | None, int | None]]:
    """Columns for an interlinear display: identical words paired by edit_align; between two anchors the
    leftovers are paired in order and the surplus gets a gap (None) on the other side."""
    cols, i, j = list[tuple[int | None, int | None]](), 0, 0
    for ai, bj in edit_align(a, b) + [(len(a), len(b))]:
        ra, rb = list(range(i, ai)), list(range(j, bj))
        cols += [(ra[t] if t < len(ra) else None, rb[t] if t < len(rb) else None) for t in range(max(len(ra), len(rb)))]
        if ai < len(a) and bj < len(b):
            cols.append((ai, bj))
        i, j = ai + 1, bj + 1
    return cols


_TABLETS_CACHE: dict[str, tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}


def tablet_score(d: Path, pid: str, pred_raw: dict[str, Any], gold=None, cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Tablet PID's sign scores in run folder D: the run's score cache (predstore.read_score: tablet_scores.parquet,
    or the old score_sign.json; CACHE: the run's cache already read, {pid: score}), else computed here from the
    prediction and the gold, as cuneiform.runs.score_run computes them (the cache is derived and not in git; a fresh
    clone has none until the run is scored). None when there is no gold (the row shows has_gold false)."""
    s = cache.get(pid) if cache is not None else PS.read_score(d, "sign", pid)
    if s is not None:
        return s
    if gold is None:
        gp = gold_path(pid)
        if not gp.exists():
            return None
        gold = run_gold(d)(safe(pid), gp)
    pred = run_gold(d).prediction(pred_raw)
    return S.score_dict(S.score(gold, pred, "sign"), True)


def list_tablets(run: str) -> list[dict[str, Any]]:
    """One row per tablet: scores (the run's score cache, or computed from the gold: tablet_score), mean sign confidence,
    gold/photo presence."""
    d = existing_run_dir(run)
    ed = edition(run)
    mt = (PS.stamp(d), mtime_ns(d / PS.SCORES), _EDITION_CACHE[run][0])
    hit = _TABLETS_CACHE.get(run)
    if hit and hit[0] == mt:
        return hit[1]
    rows = []
    cache = PS.read_scores(d, "sign") if (d / PS.SCORES).is_file() else None    # the table, read once
    for pid in PS.pids(d):
        try:
            pred = PS.pred(d, pid)
        except (OSError, ValueError):
            continue
        confs = _sign_confs(pred)
        row = {"pid": pid, "n_lines": len(pred.get("lines", [])), "n_signs": len(confs),
               "mean_conf": round(sum(confs) / len(confs), 3) if confs else None,
               "has_gold": gold_path(pid).exists(),
               "has_photo": photo_source(pid) is not None,
               "f1": None, "precision": None, "recall": None,
               "exp_err": round(sum(1 - sign_prob(ed, pid, c) for c in confs), 1) if ed is not None and confs else None}
        s = tablet_score(d, pid, pred, cache=cache) if row["has_gold"] else None
        if s is not None:
            row.update({k: s.get(k) for k in ("f1", "precision", "recall")})
        rows.append(row)
    _TABLETS_CACHE[run] = (mt, rows)
    return rows


# ------------------------------------------------------------------ sign diff

def classify_pair(gold_signs: list[A.Sign], pred_signs: list[A.Sign]) -> tuple[list[str], list[str]]:
    """Per-sign status for one aligned line pair, using the scorer's own sign alignment.

    gold_signs / pred_signs are atf.Sign lists exactly as score.score() filters them (gold: not
    omitted, not 'x'; pred: not 'x'). Returns (gold_status, pred_status):
      pred: 'match' | 'sub' (unmatched, paired with an unmatched visible gold sign in the same gap
            between matches) | 'ins' (unmatched, no gold counterpart)
      gold: 'match' | 'sub' | 'miss' (visible, unmatched) | 'restored' (restored [..] and unmatched:
            never required by the scorer)
    """
    gs, ps = gold_signs, pred_signs
    g_st = ["miss" if s.visible else "restored" for s in gs]
    p_st = ["ins"] * len(ps)
    if not gs or not ps:
        return g_st, p_st
    m = S.align_signs([x.sign for x in gs], [x.visible for x in gs], [x.sign for x in ps])
    for gi, pi in m:
        g_st[gi] = "match"
        p_st[pi] = "match"
    # between consecutive anchors, pair leftovers in order as substitutions
    anchors = [(-1, -1)] + sorted(m) + [(len(gs), len(ps))]
    for (g0, p0), (g1, p1) in pairwise(anchors):
        gfree = [i for i in range(g0 + 1, g1) if gs[i].visible]
        pfree = list(range(p0 + 1, p1))
        for gi, pi in zip(gfree, pfree, strict=False):   # the unpaired rest keep their initial status
            g_st[gi] = "sub"
            p_st[pi] = "sub"
    return g_st, p_st


def _scored_gold(L: A.Line) -> list[A.Sign]:
    return [s for s in L.signs if s.status != "omitted" and s.reading != "x"]


def _scored_pred(L: A.Line) -> list[A.Sign]:
    return [s for s in L.signs if s.reading != "x"]


def classify_surfaces(g_lines: list[A.Line], p_lines: list[A.Line]) -> tuple[dict[int, str], dict[int, str]]:
    """Line-break-insensitive ("surface sequence") diff, as cuneiform.surface_sequence scores it.

    Per surface, gold signs (not omitted, not 'x') and predicted signs (not 'x') are concatenated in
    line order and aligned once with S.align_signs. Returns ({id(sign): status}, {id(sign): break})
    for every scored sign object of g_lines and p_lines:
      status, pred: 'match' | 'ins';  gold: 'match' | 'miss' (visible) | 'restored' (never required)
      break (only on the later sign of two consecutive matched pairs whose line breaks disagree):
        'missing' = gold breaks a line there and the prediction does not;
        'extra'   = the prediction breaks a line there and gold does not.
    """
    st: dict[int, str] = {}
    brk: dict[int, str] = {}

    def by_surface(lines, pick):
        out: dict[str, list[tuple[A.Sign, int]]] = {}
        for li, L in enumerate(lines):
            out.setdefault(L.surface, []).extend((s, li) for s in pick(L))
        return out

    G, P = by_surface(g_lines, _scored_gold), by_surface(p_lines, _scored_pred)
    for surf in set(G) | set(P):
        gs, ps = G.get(surf, []), P.get(surf, [])
        for s, _ in gs:
            st[id(s)] = "miss" if s.visible else "restored"
        for s, _ in ps:
            st[id(s)] = "ins"
        if not gs or not ps:
            continue
        m = sorted(S.align_signs([s.sign for s, _ in gs], [s.visible for s, _ in gs], [s.sign for s, _ in ps]))
        for gi, pi in m:
            st[id(gs[gi][0])] = st[id(ps[pi][0])] = "match"
        for (ga, pa), (gb, pb) in pairwise(m):
            g_break, p_break = gs[ga][1] != gs[gb][1], ps[pa][1] != ps[pb][1]
            if g_break != p_break:
                kind = "missing" if g_break else "extra"
                brk[id(gs[gb][0])] = brk[id(ps[pb][0])] = kind
    return st, brk


def _sign_dict(s, status: str | None, seq: tuple[dict[int, str], dict[int, str]] | None = None, reading: str | None = None) -> dict[str, Any]:
    """st = line-aligned diff status; sq (+ brk) = surface-sequence status, when gold exists. su: the sign's
    standard (OGSL) name (cuneiform.signnames, IDEAS I-362), the class's main sign where READING (the gold's value,
    or the word model's for a predicted sign) is one OGSL lists under another sign (DIN read hi: HI); None when the
    table has no name for it (the chip shows the label as the reader wrote it; tablet_view lists it)."""
    d = {"r": s.reading, "s": s.sign, "su": SN.name(s.sign, reading),
         "conf": None if s.conf is None else round(s.conf, 3), "st": status, "vis": s.visible}
    if seq is not None:
        st, brk = seq
        d["sq"] = st.get(id(s), status)  # 'x' signs keep 'x'
        if id(s) in brk:
            d["brk"] = brk[id(s)]
    return d


def _signs(side: dict[str, Any] | None) -> list[dict[str, Any]]:
    """A view row side's sign chips (none when the row has no line on that side)."""
    return side["signs"] if side is not None else []


def tablet_view(run: str, pid: str) -> dict[str, Any]:
    """View model for one tablet of one run: prediction lines with per-sign confidence and diff
    status, gold lines, the scorer's line alignment, and the tablet's scores (tablet_score)."""
    d = existing_run_dir(run)
    pred_raw = PS.pred(d, safe(pid))
    pred = run_gold(d).prediction(pred_raw)
    reader = pred_raw.get("reader", "")
    # each line's index in the prediction's lines (corrections refer to it), by the line object
    idx = {id(L): i for i, L in enumerate(pred.lines)}
    p_lines = S.ordered(pred)
    gp = gold_path(pid)
    gold = run_gold(d)(safe(pid), gp) if gp.exists() else None
    g_lines = S.ordered(gold) if gold else []
    seq = classify_surfaces(g_lines, p_lines) if gold else None
    ed, rw = edition(run), recorded_words(run)
    rec_lines = (rw.get("tablets") or {}).get(pid) if rw is not None else None
    has_words = rec_lines is not None or bool(ed and ed.get("_model") is not None)
    display = PORT.word_display(rw, d)

    def pred_line(L, statuses):
        words = (PORT.recorded_line_words(rec_lines, idx[id(L)], L.signs, *display)
                 if rec_lines is not None
                 else line_words(ed, L.signs))
        value = {p["k"]: p["t"] for w in words or [] for p in w["parts"]}      # the word model's value of each sign
        out, k = [], 0
        for i, s in enumerate(L.signs):
            if s.reading == "x":
                out.append(_sign_dict(s, "x", seq))
            else:
                out.append(_sign_dict(s, statuses[k] if statuses else None, seq, value.get(i)))
                k += 1
                p, flag = sign_p(ed, pid, s.conf)
                if p is not None:
                    out[-1].update(p=p, flag=flag)
        return {"idx": idx[id(L)], "surface": L.surface, "label": L.label, "atf": L.raw,
                "conf": None if L.conf is None else round(L.conf, 3), "signs": out, "words": words}

    def gold_line(L, statuses):
        out, k = [], 0
        for s in L.signs:
            if s.status == "omitted" or s.reading == "x":
                out.append(_sign_dict(s, "x", seq, s.reading))
            else:
                out.append(_sign_dict(s, statuses[k] if statuses else None, seq, s.reading))
                k += 1
        return {"surface": L.surface, "label": L.label, "atf": L.raw, "atf_u": A.to_unicode(L.raw), "signs": out,
                "words": gold_words_of(L) if (ed is not None or rec_lines is not None) else None}

    def interlinear(row):
        """Word columns (model word index, gold word index) and each model word's verdict: right when its column
        holds the identical gold word; wrong otherwise (no gold line: every word is extra)."""
        p, g = row["pred"], row["gold"]
        if not p or p["words"] is None:
            return row
        gw = g["words"] if g else []
        # the model's words bare, as the gold words' 'n' are written (values without a sign in brackets, I-535)
        row["cols"] = align_words(bare := ["".join(x["sep"] + ("{%s}" % x["t"] if x["det"] else x["t"]) for x in w["parts"])
                                           for w in p["words"]], [w["n"] for w in gw])
        for mi, gi in row["cols"]:
            if mi is not None:
                p["words"][mi]["ok"] = gi is not None and gw[gi]["n"] == bare[mi]
        return row

    rows = []
    if gold is not None:
        for gi, pi, sim in S.align_lines(g_lines, p_lines, "sign"):
            gl = g_lines[gi] if gi is not None else None
            pl = p_lines[pi] if pi is not None else None
            gs = _scored_gold(gl) if gl else []
            ps = _scored_pred(pl) if pl else []
            g_st, p_st = classify_pair(gs, ps)
            rows.append(interlinear({"sim": round(sim, 3),
                                     "pred": pred_line(pl, p_st) if pl else None,
                                     "gold": gold_line(gl, g_st) if gl else None}))
    else:
        rows = [{"sim": None, "pred": pred_line(L, None), "gold": None} for L in p_lines]

    score = None
    s = tablet_score(d, safe(pid), pred_raw, gold) if gold is not None else None
    if s is not None:
        score = {k: v for k, v in s.items() if k not in ("pairs", "calibration")}
    def count(field):
        c = {"match": 0, "sub": 0, "ins": 0, "miss": 0}
        if field == "sq":
            c.update(brk_missing=0, brk_extra=0)
        for r in rows:
            for side, keys in (("pred", ("match", "sub", "ins")), ("gold", ("miss",))):
                for s in _signs(r[side]):
                    if s.get(field) in keys:
                        c[s[field]] += 1
                    if side == "pred" and field == "sq" and "brk" in s:
                        c["brk_" + s["brk"]] += 1
        return c
    faces_pred = {}
    for L in p_lines:
        faces_pred[L.surface] = faces_pred.get(L.surface, 0) + 1
    return {"run": run, "pid": pid, "reader": reader, "kind": reader_kind(reader),
            "has_gold": gold is not None,
            "has_photo": photo_source(pid) is not None, "rows": rows, "score": score,
            "image": image_info(pid, pred_raw) if photo_source(pid) is not None else None,
            "diff_counts": count("st") if gold is not None else None,
            "diff_counts_seq": count("sq") if gold is not None else None, "lines_per_face": faces_pred,
            "rows_empty": rows_empty(pred_raw),
            "words_status": words_status(run),
            "no_standard_name": {s["s"]: SN.unmapped(s["s"]) for r in rows for side in ("pred", "gold")
                                 for s in _signs(r[side]) if s["su"] is None},
            "edition": None if not (ed is not None or rec_lines is not None) else {
                "period": ed.get("period") if ed is not None else None, "words": has_words,
                "word_model": rw.get("model") if rw is not None and rec_lines is not None else (ed or {}).get("reading_model"),
                **{k: ed["calibration"].get(k) if ed is not None else None
                   for k in ("fitted_on", "budget", "flagged", "errors_caught")}}}


# ------------------------------------------------------------------ edit alignment (words, "changed by")

def edit_align(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Plain edit alignment of two sign sequences; returns the identical pairs (i, j), in order.
    Insert/delete cost 1 and substitute 1.5, so of equally short edit scripts the one with the
    most identical signs wins (S.align_signs, cost 1 for both, would break such ties towards
    substitutions, e.g. A C D / A N C -> two substitutions instead of an insert and a delete)."""
    n, m = len(a), len(b)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = float(i)
    for j in range(1, m + 1):
        D[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (0.0 if a[i - 1] == b[j - 1] else 1.5), D[i - 1][j] + 1, D[i][j - 1] + 1)
    i, j, out = n, m, list[tuple[int, int]]()
    while i and j:
        if a[i - 1] == b[j - 1] and D[i][j] == D[i - 1][j - 1]:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i][j] == D[i - 1][j - 1] + 1.5:
            i -= 1; j -= 1
        elif D[i][j] == D[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]
