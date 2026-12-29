"""The runs table of the Results page (#results; was the Runs overview): one row per run with predictions (cuneiform.predstore; `_*` input dirs skipped) with
reader, test set, tablet count, line-aligned P/R/F1 (summary.json), and metrics computed by
the library the evaluation commands use (nothing re-implemented):

  cuneiform.surface_sequence  run_scores()  -> reading F1 (surface sequence), line-break F1,
                                            mismatched (wrong-tablet) control F1 (cuneiform.surface_sequence's)
  cuneiform.formula_buckets   bucket_agg()  -> unseen-line F1 (formula bucket 0) and its
                                            mismatched control, with the test set's LM line table (cuneiform.formula_buckets')

plus status / FINDINGS / notes parsed from runs/README.md.

Computed metrics are cached per run in tools/viewer/.cache/overview.json (gitignored), keyed by the
names, sizes and mtimes of the run's prediction files (and the data dir and METRICS_VERSION). Stale or
missing runs are computed in a child process, so the server never holds the sign LMs (~300 MB each).

  uv run python tools/viewer/overview.py [RUN ...]       # refresh the cache, print a table
"""

from __future__ import annotations

from typing import Any
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import viewer_core as V  # noqa: E402

from cuneiform import ondisk_files as ODF  # noqa: E402

METRICS_VERSION = 1
CACHE = Path(os.environ.get("VIEWER_CACHE") or HERE / ".cache") / "overview.json"
LMS = {k: path for k, (path, _sets) in V.UNSEEN_LMS.items()}  # unseen-line LMs, relative to the data dir


def test_set(run: str) -> dict[str, Any]:
    """The evaluation set of a run (viewer_core.set_of: frozen sets, probe sets, else "unregistered set: <code>"):
    key (the set code), label, lm (the unseen-line LM key or None), period, period_name, kind, role, variant."""
    s = V.set_of(run)
    return {"key": s["code"], "label": s["label"], "lm": s["lm"], "period": s["period"],
            "period_name": s["period_name"], "kind": s["kind"], "role": s["role"], "variant": s["variant"]}


def set_list() -> list[dict[str, Any]]:
    """The page's set order and labels: viewer_core.eval_sets() in order, each with its LM's path."""
    return [dict(r, lm_path=LMS.get(r["lm"])) for r in V.eval_sets().values()]


# ------------------------------------------------------------------ runs/README.md

def _cell(s: str) -> str:
    return re.sub(r"\*\*|`", "", s).strip()


def parse_readme(path: Path | None = None) -> dict[str, Any]:
    """{run: {what, findings, status, metric, notes}} from the index tables of runs/README.md."""
    p = path or V.runs_readme()
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([^`|]+)`\s*\|(.*)\|\s*$", line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) != 5:  # the local-only table has a different shape
            continue
        what, findings, status, metric, notes = cells
        out[m.group(1)] = {"what": _cell(what), "findings": _cell(findings), "status": _cell(status),
                           "metric": _cell(metric), "notes": _cell(notes)}
    return out


def compute_run(run: str, runs_dir: Path, data_dir: Path, lm_lines: dict[str, Any] | None) -> dict[str, Any]:
    """Metrics of one run from surface_sequence.run_scores and formula_buckets.bucket_agg (unrounded)."""
    from cuneiform import formula_buckets as bf, surface_sequence as fss
    gold = data_dir / "gold"
    # a scored run's gold is read as it was scored (runs.RunGold, IDEAS I-314); a read not yet scored under today's parse
    from cuneiform import atf as A
    now = A.GOLD_PARSE
    ids, real, mis = fss.run_scores(run, runs_dir, gold, unscored_parse=now)
    out = {"n_gold": len(ids)}
    if not ids:
        return out
    out.update(seq_p=real[0], seq_r=real[1], seq_f1=real[2], brk_p=real[3], brk_r=real[4], brk_f1=real[5],
               mis_f1=mis[2], mis_p=mis[0], mis_r=mis[1])
    if lm_lines is not None:
        _, agg = bf.bucket_agg(run, lm_lines, False, runs_dir, gold, now)
        _, agg_m = bf.bucket_agg(run, lm_lines, True, runs_dir, gold, now)
        tot = sum(a[4] for a in agg)
        P, R, F = bf.prf(agg[0])
        out.update(unseen_p=P, unseen_r=R, unseen_f1=F, unseen_lines=agg[0][4],
                   unseen_share=agg[0][4] / max(1, tot), unseen_mis_f1=bf.prf(agg_m[0])[2])
    return out


def compute_runs(runs: list[str], runs_dir: Path, data_dir: Path) -> dict[str, Any]:
    """{run: metrics}; each LM is loaded once, for the runs that need it, then dropped."""
    from cuneiform.reader import decode as D
    V.use_ogsl_from(data_dir)
    res = {}
    by_lm: dict[str, Any] = {}
    for r in runs:
        by_lm.setdefault(test_set(r)["lm"], []).append(r)
    for lm_key, rs in by_lm.items():
        lines = None
        lm_path = data_dir / LMS[lm_key] if lm_key else None
        if lm_path is not None and lm_path.exists():
            lines = D.SignLM.load(str(lm_path)).lines
        for r in rs:
            t = time.time()
            try:
                m = compute_run(r, runs_dir, data_dir, lines)
            except Exception as e:  # noqa: BLE001  (one broken run must not hide the others)
                m = {"error": f"{type(e).__name__}: {e}"}
            res[r] = {**m, "lm": LMS[lm_key] if lines is not None else None, "seconds": round(time.time() - t, 2)}
        del lines
    return res


# ------------------------------------------------------------------ cache

def run_key(run_dir: Path, data_dir: Path) -> str:
    """Hash of the run's prediction files (name, size, mtime: predstore.source_files, the run's preds.parquet or its
    pred.json files), the data dir, the LM it is bucketed with and METRICS_VERSION."""
    h = hashlib.sha1(f"v{METRICS_VERSION}|{data_dir}|{test_set(run_dir.name)['lm']}".encode())
    for p in V.PS.source_files(run_dir):
        try:
            st = p.stat()
        except OSError:
            continue
        name = p.parent.name if p.name == V.PS.OLD else p.name
        h.update(f"|{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


_KEY_MEMO: dict[tuple[str, str], tuple[tuple[Any, ...], float, str]] = {}
KEY_TTL_S = 120      # run_key stats every prediction file (~2.7 s for ~200 old-layout runs); reuse it briefly


def _run_key_memo(run_dir: Path, data_dir: Path) -> str:
    """run_key, reused for KEY_TTL_S seconds while the run's scan (predstore.stamp: the run's predictions file, or the
    old layout's tablets mtime and count; summary and config mtimes) is unchanged; after that it is recomputed, so an
    old-layout pred.json rewritten in place is seen within 2 min (at once with "recompute", refresh=1, which bypasses
    this)."""
    try:
        scan = (V.PS.stamp(run_dir),
                *((p.stat().st_mtime_ns if p.exists() else None) for p in (run_dir / "summary.json", run_dir / "config.json")))
    except OSError:
        return run_key(run_dir, data_dir)
    hit = _KEY_MEMO.get((str(run_dir), str(data_dir)))
    if hit and hit[0] == scan and time.time() - hit[1] < KEY_TTL_S:
        return hit[2]
    k = run_key(run_dir, data_dir)
    _KEY_MEMO[(str(run_dir), str(data_dir))] = (scan, time.time(), k)
    return k


def _scan(run_dir: Path) -> list[Any] | None:
    """The run's cheap stamp (predstore.stamp; summary.json and config.json mtimes), kept in its cache entry: the rows
    the page does not show yet are fresh when it is unchanged, so their prediction files are not all statted
    (IDEAS I-333: 175k stats, 12 s, for the ~320 hidden runs on every load)."""
    try:
        return [list(V.PS.stamp(run_dir)), *((p.stat().st_mtime_ns if p.exists() else None)
                                             for p in (run_dir / "summary.json", run_dir / "config.json"))]
    except OSError:
        return None


def _load_cache(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _compute_in_child(runs: list[str], runs_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Run compute_runs in a child process (keeps the LMs out of the server's memory)."""
    fd, out = tempfile.mkstemp(suffix=".json", prefix="overview_")
    os.close(fd)
    try:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--compute", "--runs-dir", str(runs_dir),
               "--data", str(data_dir), "--out", out, *runs]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", CUNEIFORM_DATA=str(data_dir))
        subprocess.run(cmd, check=True, env=env, cwd=str(ROOT), timeout=1800)
        return json.loads(Path(out).read_text(encoding="utf-8"))
    finally:
        with contextlib.suppress(OSError):
            Path(out).unlink()


_LOCK = threading.Lock()


def overview(runs_dir: Path | None = None, data_dir: Path | None = None, cache_path: Path | None = None,
             refresh: bool = False, child: bool = True, best_only: bool = False, also: set[str] | None = None) -> dict[str, Any]:
    """Rows for the overview page. Fresh cache entries are reused; the rest are computed (in a
    child process unless child=False) and written back. best_only: compute only the best run of each
    evaluation set (viewer_core.group_runs); the other stale runs come back with "pending": True and no
    metrics, so a cold page shows the ~20 best runs in seconds rather than all ~190 in minutes. also: run names to
    compute as well (the rows the page shows), so opening one set does not compute every pending run."""
    runs_dir, data_dir, cache_path = runs_dir or V.RUNS, data_dir or V.DATA, cache_path or CACHE
    t0 = time.time()
    runs = [r for r in V.list_runs(runs_dir) if not r["run"].startswith("_")]
    readme = parse_readme(V.runs_readme(runs_dir))
    with _LOCK:
        cache = _load_cache(cache_path)
        # the rows to compute now if stale: each set's current run (best_only), the rows asked for, else all. Their
        # key stats every prediction file; the other rows are fresh when their cheap stamp is unchanged (_scan)
        want = {r["run"] for r in runs if refresh or not best_only or (r.get("best") and not r.get("archived"))
                or r["run"] in (also or ())}
        keys = {n: (run_key if refresh else _run_key_memo)(V.run_dir(n, runs_dir), data_dir) for n in want}
        scans = {r["run"]: _scan(V.run_dir(r["run"], runs_dir)) for r in runs}
        stale = [r["run"] for r in runs if r["run"] in want and (refresh or cache.get(r["run"], {}).get("key") != keys[r["run"]])]
        pending = {r["run"] for r in runs if r["run"] not in want
                   and (scans[r["run"]] is None or cache.get(r["run"], {}).get("scan") != scans[r["run"]])}
        dirty = False
        for n in want:                        # a fresh row computed before its stamp was kept: keep it now
            if n not in stale and n in cache and cache[n].get("scan") != scans[n]:
                cache[n]["scan"], dirty = scans[n], True
        if stale:
            got = (_compute_in_child if child else compute_runs)(stale, runs_dir, data_dir)
            for r in stale:
                cache[r] = {"key": keys[r], "scan": scans[r], "metrics": got.get(r, {"error": "not computed"}),
                            "computed": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if stale or dirty:
            _save_cache(cache_path, cache)
    rows = []
    for r in runs:
        name = r["run"]
        summ = {}
        sp = V.run_dir(name, runs_dir) / "summary.json"
        if sp.exists():
            with contextlib.suppress(OSError, ValueError):
                summ = ODF.RunSummary.read(sp).as_dict().get("sign", {})
        m = {} if name in pending else cache.get(name, {}).get("metrics", {})
        ts = test_set(name)
        rows.append({"run": name, "reader": r["reader"], "kind": r["kind"], "test_set": ts["key"],
                     "period": ts["period"], "period_name": ts["period_name"], "set_kind": ts["kind"],
                     # evaluation-set group, its first run and the read-of-record marks (viewer_core.group_runs)
                     **{k: r.get(k) for k in ("set", "variant", "rank", "best", "archived", "record", "readme", "set_record")},
                     "test_set_label": ts["label"], "n_tablets": r["n_tablets"], "written": r.get("written"),
                     "n_gold": m.get("n_gold"),
                     "n_scored": summ.get("n_tablets"),
                     "p": summ.get("precision"), "r": summ.get("recall"), "f1": summ.get("f1"),
                     # unrounded, so they format exactly as the CLIs print them
                     **{k: m.get(k) for k in ("seq_p", "seq_r", "seq_f1", "brk_p", "brk_r", "brk_f1",
                                                  "mis_f1", "unseen_p", "unseen_r", "unseen_f1",
                                                  "unseen_share", "unseen_mis_f1")},
                     "unseen_lines": m.get("unseen_lines"), "lm": m.get("lm"), "error": m.get("error"),
                     **{k: (readme.get(name) or {}).get(k) for k in ("status", "findings", "what", "notes")},
                     "in_readme": name in readme, "pending": name in pending,
                     "words": (V.run_dir(name, runs_dir) / "words.json").is_file()})
    return {"rows": rows, "computed": stale, "pending": len(pending), "seconds": round(time.time() - t0, 2),
            "cache": str(cache_path), "test_sets": set_list()}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="runs overview metrics (cached)")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--compute", action="store_true", help="internal: compute RUNS and write --out")
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    runs_dir, data_dir = (a.runs_dir or V.RUNS).resolve(), (a.data or V.DATA).resolve()
    if a.compute:
        res = compute_runs(a.runs, runs_dir, data_dir)
        a.out.write_text(json.dumps(res), encoding="utf-8")
        return
    o = overview(runs_dir, data_dir, refresh=a.refresh)
    f = lambda v: "-" if v is None else f"{v:.3f}".replace("0.", ".", 1)  # noqa: E731
    print(f"{'run':28s} {'set':8s} {'n':>4s} {'F1':>5s} {'seq':>5s} {'brk':>5s} {'mis':>5s} {'unseen':>6s}  status")
    for r in o["rows"]:
        if a.runs and r["run"] not in a.runs:
            continue
        print(f"{r['run']:28s} {r['test_set']:8s} {r['n_tablets']:4d} {f(r['f1']):>5s} {f(r['seq_f1']):>5s} "
              f"{f(r['brk_f1']):>5s} {f(r['mis_f1']):>5s} {f(r['unseen_f1']):>6s}  {r['status'] or ''}")
    print(f"computed {len(o['computed'])} run(s) in {o['seconds']} s; cache {o['cache']}")


if __name__ == "__main__":
    main()
