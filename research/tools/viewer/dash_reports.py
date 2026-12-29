"""The dashboards' reports (split from dash.py, I-417): the reads of record (headlines, #results), the queue (#work),
ideas (#ideas) and findings (#findings); dash.STORE and dash.ROOT are read at call time (tests override them
there)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import json
import re
import subprocess
import sys
import time

if TYPE_CHECKING:
    from pathlib import Path


import viewer_core as V

from cuneiform.paths import repo_files as AR
from cuneiform import ondisk_reads as ORD

import dash as D
import dash_tablets as DT


# ---- headlines -----------------------------------------------------------------------------------------------------------
def _on_path(d: Path) -> None:
    """Folder D on sys.path, once: the server calls the pages that need it on every request, and an insert each
    time grew sys.path without end (I-523)."""
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


def bootstrap_ci(rows: list[tuple[int, int, int, int]], n: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    """95% tablet-bootstrap interval of pooled sign F1 from (pred, matched_pred, gold_visible, matched_visible) rows."""
    import numpy as np
    if len(rows) < 2:
        return None
    a = np.array(rows, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    s = a[idx].sum(axis=1)
    p = np.divide(s[:, 1], s[:, 0], out=np.zeros(n), where=s[:, 0] > 0)
    r = np.divide(s[:, 3], s[:, 2], out=np.zeros(n), where=s[:, 2] > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(n), where=(p + r) > 0)
    lo, hi = np.percentile(f, [2.5, 97.5])
    return float(lo), float(hi)


def records_history(root: Path = D.ROOT) -> list[dict[str, Any]]:
    """Each commit of benchmark/reads_of_record.json at `root` (git log --follow: the file keeps its history when it
    moves to its role folder, IDEAS I-287), oldest first: date, commit, set -> run."""
    rel = AR.benchmark_rel("reads_of_record.json", root)
    try:
        log = subprocess.run(["git", "-C", str(root), "log", "--follow", "--name-only", "--format=C %H %cI", "--", rel],
                             capture_output=True, text=True, timeout=30, check=True).stdout.split("\n")
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"git log of {rel} at {root} failed: {e}") from None
    commits: list[list[str]] = []              # [hash, date, the file's path at that commit]
    for ln in (x.strip() for x in log):
        if ln.startswith("C "):
            commits.append([*ln[2:].split(" ", 1), rel])
        elif ln and commits:
            commits[-1][2] = ln
    out = []
    for h, when, at in reversed(commits):
        try:
            txt = subprocess.run(["git", "-C", str(root), "show", f"{h}:{at}"],
                                 capture_output=True, text=True, timeout=30, check=True, encoding="utf-8").stdout
            sets = json.loads(txt).get("sets", {})
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        out.append({"commit": h[:10], "date": when[:16].replace("T", " "),
                    "runs": {k: v.get("run") for k, v in sets.items()}})
    return out


_HIST: dict[str, Any] = {}
_README: dict[str, Any] = {}


def _readme_subset(r: dict[str, Any]) -> dict[str, Any] | None:
    """A read whose README row is scored on a named subset of its tablets (records "readme_tablets", as
    cuneiform.build_readme_scores reads it): {"pids", "m": the runs-table fields from runs/<run>/ser.json's
    subset}, so the Results page shows the README's numbers; None for a whole-run row. A subset the ser.json lacks
    gives {"pids": set(), "m": no numbers, "error": why}: the row says so (rule 4: never the whole run's numbers under
    the subset's label), and the rest of the page is drawn."""
    name = r.get("readme_tablets")
    if not name:
        return None
    f = V.run_dir(r["run"]) / "ser.json"
    sub = (ORD.RunSer.read(f).as_dict().get("subsets") or {}).get(name) if f.is_file() else None
    if sub is None:
        return {"pids": set(), "m": dict.fromkeys(("sign_p", "sign_r", "sign_f1", "n_tablets", "ser", "ser_lo", "ser_hi",
                                                  "ser_control", "cer", "cer_lo", "cer_hi", "cer_control")),
                "error": f"its README row is scored on {name}, which {f.name} does not hold: "
                         "uv run python -m cuneiform.ser_records --records"}
    sg, se, ce = sub["sign"], sub["ser"], sub.get("cer") or {}
    m = {"sign_p": sg["p"], "sign_r": sg["r"], "sign_f1": sg["f1"], "n_tablets": se["tablets"],
         "ser": se["rate"], "ser_lo": se["ci"][0], "ser_hi": se["ci"][1], "ser_control": se["control"],
         "cer": ce.get("rate"), "cer_lo": (ce.get("ci") or [None, None])[0], "cer_hi": (ce.get("ci") or [None, None])[1],
         "cer_control": ce.get("control")}
    return {"pids": set(se["per_tablet"]), "m": m}


def readme_headline_rows(root: Path = D.ROOT) -> tuple[dict[tuple[str, str], dict[str, Any]], str | None]:
    """{(set code, run): {"index", "label", "system", "cells"}} of README.md's headline table, each row matched to its
    read of record as cuneiform.build_readme_scores matches them (records.rows' readme_row), with the row's
    cells by column header and plain labels (no Markdown); and an error when the table and the records disagree
    (the page says so). Cached on README.md's and the records file's mtimes."""
    from cuneiform import records as RC
    f, rf = root / "README.md", AR.benchmark_path("reads_of_record.json", root, must_exist=False)
    key = (V.mtime_ns(f), V.mtime_ns(rf), str(root))
    if _README.get("key") == key:
        return _README["rows"], _README["error"]
    from cuneiform import build_readme_scores as BRS

    def plain(t: str) -> str:
        return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t).replace("**", "").replace("`", "").replace("*", "").strip()
    out, err = {}, None
    try:
        lines = f.read_text(encoding="utf-8").split("\n")
        h, e = BRS.table_bounds(lines)
        head = [c.strip() for c in BRS.cells(lines[h])]
        entries = RC.rows(root)
        for i in range(h + 2, e):
            x = BRS.row_record(lines[i], entries)
            cs = dict(zip(head, (plain(c) for c in BRS.cells(lines[i])), strict=True))
            out[(x["set_code"], x["run"])] = {"index": i - h - 2, "label": cs.get("test set"),
                                              "system": cs.get("system"), "cells": cs}
    except (OSError, StopIteration, SystemExit, ValueError) as ex:
        out, err = {}, f"README.md's headline table could not be matched to the reads of record: {ex}"
    _README.update(key=key, rows=out, error=err)
    return out, err


def _records_history_cached() -> list[dict[str, Any]]:
    """records_history of D.ROOT, kept until its HEAD moves (an unreadable history: [] and the error in _HIST)."""
    try:
        head = subprocess.run(["git", "-C", str(D.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    if _HIST.get("head") != head or "hist" not in _HIST:
        try:
            _HIST.update(head=head, hist=records_history(D.ROOT), error=None)
        except ValueError as e:
            _HIST.update(head=head, hist=[], error=str(e))
    return _HIST["hist"]


def _record_changes(reg, hist: list[dict[str, Any]], set_code: str) -> list[dict[str, Any]]:
    """Each change of the set's read of record in the history (date, commit, run), with that run's sign F1."""
    changes, prev = [], None
    for h in hist:
        run = h["runs"].get(set_code)
        if run != prev:
            changes.append({"date": h["date"], "commit": h["commit"], "run": run})
            prev = run
    hist_runs = sorted({c["run"] for c in changes if c["run"]})
    f1s = dict(reg.rows("SELECT run, sign_f1 FROM runs WHERE run IN (SELECT unnest(?))", [hist_runs])) if hist_runs else {}
    for c in changes:
        c["f1"] = DT.clean(f1s.get(c["run"]))
    return changes


def headlines() -> dict[str, Any]:
    """Each set's read of record: run, model, P / R / F1 (runs), a tablet-bootstrap CI computed from the scores table,
    the run's about.json (metric as written, notes: the recorded comparison CIs), its recipe status (record_recipe),
    and the history of the set's read of record (git log of the reads file)."""
    from cuneiform import records as RC
    reg = D.STORE.need(*D.HEADLINES)
    rows = RC.rows()
    runs = [r["run"] for r in rows]
    rd = {r["run"]: r for r in DT.records(reg.df("SELECT run, sign_p, sign_r, sign_f1, n_tablets, kind, set_code, written, "
                                               "ser, ser_lo, ser_hi, ser_control, cer, cer_lo, cer_hi, cer_control "
                                               "FROM runs WHERE run IN (SELECT unnest(?))", [runs]))}
    sc = reg.df("SELECT run, pid, pred_signs, matched_pred, gold_visible, matched_visible FROM record_scores "
                "WHERE kind IN ('run', 'diag') AND run IN (SELECT unnest(?))", [runs])
    unscored = {r: why for r, (_k, why) in reg.score_errors.items()}    # record runs that could not be read: said
    rstat = {r["set_code"]: r for r in DT.records(reg.df("SELECT * FROM record_recipe"))}
    by_run = {k: [tuple(x) for x in g[["pid", "pred_signs", "matched_pred", "gold_visible", "matched_visible"]].itertuples(
        index=False)] for k, g in sc.groupby("run")}
    hist = _records_history_cached()
    out = []
    for r in rows:
        m = rd.get(r["run"], {})
        about = V.run_dir(r["run"]) / "about.json"
        ab = json.loads(about.read_text(encoding="utf-8")) if about.is_file() else {}   # any run's, archived ones too: not whole (cuneiform.ondisk.RunAbout; backfill_read_times.py says why)
        tab = by_run.get(r["run"], [])
        err = (f"no per-tablet scores, so no interval: {unscored[r['run']]}" if r["run"] in unscored and
               r["run"] not in by_run else None)
        sub = _readme_subset(r)            # a README row scored on a named subset of the run (mc-ur3-test: 33 of 100)
        if sub is not None:
            tab = [x for x in tab if x[0] in sub["pids"]]
            m = {**m, **sub["m"]}
        ci = bootstrap_ci([x[1:] for x in tab])
        changes = _record_changes(reg, hist, r["set_code"])
        st = rstat.get(r["set_code"], {})
        out.append({**{k: r.get(k) for k in ("set_code", "role", "set_role", "run", "model", "lm", "decode", "since",
                                             "finding", "readme_row", "note")},
                    "p": m.get("sign_p"), "r": m.get("sign_r"), "f1": m.get("sign_f1"), "tablets": m.get("n_tablets"),
                    "in_runs": bool(m), "ci": ci, "n_scored": len(tab),
                    "subset": r.get("readme_tablets") if sub is not None else None,
                    "error": "; ".join(filter(None, ((sub or {}).get("error"), err))) or None, "scores_error": err,
                    # the sign error rate and transliteration CER (runs/<run>/ser.json, cuneiform.ser, IDEAS I-343)
                    **{k: DT.clean(m.get(k)) for k in ("ser", "ser_lo", "ser_hi", "ser_control", "cer", "cer_lo",
                                                     "cer_hi", "cer_control")},
                    "metric_as_written": ab.get("metric_as_written"), "about_notes": ab.get("notes"),
                    "about_role": ab.get("role"), "recipe": {k: st.get(k) for k in
                                                             ("status", "period", "made", "deviations", "predates",
                                                              "same_day", "after", "unknown")} if st else None,
                    "history": changes})
    readme, readme_error = readme_headline_rows(D.ROOT)
    sets = V.eval_sets()
    periods = {}                        # the recipe's periods in its order (eval_sets is in that order)
    for e in sets.values():
        if e.get("period") and e["period"] not in periods:
            periods[e["period"]] = e["period_name"]
    for row in out:                     # the README headline row of each read, its period and plain labels (I-351)
        rm = readme.get((row["set_code"], row["run"]))
        es = sets.get(row["set_code"]) or {}
        row.update(readme=rm, period=es.get("period"), period_name=es.get("period_name"),
                   set_label=es.get("label"), external=es.get("kind") == "probe")
    pending = [{"set_code": c, "since": e.get("since"), "role": e.get("role"), "note": e.get("note")}
               for c, e in RC.records().items() if e.get("status") == RC.PENDING]
    _, nb = notebook()
    fb = findings_by(nb)
    for row in out:                     # the findings beside each read (IDEAS I-304): naming its run, or its model
        model = str(row.get("model") or "").rsplit("/", 1)[-1]
        ids = list(dict.fromkeys(fb["run"].get(row["run"], []) + fb["model"].get(model, [])))
        row["findings"] = [{"id": i, "title": nb.findings[i]["title"], "via": "run" if i in fb["run"].get(row["run"], [])
                            else "model"} for i in sorted(ids, reverse=True)]
    return {"rows": out, "periods": periods, "pending": pending, "readme_error": readme_error,
            "history_commits": len(hist), "history_error": _HIST.get("error"), "store": D.STORE.info(),
            "ci_how": "95% tablet bootstrap of pooled sign F1 over the run's scored tablets (scores table; 1000 "
                      "resamples, seed 0): the read's own sampling spread, not a paired comparison and without the "
                      "run-to-run training spread",
            "ser_how": "sign error rate (cuneiform.ser, IDEAS I-343): edits / visible gold signs, faces joined in "
                       "reading order, restored and x signs optional, glyph-level; pooled over the run's tablets, 95% "
                       "tablet bootstrap (2000 resamples, seed 0); control: every read against every other tablet's "
                       "gold (an empty read scores 100%). CER: the same on the transliteration's characters (reader "
                       "and words together). From runs/<run>/ser.json (python -m cuneiform.ser_records)"}


# ---- work -----------------------------------------------------------------------------------------------------------------
_WORK: dict[str, Any] = {}


def _wqv():
    _on_path(V.ROOT / "scripts" / "docs")
    import workqueue_view as WV
    return WV


def _failed_run_alerts(jrows: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
    """Serious alerts for the last failed runs (3 days), one per run not dealt with since."""
    # a failed run of the last 3 days, unless a later run of the same job ended with JOB_DONE or is running, or the
    # runner recorded a resume of that job after it (`runner.py resume`: the failure is dealt with, as the runner sees it)
    later_ok = {}
    for r in jrows:
        if r["status"] in ("done", "running", "exited") and r["started_ts"]:
            later_ok[r["name"]] = max(later_ok.get(r["name"], 0), r["started_ts"])
    rs = D.ROOT / "logs" / "runner_state.jsonl"
    for line in rs.read_text(encoding="utf-8", errors="replace").splitlines() if rs.is_file() else []:
        if '"resume"' in line:
            rec = json.loads(line)
            if rec.get("event") == "resume" and rec.get("name"):
                later_ok[rec["name"]] = max(later_ok.get(rec["name"], 0), rec.get("ts") or 0)
    return [{"level": "serious", "text": f"{r['name']} ended without JOB_DONE (exit {r['exit']}, {r['ended']})",
             "source": "jobs table"}
            for r in sorted((r for r in jrows if r["status"] == "failed"), key=lambda r: -(r["ended_ts"] or 0))[:5]
            if r["ended_ts"] and now - r["ended_ts"] < 3 * 86400 and later_ok.get(r["name"], 0) <= (r["started_ts"] or 0)]


def _gpu_hours_by_card(jrows: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
    """Each job's hours (its GPU-hours, else the time since it started), and the runs and hours of each card."""
    for r in jrows:
        r["hours"] = r["gpu_hours"] if r["gpu_hours"] is not None else (
            (now - r["started_ts"]) / 3600 if r["started_ts"] else None)
    by: dict[str, Any] = {}
    for r in jrows:
        c = r["card"] or "(none)"
        d = by.setdefault(c, {"card": c, "runs": 0, "done": 0, "failed": 0, "running": 0, "gpu_hours": 0.0})
        d["runs"] += 1
        d["done"] += r["status"] == "done"
        d["failed"] += r["status"] == "failed"
        d["running"] += r["status"] in ("running", "exited")
        d["gpu_hours"] += r["hours"] or 0.0
    return list(by.values())


def _queue_alerts(view: dict[str, Any], qerr: str | None, alive, src: str) -> list[dict[str, Any]]:
    """The alerts of logs/ALERT, pueue, QUEUE.md and the process list."""
    from cuneiform.notebook import work_queue as WQ
    af = D.ROOT / WQ.ALERT_FILE
    alerts = []
    if af.is_file():
        alerts.append({"level": "critical", "text": af.read_text(encoding="utf-8", errors="replace").strip(),
                       "source": WQ.ALERT_FILE})
    if view.get("pueue_error"):
        alerts.append({"level": "serious", "text": view["pueue_error"], "source": "pueue"})
    if view.get("pueue_console"):
        alerts.append({"level": "serious", "text": f"pueued exposed: {view['pueue_console']}", "source": "pueue"})
    if view.get("paused"):
        alerts.append({"level": "serious", "text": view["paused"], "source": "pueue"})
    alerts.extend({"level": "warning", "text": d, "source": "pueue"} for d in view.get("drift") or [])
    if qerr is not None:
        alerts.append({"level": "critical", "text": qerr, "source": WQ.QUEUE_FILE})
    if alive is None:
        alerts.append({"level": "warning", "text": f"the process list could not be read ({src}): job states unknown",
                       "source": "process list"})
    alerts.extend({"level": "warning", "text": f"{o['name']} is running and no GPU line of QUEUE.md names it",
                   "source": WQ.QUEUE_FILE} for o in view.get("outside") or [] if not o.get("cpu_job"))
    return alerts


def work(*, refresh: bool = False) -> dict[str, Any]:
    """QUEUE.md (both lists, each GPU line's state: workqueue_view.queue_view), the jobs running, GPU-hours by card (the jobs table), the alerts (logs/ALERT, pueue, recent failures)."""
    if not refresh and _WORK.get("t", 0) > time.time() - 15:
        return {**_WORK["v"], "cached": True}
    from cuneiform.notebook import work_queue as WQ
    WV = _wqv()
    import build_ideas as BI
    now = time.time()
    alive, src = WV.alive_jobs()
    jobs = WV.classify(WV.load_jobs(D.ROOT), D.ROOT, alive)
    try:
        view = WV.queue_view(D.ROOT, alive, jobs)
        qerr: str | None = None
    except WQ.QueueError as e:
        empty: dict[str, Any] = {"gpu": [], "cpu": [], "cpu_running": dict.fromkeys(WQ.AGENTS, 0), "outside": [],
                                 "paused": None, "drift": [], "pueue_error": None, "pueue_console": None}
        view, qerr = empty, str(e)
    running = [{"name": name, "state": j["state"], "ideas": j["ideas"], "now": j.get("now"),
                "purpose": WV.clip(j["purpose"], 300)} for name, j in jobs.items() if j["state"] == "running"]
    reg = D.make_registry()          # its own registry each time: the jobs table must be current (one small cached part)
    jdf = reg.df("SELECT * FROM jobs ORDER BY started_ts")
    jrows = DT.records(jdf)
    by = _gpu_hours_by_card(jrows, now)
    alerts = _queue_alerts(view, qerr, alive, src) + _failed_run_alerts(jrows, now)
    v = {"owner_reviews": BI.owner_reviews(BI.load_items()),
         "queue": view, "running": running, "processes": src, "jobs": jrows[-40:][::-1],
         "by_card": sorted(by, key=lambda d: -d["gpu_hours"]), "alerts": alerts,
         "total_gpu_hours": sum(d["gpu_hours"] for d in by),
         "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "root": str(D.ROOT)}
    _WORK.update(t=now, v=v)
    return {**v, "cached": False}


# ---- ideas (the training runs, #training, are training.py's) --------------------------------------------------------
def ideas() -> dict[str, Any]:
    _on_path(V.ROOT / "scripts" / "docs")
    import build_ideas as BI
    items = BI.load_items()
    out = []
    for _iid, it in sorted(items.items()):
        out.append({k: it.get(k) for k in ("id", "title", "status", "tier", "rank", "kind", "cost", "findings",
                                           "parent", "children")}
                   | {"lead": BI.clip(BI.lead(it), 400), "state": BI.field(it, "Status")})
    return {"ideas": out}


def idea_text(iid: str) -> dict[str, Any]:
    if not re.fullmatch(r"I-\d{3}", iid):
        raise ValueError("an idea id I-NNN")
    p = AR.card_path(iid, V.ROOT)
    if not p.is_file():
        raise FileNotFoundError(iid)
    return {"id": iid, "text": p.read_text(encoding="utf-8")}


# ---- findings (IDEAS I-304) -----------------------------------------------------------------------------------------------
FINDING_KEYS = ("id", "date", "status", "superseded_by", "title", "decision", "replaces", "periods", "cards", "sets",
                "models", "runs", "sources")


def notebook():
    from cuneiform.notebook import findings as FD
    return FD, FD.Notebook(D.ROOT)


def findings_by(nb=None) -> dict[str, dict[str, list[str]]]:
    """{"run" | "model" | "set": {name: [finding ids, newest first]}} of the current findings: what the headlines and
    curves pages show beside a run or a model."""
    if nb is None:
        _, nb = notebook()
    out: dict[str, dict[str, list[str]]] = {"run": {}, "model": {}, "set": {}}
    for fid, f in sorted(nb.findings.items(), reverse=True):
        if f["status"] != "current":
            continue
        for k in out:
            for x in f[k + "s"]:
                out[k].setdefault(x, []).append(fid)
    return out


def findings() -> dict[str, Any]:
    """Every finding's front matter (notebook/findings/F-NNNN.md) and the legacy sections' headlines."""
    FD, nb = notebook()
    rows = [{k: f.get(k) for k in FINDING_KEYS} for f in nb.findings.values()]
    return {"findings": rows, "sections": [{"n": n, "title": t} for n, (t, _) in nb.sections.items()],
            "periods": list(FD.PERIODS)}


def finding_text(ref: str) -> dict[str, Any]:
    """A finding by id or reference (F-0012, "§86 item 12"): its file, the numbers rendered from its records, what
    supersedes it and the cards citing it; a legacy section (§90): its file."""
    FD, nb = notebook()
    try:
        targets = nb.resolve(ref)
    except FD.FindingsError as e:
        raise FileNotFoundError(str(e)) from None
    t = targets[0]
    text = (D.ROOT / FD.FDIR / t).read_text(encoding="utf-8")
    fid = t[:-3]
    if fid not in nb.findings:
        return {"id": f"§{int(t[:3])}", "file": f"notebook/findings/{t}", "text": text, "numbers": [], "legacy": True}
    f = nb.findings[fid]
    return {"id": fid, "file": f"notebook/findings/{t}", "text": text, "numbers": nb.numbers(f), "legacy": False,
            **nb.citing(fid), **{k: f.get(k) for k in FINDING_KEYS}}
