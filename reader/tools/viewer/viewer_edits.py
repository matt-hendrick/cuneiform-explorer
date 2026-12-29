"""The run viewer's corrections (split from viewer_core, I-417): the only writes, one JSON per run and tablet under
viewer_core.CORR (<repo>/corrections/<run>/<pid>.json), their progress, and the export of reviewed lines."""
from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING, Any

import viewer_core as V

from cuneiform import ondisk_vocab as ODV
from cuneiform import ondisk_files as ODF
from cuneiform import predstore as PS
from cuneiform import signnames as SN

if TYPE_CHECKING:
    from pathlib import Path


# ------------------------------------------------------------------ corrections (the only writes)

def correction_path(run: str, pid: str, corr_dir: Path | None = None) -> Path:
    return (corr_dir or V.CORR) / V.safe(run) / f"{V.safe(pid)}.json"


def load_correction(run: str, pid: str, corr_dir: Path | None = None) -> dict[str, Any]:
    p = correction_path(run, pid, corr_dir)
    if p.exists():
        return ODF.Correction.read(p).as_dict()
    return {"run": run, "pid": pid, "lines": {}}


def save_line(run: str, pid: str, key: str, action: str | None, corrected: str | None = None,
              reviewer: str = "", after: int | None = None,
              surface: str | None = None, corr_dir: Path | None = None,
              runs_dir: Path | None = None) -> dict[str, Any]:
    """Record one line decision. key 'p<idx>' = line <idx> of the tablet's prediction; 'a<n>' = a line the
    reviewer added (after pred line `after`, on `surface`). action None deletes the decision.
    The original prediction is copied from the run's predictions (predstore; never modified)."""
    if not re.match(r"^(p\d+|a\d+)$", key):
        raise ValueError(f"bad line key {key!r}")
    if action is not None and action not in V.ACTIONS:
        raise ValueError(f"bad action {action!r}")
    pred = PS.pred(V.run_dir(run, runs_dir), V.safe(pid))
    doc = load_correction(run, pid, corr_dir)
    lines = doc.setdefault("lines", {})
    if action is None:
        lines.pop(key, None)
    else:
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if key.startswith("p"):
            i = int(key[1:])
            if i >= len(pred.get("lines", [])):
                raise ValueError("line index out of range")
            L = pred["lines"][i]
            orig = {k: L.get(k) for k in ("surface", "column", "label", "atf", "conf", "sign_conf")}
            if action == "add":
                raise ValueError("'add' is only for new lines (key a<n>)")
        else:
            orig = None
            action = "add"
        if action in ("edit", "add"):
            corrected = (corrected or "").strip()
            if not corrected:
                raise ValueError("an edit needs corrected text")
        else:
            corrected = None
        rec = {"key": key, "action": action, "original": orig, "corrected": corrected,
               "timestamp": now, "reviewer": reviewer or None}
        if key.startswith("a"):
            rec["after"] = after
            rec["surface"] = surface or "obverse"
        lines[key] = rec
    doc.update(run=run, pid=pid, n_pred_lines=len(pred.get("lines", [])),
               updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    p = correction_path(run, pid, corr_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    ODF.Correction.write(p, doc)                       # checked, through a temporary file (I-418)
    return doc


def progress(run: str, corr_dir: Path | None = None) -> dict[str, Any]:
    tabs = V.list_tablets(run)
    total = sum(t["n_lines"] for t in tabs)
    cnt = dict.fromkeys(V.ACTIONS, 0)
    done_tablets = touched = 0
    per = {}
    for t in tabs:
        p = correction_path(run, t["pid"], corr_dir)
        if not p.exists():
            continue
        doc = ODF.Correction.read(p).as_dict()
        ls = doc.get("lines", {})
        if not ls:
            continue
        touched += 1
        rev = 0
        for rec in ls.values():
            cnt[rec["action"]] = cnt.get(rec["action"], 0) + 1
            rev += rec["key"].startswith("p")
        per[t["pid"]] = rev
        done_tablets += rev >= t["n_lines"]
    return {"run": run, "tablets": len(tabs), "tablets_touched": touched, "tablets_done": done_tablets,
            "lines_total": total, "lines_reviewed": cnt["accept"] + cnt["reject"] + cnt["edit"],
            "counts": cnt, "per_tablet": per}


def _reviewed_lines(run: str, pid: str, doc: dict[str, Any]):
    """(surface, text, source, rec) in reading order: pred lines with added lines after their anchor."""
    pred = PS.pred(V.existing_run_dir(run), V.safe(pid))
    ls = doc.get("lines", {})
    added: dict[int, list[Any]] = {}
    for rec in ls.values():
        if rec["action"] == "add":
            added.setdefault(-1 if rec.get("after") is None else int(rec["after"]), []).append(rec)
    out = []

    def emit_added(i):
        out.extend((rec.get("surface") or "obverse", rec["corrected"], "added", rec)
                   for rec in sorted(added.get(i, []), key=lambda r: int(r["key"][1:])))

    emit_added(-1)
    for i, L in enumerate(pred.get("lines", [])):
        rec = ls.get(f"p{i}")
        if rec and rec["action"] == "accept":
            out.append((L.get("surface", "obverse"), L.get("atf", ""), "accepted", rec))
        elif rec and rec["action"] == "edit":
            out.append((L.get("surface", "obverse"), rec["corrected"], "edited", rec))
        emit_added(i)
    return out


def _standard_text(run: str, pid: str, text: str, source: str, rec: dict[str, Any]) -> tuple[str, list[str]]:
    """A reviewed line in standard (OGSL) sign names (cuneiform.signnames.text, IDEAS I-362): an accepted line is
    the reader's labels, named with the values of the run's recorded words (words.json) where they cover the line, and
    every label without a name is listed; an edited or added line is what a person typed, so only its tokens that are
    labels are renamed and only the table's unmapped labels are listed."""
    toks, values = text.split(), None
    if source == "accepted":
        lines = ((V.recorded_words(run) or {}).get("tablets") or {}).get(pid)
        i = int(rec["key"][1:])
        if lines is not None and i < len(lines) and sum(len(w["k"]) for w in lines[i]["words"]) == len(toks):
            v = {k: val for w in lines[i]["words"] for _sep, val, _det, k in w["parts"]}
            values = [v.get(k) for k in range(len(toks))]
    return SN.text(toks, values, model=source == "accepted")


def export(run: str, fmt: str, corr_dir: Path | None = None) -> str:
    """Accepted + edited + added lines of every reviewed tablet, as ATF-like text or JSONL. Sign names are the
    standard (OGSL) ones (_standard_text): the ATF lines are written in them, with a note naming the labels left as
    the reader wrote them; a JSONL row keeps the reviewed "text" and adds "text_ogsl" and "no_ogsl_name"."""
    cdir = (corr_dir or V.CORR) / V.safe(run)
    files = sorted(cdir.glob("*.json")) if cdir.exists() else []
    chunks = []
    for f in files:
        doc = ODF.Correction.read(f).as_dict()
        pid = doc.get("pid") or f.stem
        lines = _reviewed_lines(run, pid, doc)
        if not lines:
            continue
        if fmt == "jsonl":
            n = {}
            for surface, text, source, rec in lines:
                n[surface] = n.get(surface, 0) + 1
                std, miss = _standard_text(run, pid, text, source, rec)
                chunks.append(json.dumps({
                    "run": run, "pid": pid, "surface": surface, "line": n[surface], "text": text,
                    "text_ogsl": std, "no_ogsl_name": miss, "sign_names": SN.FILE,
                    "source": source, "original": (rec.get("original") or {}).get("atf"),
                    "reviewer": rec.get("reviewer"), "timestamp": rec.get("timestamp"),
                    "reviewed": True}, ensure_ascii=False))
        else:
            out = [f"&{pid} = {pid}", (f"#note: run {run}; human-reviewed lines only "
                                         "(accepted, edited or added); rejected and unreviewed lines omitted")]
            cur, n, missing = None, 0, []
            for surface, text, source, rec in lines:
                if surface != cur:
                    out.append(f"@{surface}")
                    cur, n = surface, 0
                n += 1
                std, miss = _standard_text(run, pid, text, source, rec)
                missing += [m for m in miss if m not in missing]
                out.append(f"{n}. {std}")
                if source != "accepted":
                    out.append(f"# {source} by reviewer")
            if missing:
                out.insert(2, f"#note: no OGSL sign name for {', '.join(missing)}: kept as the reader wrote them")
            chunks.append("\n".join(out) + "\n")
    if fmt == "jsonl":
        return "\n".join(chunks) + ("\n" if chunks else "")
    head = (f"# Export of reviewed lines from run {run}.\n# Sign names: OGSL's (benchmark/{SN.FILE}, IDEAS I-362); a "
            "sign whose value OGSL lists under another sign is named by that sign where the run's words give the "
            "value.\n\n")
    return head + "\n".join(chunks)


def vocab() -> list[str]:
    p = V.DATA / "models" / "ur3-crnn-05b" / "vocab.json"
    if not p.exists():
        return []
    return [s for s in ODV.VocabFile.read(p) if not s.startswith("<")]
