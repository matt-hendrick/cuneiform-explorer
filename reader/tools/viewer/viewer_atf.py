"""The run viewer's ATF edition of a tablet (IDEAS I-239): runs/<run>/atf/<id>.atf as python -m cuneiform.edition_write
(and the portable read) wrote it, each line split into plain text and the signs marked '?', each of those with its
confidence from the sidecar atf/signs.tsv, so the page colours them on the viewer's confidence ramp. Read when the
page asks for it (/api/atf/<run>/<id>), not with the tablet."""
from __future__ import annotations

from typing import Any
import csv
import re

import viewer_core as V

LINE = re.compile(r"^(\d+)\. (.*)$")
STOP = " -{}"                     # what ends a value before its '?' (a word's separator, a determinative's braces)
_SIDECAR: dict[str, tuple[float, dict[tuple[str, str, str, str], list[float]]]] = {}


def doubt_confs(run: str) -> dict[tuple[str, str, str, str], list[float]]:
    """{(id, surface, column, line): the confidences of its signs marked '?', in sign order} from atf/signs.tsv,
    cached until the file changes."""
    f = V.existing_run_dir(run) / "atf" / "signs.tsv"
    mt = f.stat().st_mtime
    hit = _SIDECAR.get(run)
    if hit and hit[0] == mt:
        return hit[1]
    out: dict[tuple[str, str, str, str], list[float]] = {}
    with open(f, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["doubt"] == "True":
                out.setdefault((r["id"], r["surface"], r["column"], r["line"]), []).append(float(r["conf"]))
    _SIDECAR[run] = (mt, out)
    return out


def segments(body: str, confs: list[float], where: str) -> list[dict[str, Any]]:
    """A line's words as [{t: text}, {t: a sign marked '?', c: its confidence}], the marks in sign order; a line
    whose marks are not its sidecar's doubtful signs stops (the edition and its sidecar disagree)."""
    out: list[dict[str, Any]] = []
    marks = [i for i, ch in enumerate(body) if ch == "?"]
    if len(marks) != len(confs):
        raise ValueError(f"{where}: {len(marks)} signs marked '?', the sidecar has {len(confs)}")
    at = 0
    for q, c in zip(marks, confs, strict=True):
        s = q
        while s > at and body[s - 1] not in STOP:
            s -= 1
        if s > at:
            out.append({"t": body[at:s]})
        out.append({"t": body[s:q + 1], "c": c})
        at = q + 1
    if at < len(body):
        out.append({"t": body[at:]})
    return out


def tablet_atf(run: str, pid: str) -> dict[str, Any]:
    """The edition of PID in RUN, line by line ({text} for a header, surface or $ line; {n, segs} for a numbered
    line), or why there is none (the run wrote no editions, or none for this tablet)."""
    d = V.existing_run_dir(run) / "atf"
    f = d / f"{V.safe(pid)}.atf"
    if not f.is_file():
        if (d.parent / "portable.json").is_file():
            why = V.words_status(run)["why"] or "No ATF edition was saved for this tablet."
            return {"run": run, "pid": pid, "lines": None, "why": why}
        why = (f"no edition of {pid} in this run's atf/" if d.is_dir() else
               f"this run has no ATF editions: uv run python -m cuneiform.edition_write {run} --doubt-from <a scored "
               "read by the same model>")
        return {"run": run, "pid": pid, "lines": None, "why": why}
    confs = doubt_confs(run)
    lines: list[dict[str, Any]] = []
    surface, column, env = "", "0", False
    for raw in f.read_text(encoding="utf-8").splitlines():
        if raw == "@envelope":
            env = True
        elif raw.startswith("@column "):
            column = raw.split(" ", 1)[1]
        elif raw.startswith("@") and raw != "@tablet":
            surface, column = ("envelope " if env else "") + raw[1:], "0"
        m = LINE.match(raw)
        if m:
            key = (pid, surface, column, m.group(1))
            lines.append({"n": m.group(1), "segs": segments(m.group(2), confs.get(key, []), f"{pid} {key[1:]}")})
        else:
            lines.append({"text": raw})
    return {"run": run, "pid": pid, "file": f"atf/{f.name}", "lines": lines,
            "doubtful": sum(len(v) for k, v in confs.items() if k[0] == pid)}
