"""The val reads of record on their clean tablets (IDEAS I-448 (d), owner 2026-12-03, from I-442's audit).

For each val read of record, the tablets whose copies the read's model's lineage trained on (the tablet itself, a twin,
a near-copy in any list up to the newest, another record of the object by CDLI number or museum twins; lineage plan
v2's reach, every frozen set, vals included) are found by lineage_apart() (I-442's attribution, moved here so the audit
script and this module are one source). They are FROZEN, one list per read of record, in
benchmark/reports/report_apart_i448/<run>.txt (FOLDER; its README.json holds each tablet's hits), and each val read of
record in benchmark/reads_of_record.json carries "report_apart" (RecordApart in cuneiform.ondisk):

  list     the frozen list's stable path (null: the lineage holds no copy of a tablet read)
  tablets  how many of the read's tablets the list holds
  n, f1    the clean tablets and their pooled sign F1: the number benchmark/README.md publishes as the set's val record
  n_all, f1_all   the whole read, beside it
  unknown  the parts of the model's lineage that cannot be checked (evalsets.lineage_hits "unknown" and "unknown_near":
           a deleted data dir bounded only by a pool that holds tablets read, an unknown init, ...), computed from the
           lineage, never set by hand. Not empty: the list holds only the KNOWN hits, so f1 is the F1 without the known
           hits, a lower bound on what the lineage touched (benchmark/README.md says so and names the deleted sets: gone())
  by       for a set reported by a label (mb-kassite-val: its photo source, set labels "source"): {label, values:
           {value: {n, f1}}}, each value's clean tablets and their pooled sign F1
  from     where the list comes from (I-442's audit and its versions)

recomputed() rebuilds an entry from its frozen list and the run's per-tablet scores (scorecache.tablet_scores), and
lineage_apart() the list itself from the model's lineage; tests/registry/test_record_apart.py holds the file to both,
so a published val number is always the clean one. A NEW val read of record: proposal() gives its list's tablets and
its report_apart entry (freeze the list as <run>.txt, then record the entry).

  uv run cuneiform-clean-tablet-reads [CODE ...]   print each val read of record's numbers, recomputed"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from typing import TYPE_CHECKING

from cuneiform.errors import MissingInputError
from cuneiform.paths import repo_files as BF

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

FOLDER = "report_apart_i448"
FIELDS = ("list", "tablets", "n", "f1", "n_all", "f1_all", "unknown", "from")
FROM = ("IDEAS I-442's audit (24d3f25253:scripts/studies/i442_val_lineage.py: lineage plan v2, near-copies up to v6, "
        "museum_key_twins_v4.json), frozen 2026-12-03 by I-448 (d)")
_GONE = re.compile(r"(data/[\w.-]+) is gone")


def val_records(recs: dict[str, dict[str, Any]]) -> list[str]:
    """The codes of the val reads of record (role val, a run named: not pending)."""
    return [c for c, e in recs.items() if e.get("role") == "val" and e.get("run")]


def list_path(run: str) -> str:
    """The stable path a read of record's frozen list has."""
    return f"benchmark/reports/{FOLDER}/{re.sub(r'[^\w.,-]+', '_', run)}.txt"


def list_ids(entry: dict[str, Any], root: Path | str | None = None) -> set[str]:
    """The tablet ids of ENTRY's frozen report-apart list (empty for list null); a named list that cannot be found
    stops (rule 4)."""
    ra = entry["report_apart"]
    if ra["list"] is None:
        return set()
    p = BF.resolve_argument(ra["list"], root)
    if not p.is_file():
        raise FileNotFoundError(f"{ra['list']} missing: the frozen report-apart list of {entry['run']} (I-448)")
    return {s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")}


def gone(unknown: list[str]) -> list[str]:
    """The deleted data dirs an entry's unknown lineage parts name (e.g. data/lines_v3), in order."""
    return sorted({m.group(1) for u in unknown for m in [_GONE.search(u)] if m})


# ---- the list from the lineage (I-442's attribution) -----------------------------------------------------------------
def _hit(kind: str, copy: str, part: str) -> dict[str, str]:
    return {"kind": kind, "copy": copy, "part": part}


def _same_object_tablets(tag: str, read: set[str], cdli_of: dict[str, str], tw: dict[str, set[str]]) -> set[str]:
    """The tablets read a same-object hit TAG ("cdli:<id>" or "museum:<id>") is another record of."""
    how, c = tag.split(":", 1)
    if how == "cdli":           # an eBL fragment carrying a read tablet's CDLI number, or the reverse
        return (({cdli_of[c]} if c in cdli_of else set[str]()) | {f for f, q in cdli_of.items() if q == c}) & read
    return {x for x in read if c in tw.get(x, ())}


def _owners(kind: str, hit: str, read: set[str], maps: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(the kind as listed, the copy's id, the tablets read it belongs to) for one lineage hit HIT of KIND."""
    if kind in ("direct", "selected"):
        return kind, hit, [hit]
    if kind == "near":
        return kind, hit, sorted(x for x in read if hit in maps["near"].get(x, ()))
    if kind == "same_object":
        how = hit.split(":", 1)[0]
        return f"same_object ({how})", hit.split(":", 1)[1], sorted(
            _same_object_tablets(hit, read, maps["cdli_of"], maps["tw"]))
    return "twin", hit, sorted(maps["links"].get(hit, set()) & read) or ["(set twin)"]


def attribute(h: dict[str, Any], read: set[str]) -> dict[str, list[dict[str, str]]]:
    """{tablet read: [{"kind", "copy", "part"}]} from a lineage_hits result H over the tablets READ: a direct hit is the
    tablet itself ("selected": a checkpoint chosen on it); a near-copy, museum twin or CDLI-linked record is attributed
    to every tablet read it belongs to (the maps the guard reads); a set twin no map attributes is listed under
    "(set twin)"."""
    from . import evalsets as E
    maps = {"near": E.lineage_near_copies(), "tw": E.museum_twins(), "cdli_of": E.ebl_cdli_of(),
            "links": E.lineage_links(read)}
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    for kind in ("direct", "selected", "near", "same_object", "twins"):
        for part, ids in h[kind].items():
            for hit in sorted(ids):
                k, copy, owners = _owners(kind, hit, read, maps)
                for t in owners:
                    out[t].append(_hit(k, copy, part))
    return dict(out)


def read_tablets(code: str, run: str, runs_dir: Path | str | None = None) -> set[str]:
    """The tablets of set CODE (its guarded part, evalsets.guarded_ids) that RUN holds a prediction for; none stops."""
    from cuneiform.paths import repo_files as AR
    from . import evalsets as E
    from . import predstore as PS
    ids = E.guarded_ids(code, next(i for c, _r, i, _s in E.frozen_sets() if c == code))
    got = {re.sub(r"__v\d+$", "", p) for p in PS.pids(AR.run_dir(run, runs=runs_dir))} & set(ids)
    if not got:
        raise MissingInputError(reason=f"{run} holds no prediction for a tablet of {code} (rule 4)",
                                path=str(AR.run_dir(run, runs=runs_dir)), ids=(code,))
    return got


def lineage_apart(code: str, run: str, model: str, runs_dir: Path | str | None = None) -> dict[str, Any]:
    """{"tablets": {tablet read: its hits}, "unknown": [the lineage parts that cannot be checked]} of the read RUN of
    set CODE by MODEL (data/models/<model> under the data root), from the lineage guard's own hits."""
    from cuneiform.paths import data_root as DR
    from . import evalsets as E
    read = read_tablets(code, run, runs_dir)
    h = E.lineage_hits(DR.data_dir() / "models" / model, sorted(read))
    return {"tablets": {t: v for t, v in sorted(attribute(h, read).items()) if t != "(set twin)"},
            "unknown": list(h["unknown"]) + list(h["unknown_near"])}


# ---- the numbers -----------------------------------------------------------------------------------------------------
def _f1(sc: dict[str, dict[str, Any]], keep: list[str]) -> float:
    import numpy as np

    from .pooled import sign_f1
    return sign_f1(np.array([(sc[p]["pred_signs"], sc[p]["matched_pred"], sc[p]["gold_visible"],
                              sc[p]["matched_visible"]) for p in sorted(keep)], float))


def numbers(entry: dict[str, Any], apart: set[str], label: str | None = None, runs_dir: Path | str | None = None) -> dict[str, Any]:
    """The report_apart numbers of the read of record ENTRY without the tablets APART (rounded to 4 places), and, with
    LABEL, each label value's clean F1 (set labels, evalsets.SET_LABELS)."""
    from . import scorecache as SC
    sc = SC.tablet_scores(entry["run"], "sign", runs_dir=runs_dir)
    keep = [p for p in sc if p not in apart]
    out: dict[str, Any] = {"tablets": len(set(sc) & apart), "n": len(keep), "f1": float(round(_f1(sc, keep), 4)),
                 "n_all": len(sc), "f1_all": float(round(_f1(sc, list(sc)), 4))}
    if label not in (None, ""):
        from . import evalsets as E
        lab = json.loads(E.bench(E.SET_LABELS).read_text(encoding="utf-8"))["labels"]
        missing = [p for p in keep if label not in (lab.get(p) or {})]
        if missing:
            raise ValueError(f"{entry['run']}: no set label {label!r} for {missing[:5]} ({E.SET_LABELS})")
        vals: dict[str, list[str]] = {}
        for p in keep:
            vals.setdefault(str(lab[p][label]), []).append(p)
        out["by"] = {"label": label, "values": {v: {"n": len(ps), "f1": float(round(_f1(sc, ps), 4))}
                                                for v, ps in sorted(vals.items())}}
    return out


def _entry(la: dict[str, Any], entry: dict[str, Any], label: str | None, head: dict[str, Any],
           runs_dir: Path | str | None) -> dict[str, Any]:
    """A report_apart entry: LA {"tablets": the list's ids, "unknown": the lineage parts}, HEAD {"list", "from"}."""
    n = numbers(entry, set(la["tablets"]), label, runs_dir)
    return {"list": head["list"], **{k: n[k] for k in ("tablets", "n", "f1", "n_all", "f1_all")},
            "unknown": la["unknown"], **({"by": n["by"]} if "by" in n else {}), "from": head["from"]}


def recomputed(code: str, entry: dict[str, Any], runs_dir: Path | str | None = None) -> dict[str, Any]:
    """ENTRY's report_apart rebuilt: the numbers from its frozen list and the run's scores, the unknown lineage parts
    from the model's lineage (list and from kept as recorded)."""
    ra = entry["report_apart"]
    unknown = lineage_apart(code, entry["run"], entry["model"], runs_dir)["unknown"]
    return _entry({"tablets": list_ids(entry), "unknown": unknown}, entry, (ra.get("by") or {}).get("label"),
                  {"list": ra["list"], "from": ra["from"]}, runs_dir)


def proposal(code: str, entry: dict[str, Any], label: str | None = None,
             runs_dir: Path | str | None = None) -> tuple[set[str], dict[str, Any]]:
    """A NEW val read of record ENTRY on CODE: (the tablets its frozen list holds, its report_apart entry) from its
    model's lineage today (write the list to the entry's "list" path, list_path(run), then record the entry)."""
    la = lineage_apart(code, entry["run"], entry["model"], runs_dir)
    ids = set(la["tablets"])
    frm = f"cuneiform.recordapart.lineage_apart over {entry['model']}'s lineage (near-copies to the newest list)"
    return ids, _entry(la, entry, label, {"list": list_path(entry["run"]) if ids else None, "from": frm}, runs_dir)


def main(argv: list[str] | None = None) -> int:
    from . import records as RC
    recs = RC.records()
    codes = (argv if argv is not None else sys.argv[1:]) or val_records(recs)
    for c in codes:
        e = recs[c]
        if "report_apart" not in e:
            print(f"{c}: {e.get('run')} has no report_apart (I-448)")
            continue
        r = recomputed(c, e)
        same = r == e["report_apart"]
        bound = f"; lower bound: {', '.join(gone(r['unknown'])) or 'unknown lineage parts'}" if r["unknown"] else ""
        print(f"{c:16s} {e['run']}: F1 {r['f1']:.4f} on {r['n']} clean tablets ({r['f1_all']:.4f} on all {r['n_all']}; "
              f"{r['tablets']} apart, {r['list']}{bound})"
              + ("" if same else "   <- DIFFERS from reads_of_record.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
