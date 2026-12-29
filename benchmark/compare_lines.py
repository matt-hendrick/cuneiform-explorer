"""Compare score.pyz --diagnostics output with a system listed in systems.tsv."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOTALS = "edits visible signs wrong recovered exact eligible".split()
FLAGS = "code surface length damaged numeral".split()
STATES = set("exact ineligible missing other deletion insertion substitution".split())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="," if path.suffix == ".csv" else "\t")


def index(rows, by="tablet_id"):
    items = {}
    for row in rows:
        key = row[by]
        if not key or key in items:
            raise ValueError(f"Missing or duplicate {by} {key!r}")
        items[key] = row
    return items


def totals(row):
    values = Counter({k: int(row[k]) for k in TOTALS})
    if (
        min(values.values()) < 0
        or values["wrong"] > values["signs"]
        or values["recovered"] > values["visible"]
        or values["visible"] == 0
    ):
        raise ValueError(f"Inconsistent counts for {row['tablet_id']}")
    return values


def metrics(t):
    credited = t["signs"] - t["wrong"]
    den = credited * t["visible"] + t["recovered"] * t["signs"]
    return t["edits"] / t["visible"], 2 * credited * t["recovered"] / den if den else 0.0, t["exact"]


def matched_lines(root, folder, system, trial, base):
    pending = {}
    for r in read(folder / "lines.tsv"):
        i = r["tablet_id"]
        key = i, int(r["reference_row"])
        if (
            i not in trial
            or key in pending
            or not 1 <= key[1] <= int(trial[i]["refs"])
            or r["status"] not in STATES
            or r["code"] != trial[i]["code"]
        ):
            raise ValueError(f"Unexpected diagnostic row {key}")
        pending[key] = r
    seen = set()
    common = Counter()
    tally = {i: Counter() for i in trial}
    for r in read(root / "line_results.tsv"):
        i = r["tablet_id"]
        if r["system"] not in (system, "E24") or i not in trial:
            continue
        key = i, int(r["reference_row"])
        x = pending.get(key)
        if (
            x is None
            or any(r[k] != x[k] for k in FLAGS)
            or r["status"] not in STATES
            or (x["status"] == "ineligible") != (r["status"] == "ineligible")
        ):
            raise ValueError(f"Reference mismatch at {key}")
        if r["system"] == "E24":
            if key in seen or x["e24"] != r["status"]:
                raise ValueError(f"Reader 1.0 comparison mismatch at {key}")
            seen.add(key)
        if r["system"] == system:
            if x.get("matched"):
                raise ValueError(f"Duplicate published row {key}")
            x["matched"] = True
            a, b = x["status"] == "exact", r["status"] == "exact"
            common[i] += int(a and b)
            tally[i].update(
                refs=1,
                eligible=int(x["status"] != "ineligible"),
                trial=int(a),
                published=int(b),
                shared=int(a and x["e24"] == "exact"),
            )
    for i, t in tally.items():
        if (
            t["refs"] != int(trial[i]["refs"])
            or t["eligible"] != int(trial[i]["eligible"])
            or t["trial"] != int(trial[i]["exact"])
            or t["published"] != int(base[i]["exact"])
            or t["shared"] != int(trial[i]["exact_both"])
        ):
            raise ValueError(f"Line totals disagree for {i}")
    if not pending or len(seen) != len(pending):
        raise ValueError("Incomplete reference rows")
    return common


def compare(root, folder, system, subset=None, primary=False):
    roster = index(read(root / "tablets.csv"))
    base = index(r for r in read(root / "counts.tsv") if r["system"] == system)
    trial = index(read(folder / "tablets.tsv"))
    if not base or base.keys() != roster.keys():
        raise ValueError("Unknown or incomplete system. Use a system ID from systems.tsv")
    if subset is None:
        if trial.keys() != roster.keys():
            raise ValueError("Incomplete roster. For a declared subset pass --subset scores.json")
    else:
        report = json.loads(subset.read_bytes())
        if (
            report["task"] != "cuneiform-reader-v1"
            or not report["subset"]
            or report["available"] != len(roster)
            or report["scored"] != len(trial)
            or not trial.keys() < roster.keys()
            or sorted(report["ids"]) != sorted(trial)
        ):
            raise ValueError("Declared subset differs from diagnostics")
    for i, x in trial.items():
        if x["code"] != roster[i]["code"] or any(
            x[k] != base[i][k] for k in ("code", "refs", "visible", "eligible", "numeligible", "explicit_num")
        ):
            raise ValueError(f"Different reference counts for {i}")
    names = index(read(root / "systems.tsv"), "system")
    common = matched_lines(root, folder, system, trial, base)
    sample = {i: r["code"] for i, r in roster.items() if not primary or r["e24_extra_envelope"] == "no"}
    if not trial.keys() & sample.keys():
        raise ValueError("No objects available")
    yield [
        "period",
        "model_name",
        "system",
        "roster",
        "objects",
        "available",
        "trial_ser",
        "trial_sign_f1",
        "trial_exact",
        "system_ser",
        "system_sign_f1",
        "system_exact",
        "eligible",
        "both",
        "trial_only",
        "system_only",
    ]
    for scope in ["explorer9", "all10", *sorted(set(sample.values()))]:
        pool = [i for i, c in sample.items() if scope in ("all10", c) or (scope == "explorer9" and c != "ed3")]
        ids = [i for i in pool if i in trial]
        if not ids:
            continue
        a, b = Counter(), Counter()
        for i in ids:
            a.update(totals(trial[i]))
            b.update(totals(base[i]))
        both = sum(common[i] for i in ids)
        yield [
            scope,
            names[system]["name"],
            system,
            "primary_only" if primary else "all",
            len(ids),
            len(pool),
            *metrics(a),
            *metrics(b),
            a["eligible"],
            both,
            a["exact"] - both,
            b["exact"] - both,
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path, help="directory created by score.pyz --diagnostics")
    parser.add_argument("system", help="system ID from systems.tsv, e.g. NabuOCR")
    parser.add_argument("output", type=Path, help="new comparison CSV")
    parser.add_argument("--subset", type=Path, metavar="scores.json", help="score.pyz JSON for a declared subset")
    parser.add_argument("--primary-only", action="store_true", help="omit objects with extra envelope photos")
    args = parser.parse_args()
    try:
        rows = list(compare(ROOT, args.diagnostics, args.system, args.subset, args.primary_only))
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
    except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
