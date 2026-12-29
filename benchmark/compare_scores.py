"""Compare your reader with Cuneiform Reader 1.0 on exactly the same objects."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = "predicted credited recovered visible edits required exact eligible empty".split()


def table(name, sha256):
    raw = (ROOT / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Use {name} from the same benchmark release")
    return {r["tablet_id"]: r for r in csv.DictReader(raw.decode("utf-8-sig").splitlines())}


def metrics(rows, ids):
    predicted, credited, recovered, visible, edits, required, exact, eligible, empty = (
        sum(int(rows[i][key]) for i in ids) for key in COUNTS
    )
    p = credited / predicted if predicted else 0
    r = recovered / visible
    return [edits / required, 2 * p * r / (p + r) if p + r else 0, exact, eligible, empty,
            edits, required, recovered, visible, predicted, predicted - credited]


def compare(report, primary):
    ref = table("e24_counts.csv", "ba91f90338428f433340de1e1547c3910a075187b36b63495dcbedf913a09d76")
    photos = table("tablets.csv", "50cd624329aadb4794014a0c78601bcc47e82cc141cb10d8c668fffd2d57ea81")
    trial = report.get("details")
    if not trial:
        raise ValueError("Run score.pyz with --details")
    if (report["task"] != "cuneiform-reader-v1" or report["available"] != len(ref)
            or sorted(trial) != sorted(report["ids"]) or len(trial) != report["scored"]
            or not trial.keys() <= ref.keys() or (len(trial) < len(ref)) != report["subset"]):
        raise ValueError("Score and roster disagree")
    for i, row in trial.items():
        if any(int(ref[i][k]) != row[k] for k in ("required", "visible", "eligible")):
            raise ValueError(f"Reference counts differ for {i}")
    pool = {i: r["code"] for i, r in ref.items() if not primary or photos[i]["e24_extra_envelope"] == "no"}
    if not trial.keys() & pool.keys():
        raise ValueError("No scored objects for this comparison")
    yield ["period", "reader", "roster", "sample", "tablets", "available", "ser", "sign_f1",
           "exact_lines", "eligible_lines", "empty_reads", "sign_edits", "required_signs",
           "recovered_signs", "visible_signs", "output_signs", "wrong_signs"]
    for scope in ["explorer9", "all10", *sorted(set(pool.values()))]:
        target = [i for i, code in pool.items() if scope in ("all10", code) or (scope == "explorer9" and code != "ed3")]
        selected = [i for i in target if i in trial]
        if not selected:
            continue
        sample = "full" if len(selected) == len(target) else "subset"
        for reader, rows in [("Submission", trial), ("Cuneiform Reader 1.0", ref)]:
            yield [scope, reader, "primary_only" if primary else "all", sample,
                   len(selected), len(target), *metrics(rows, selected)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores", type=Path, help="JSON written by score.pyz --details")
    ap.add_argument("output", type=Path, help="new comparison CSV")
    ap.add_argument("--primary-only", action="store_true", help="omit the 34 objects with extra envelope photographs")
    args = ap.parse_args()
    try:
        records = list(compare(json.loads(args.scores.read_bytes()), args.primary_only))
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(records)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        ap.error(str(exc))
