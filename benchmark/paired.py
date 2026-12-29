"""Paired differences from the public photo benchmark. Requires Python 3.12 and NumPy.
Run python paired.py benchmark-v1-public.zip paired.tsv
"""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

NAMES = {
    "ob-face-05": "Old Babylonian specialist",
    "nb-face-02": "Neo-Babylonian specialist",
    "ur3-face-12d": "Ur III specialist",
    "mb-face-09": "Middle Babylonian specialist",
    "na-face-01": "Neo-Assyrian specialist",
    "mp-face-01o": "Four-period reader adapted to Old Babylonian",
    "mp-face-01m": "Four-period reader adapted to Middle Babylonian",
    "mp-face-01n": "Four-period reader adapted to Neo-Babylonian",
    "mp-face-30": "Five-period reader",
    "mp-face-472b79": "Ten-period adaptation · 2 training passes",
    "mp-face-713b79e4": "Ten-period adaptation · 4 training passes",
    "E24": "Reader 1.0",
    "eBL DETR + DBSCAN": "eBL detector + DBSCAN",
    "NabuOCR": "NabuOCR",
    "TRACCERR v4 Q6_K (T2)": "TRACCERR · published prompt",
    "TRACCERR v4 Q6_K (custom)": "TRACCERR · custom prompt",
    "W": "Five-period reader",
    "mp-face-717s79e24": "Reader 1.0"
}
CONTROL = "E24"
DRAWS = 20000
SEED = 437
FIELDS = "edits visible signs wrong recovered exact eligible".split()
METRICS = ("SER", "F1", "exact_rate")
PERIODS = set("ur3 nb na mb ob oa oakk lb ed3 ach".split())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(z, name):
    with io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="," if name.endswith(".csv") else "\t")


def read_kit(z):
    hashes = dict(line.split("  ", 1)[::-1] for line in z.read("SHA256SUMS").decode().splitlines())
    for key in ("tablets.csv", "counts.tsv", "line_results.tsv", "summary.json"):
        with z.open(key) as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == hashes[key], f"Changed {key}")
    roster = {}
    for r in records(z, "tablets.csv"):
        if r["scored"] != "yes":
            continue
        p = r["tablet_id"]
        check(p not in roster, "Duplicate tablet")
        roster[p] = r["code"]
    check(len(roster) == 2629 and set(roster.values()) == PERIODS, "Expected v1 roster")
    data = {}
    for r in records(z, "counts.tsv"):
        p = r["tablet_id"]
        table = data.setdefault(r["system"], {})
        check(p not in table and roster.get(p) == r["code"], "Unexpected or duplicate tablet")
        table[p] = r
    check(
        CONTROL in data and len(data) > 1 and all(d.keys() == roster.keys() for d in data.values()),
        "Incomplete comparison",
    )
    systems = [CONTROL] + sorted(data.keys() - {CONTROL})
    for table in data.values():
        for p, r in table.items():
            check(
                all(r[k] == data[CONTROL][p][k] for k in ("refs", "visible", "eligible", "cohort")),
                "Unmatched denominators",
            )
            check(
                all(int(r[k]) >= 0 for k in FIELDS)
                and int(r["wrong"]) <= int(r["signs"])
                and int(r["recovered"]) <= int(r["visible"]),
                "Invalid counts",
            )
    # Bit masks preserve row identities without keeping the full line table in memory.
    masks = {s: {p: [0, 0, 0] for p in roster} for s in systems}
    for r in records(z, "line_results.tsv"):
        p = r["tablet_id"]
        check(r["code"] == roster[p], "Unmatched period")
        i = int(r["reference_row"])
        check(0 <= i < 100000, "Invalid line number")
        bit = 1 << i
        m = masks[r["system"]][p]
        check(
            not m[0] & bit
            and r["status"] in {"exact", "ineligible", "other", "missing", "substitution", "deletion", "insertion"},
            "Duplicate or invalid line",
        )
        m[0] |= bit
        if r["status"] != "ineligible":
            m[1] |= bit
        if r["status"] == "exact":
            m[2] |= bit
    for s, table in data.items():
        for p, r in table.items():
            m = masks[s][p]
            base = masks[CONTROL][p]
            check(
                m[:2] == base[:2] and [x.bit_count() for x in m] == [int(r[k]) for k in ("refs", "eligible", "exact")],
                "Different lines or counts",
            )
            check((m[2] & base[2]).bit_count() == int(r["exact_both"]), "Inconsistent shared exact lines")
    return roster, systems, data, json.loads(z.read("summary.json"))


def rates(a):
    edits, v, s, w, m, t, e = np.moveaxis(a, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.divide(s - w, s, out=np.zeros_like(s, dtype=float), where=s != 0)
        r = m / v
        f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) != 0)
        return np.stack([edits / v, f, t / e], axis=-1)


def bootstrap(values, rng):
    n = len(values)
    boot = np.empty((DRAWS, *values.shape[1:]), dtype=np.float64)
    flat = values.reshape(n, -1).astype(np.float64)
    for start in range(0, DRAWS, 250):
        sample = rng.multinomial(n, np.full(n, 1 / n), size=250)
        boot[start : start + 250] = (sample.astype(np.float64) @ flat).reshape(250, *values.shape[1:])
    return boot


def value(x):
    return round(float(x), 7) if np.isfinite(x) else "NA"


def emit(scope, systems, summary, n, total, common, sample):
    points = rates(total)
    draws = rates(sample)
    check(summary.keys() == set(systems), "Summary systems differ")
    for i, s in enumerate(systems):
        check(
            n == summary[s]["n"] and all(summary[s][k] == total[i, j] for j, k in enumerate(FIELDS)),
            "Summary totals differ",
        )
        check(
            np.allclose(points[i], [summary[s][k] for k in ("ser", "f1", "line_recall")], rtol=0, atol=1e-7),
            "Summary metrics differ",
        )
        if i == 0:
            continue
        x = total[i, 5]
        y = total[0, 5]
        b = common[i]
        line = dict(
            model_name=NAMES[s],
            baseline_name=NAMES[CONTROL],
            period=scope,
            model=s,
            baseline=CONTROL,
            tablets=n,
            eligible=total[i, 6],
            exact=x,
            baseline_exact=y,
            both=b,
            gains=x - b,
            losses=y - b,
            net=x - y,
        )
        for j, k in enumerate(METRICS):
            delta = draws[:, i, j] - draws[:, 0, j]
            valid = delta[np.isfinite(delta)]
            line[k] = value(points[i, j])
            line[k + "_baseline"] = value(points[0, j])
            line[k + "_delta"] = value(points[i, j] - points[0, j])
            line[k + "_draws"] = len(valid)
            line[k + "_lo"], line[k + "_hi"] = (
                map(value, np.percentile(valid, [2.5, 97.5])) if len(valid) else ("NA", "NA")
            )
        yield line


def evaluate(roster, systems, data, summary):
    rng = np.random.default_rng(SEED)
    pool = {}
    per = []
    for code in sorted(PERIODS):
        ids = sorted(p for p, c in roster.items() if c == code)
        values = np.array([[[int(data[s][p][k]) for k in FIELDS] for s in systems] for p in ids], dtype=np.int64)
        total = values.sum(axis=0)
        both = np.array([sum(int(data[s][p]["exact_both"]) for p in ids) for s in systems])
        boot = bootstrap(values, rng)
        per.extend(emit(code, systems, summary[code], len(ids), total, both, boot))
        for name in ("explorer9", "all10"):
            if name == "explorer9" and code == "ed3":
                continue
            if name not in pool:
                pool[name] = [0, np.zeros_like(total), np.zeros_like(both), np.zeros_like(boot)]
            for i, a in enumerate((len(ids), total, both, boot)):
                pool[name][i] += a
    return [r for key in ("explorer9", "all10") for r in emit(key, systems, summary[key], *pool[key])] + per


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with ZipFile(args.archive) as z:
        rows = evaluate(*read_kit(z))
    with args.out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "matched comparisons written to", args.out)


if __name__ == "__main__":
    main()
