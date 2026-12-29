"""Read verified photos with Cuneiform Reader 1.0."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    result = {r["tablet_id"]: r for r in data}
    require(data and len(result) == len(data), f"Empty or duplicate IDs in {path}")
    return result


def batches(inventory, period, envelopes=None):
    extras = rows(Path(__file__).with_name("envelope_photos.csv")) if envelopes else {}
    pairs = []
    roster = rows(Path(__file__).with_name("tablets.csv"))
    files = rows(inventory)
    require(roster.keys() == files.keys(), "Use the complete inventory from check_photos.py")
    groups = defaultdict(list)
    for pid, item in roster.items():
        entry = files[pid]
        code = item["code"]
        require(all(item[k] == entry[k] for k in ("code", "scored", "e24_extra_envelope")), pid)
        require(entry["status"] in ("exact", "rebuilt", "missing", "different"), pid)
        if period and code != period:
            continue
        paired = item["e24_extra_envelope"] == "yes"
        if item["scored"] != "yes" or (paired and not envelopes):
            continue
        if entry["status"] in ("exact", "rebuilt"):
            path = Path(entry["verified_path"]).resolve(strict=True)
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            require(digest == item["input_sha256"], f"File changed for {pid}")
            if paired:
                extra = extras[pid]
                require(extra["code"] == code and re.fullmatch("P[0-9]+", pid), pid)
                photo = (envelopes / f"{pid}_e.jpg").resolve(strict=True)
                with photo.open("rb") as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
                require(sha == extra["input_sha256"] and sha != digest, f"Wrong envelope for {pid}")
                pairs.append((code, f"env-{pid}", [(pid, digest, path)], (photo, sha)))
            else:
                groups[code].append((pid, digest, path))
    require(groups or pairs, "No matched, scored photographs for this selection")
    for code, photos in groups.items():
        for index in range(0, len(photos), 12):
            yield code, str(index // 12 + 1), photos[index:index + 12], None
    yield from pairs


def collect(folder, code, group, extra=None):
    mark = json.loads((folder / "portable.json").read_bytes())
    require(mark["period"] == code and mark["run"] == folder.name and not mark["envelope"]["candidates"]
            and mark["release"]["model"] == "Cuneiform Reader-1.0"
            and mark["engine"]["engine"] == "onnx" and mark["device"] == "cpu", f"Unexpected run {folder}")
    local = {x["id"]: x["sha256"] for x in mark["inputs"] if x["kind"] == "file"}
    require(len(local) == len(mark["inputs"]) == len(group)
            and set(local.values()) == {d for _, d, _ in group}, f"Input mismatch for {folder}")
    chosen = mark["envelope"].get("local")
    if extra:
        require(chosen and chosen["sha256"] == extra[1] and chosen["tablet"] in local,
                f"Envelope mismatch for {folder}")
    else:
        require(chosen is None, f"Unexpected envelope for {folder}")
    result = {d: [] for d in local.values()}
    with (folder / "read.tsv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        require(reader.fieldnames[:5] == ["tablet", "surface", "column", "line", "signs"], "Unexpected TSV")
        for row in reader:
            require(row["surface"] and row["signs"].strip(), "Invalid line")
            result[local[row["tablet"]]].append({"surface": row["surface"], "atf": row["signs"]})
    import duckdb
    with duckdb.connect(config={"threads": 1}) as db:
        raw = db.execute('SELECT pid,line,surface,atf,extra FROM read_parquet(?) ORDER BY pid,line NULLS FIRST',
                         [str(folder / "preds.parquet")]).fetchall()
    grouped = defaultdict(list)
    for pid, *line in raw:
        grouped[pid].append(line)
    require(grouped.keys() == local.keys(), "Missing or extra predictions")
    for key, digest in local.items():
        header, *records = grouped[key]
        require(header[0] is None and json.loads(header[3])["image"]["sha256"] == digest, key)
        require([(n, s, t) for n, s, t, _ in records] ==
                [(n, r["surface"], r["atf"]) for n, r in enumerate(result[digest])], f"Truncated output for {key}")
    return [{"pid": pid, "lines": result[d]} for pid, d, _ in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--period", help="one code from tablets.csv (default all verified periods)")
    parser.add_argument("--prefix", default="bench", help="new run prefix or reuse completed batches")
    parser.add_argument("--envelopes", type=Path, help="folder of Pxxxxxx_e.jpg files for matched envelope tablets")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new output file")
    require(re.fullmatch("[A-Za-z0-9-]+", args.prefix), "Invalid prefix")
    groups = batches(args.inventory, args.period, args.envelopes)
    home = Path(os.environ.get("CUNEIFORM_HOME") or "~/.cuneiform").expanduser().resolve()
    out = []
    for code, suffix, group, extra in groups:
        name = f"{args.prefix}-{code}-{suffix}"
        folder = home / "runs" / name
        print(f"{name} ({len(group)} tablets)", flush=True)
        if not (folder / "portable.json").is_file():
            subprocess.run([sys.executable, "-P", "-m", "cuneiform.portable.cli", "read",
                            "--home", str(home), "--local-only", "--period", code, "--name", name,
                            "--device", "cpu", "--engine", "onnx", "--threads", "1", "--no-words",
                            *(["--envelope", str(extra[0])] if extra else []),
                            *(str(p) for _, _, p in group)], check=True)
        out.extend(collect(folder, code, group, extra))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"{len(out)} tablets written, including {sum(not r['lines'] for r in out)} blank readings")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error, subprocess.CalledProcessError) as exc:
        sys.exit(f"Cannot complete the read. {exc}")
