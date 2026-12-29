"""Extract verified eBL editions from the September 2023 snapshot (Zenodo 10018951)."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SHA256 = "4e970d8713315ca9559fb9dfd79956d5b19b1debb9941c22f8bed0339745d753"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "score.pyz"))
from prepare_references import REFERENCES, SOURCES, records  # noqa: E402
from metrics.atf import ebl_to_cdli as convert  # noqa: E402


def normalized(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def archived(path):
    if path.stat().st_size != 73854507:
        raise ValueError("Expected fragments.json from Zenodo 10018951 (73,854,507 bytes)")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Wrong snapshot SHA256. Use the unmodified fragments.json from Zenodo 10018951.")
    for row in json.loads(payload):
        yield row["_id"], row["atf"]


def verified(path):
    leads = {r["edition_id"]: r for r in records("reference_leads.csv", SOURCES) if r["edition_source"] == "eBL"}
    targets = {r["tablet_id"]: r["reference_sha256"] for r in records("reference_hashes.csv", REFERENCES)}
    seen = Counter()
    matches = {}
    for eid, text in archived(path):
        if eid not in leads:
            continue
        seen[eid] += 1
        r = leads[eid]
        raw = normalized(text)
        if hashlib.sha256(raw.encode()).hexdigest() != r["source_atf_sha256"]:
            continue
        converted = normalized(convert(raw, version="v1"))
        if hashlib.sha256(converted.encode()).hexdigest() != targets[r["tablet_id"]]:
            raise ValueError("Conversion mismatch. Keep score.pyz from the same kit.")
        matches[eid] = raw.encode()
    return {leads[eid]["tablet_id"]: raw for eid, raw in matches.items() if seen[eid] == 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original fragments.json")
    parser.add_argument("folder", type=Path, help="private output folder for verified ATF files")
    parser.add_argument("--remaining", type=Path, help="new CSV of JSON requests outside this archive")
    args = parser.parse_args()
    try:
        matches = verified(args.archive)
        if len(matches) != 574:
            raise ValueError("Unexpected coverage. Check the benchmark version.")
        if args.remaining:
            if args.remaining.exists():
                raise ValueError("Choose a new file for the remaining requests.")
            with (HERE / "response_files.csv").open(encoding="utf-8", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["tablet_id"] not in matches]
            if len(rows) != 1498:
                raise ValueError("Unexpected request count. Keep response_files.csv from this kit.")
        pending = {}
        for pid, raw in matches.items():
            target = args.folder / f"{pid}.atf"
            if target.exists():
                if target.read_bytes() != raw:
                    raise ValueError(f"{target} differs. Check the file or use a fresh folder.")
            else:
                pending[target] = raw
        args.folder.mkdir(parents=True, exist_ok=True)
        for target, raw in pending.items():
            with target.open("xb") as f:
                f.write(raw)
        if args.remaining:
            with args.remaining.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(f"Verified {len(matches)} editions. Wrote {len(pending)}. Keep these files private.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
