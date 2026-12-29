"""Check local source ATFs and prepare a private reference file for score.pyz."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = "11976b3e4c3c68e7432112ffb896d83c35476619fa2d6eaa34ab4498f7444743"
REFERENCES = "035c23b35eedfe16eebba37f1aee8847133ea68a51db4094614dd6db140e3cc6"


def records(name, checksum):
    data = (HERE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"{name} differs from the supplied version")
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def checked(text, checksum, pid, stage):
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != checksum:
        raise ValueError(f"{pid} differs at {stage}. Check edition ID, revision and transcription conventions.")
    return text


def prepare(folder, partial, convert):
    if not folder.is_dir():
        raise ValueError("Supply a directory of source ATF files")
    leads = records("reference_leads.csv", SOURCES)
    hashes = records("reference_hashes.csv", REFERENCES)
    targets = {r["tablet_id"]: r["reference_sha256"] for r in hashes}
    rows = [r for r in leads if r["tablet_id"] in targets]
    available = {f.stem: f for f in folder.glob("*.atf")}
    unknown = available.keys() - targets.keys()
    if unknown:
        raise ValueError(f"Unexpected ATF files, including {sorted(unknown)[0]}. Name files by tablet_id.")
    missing = [r for r in rows if r["tablet_id"] not in available]
    if missing:
        by_period = Counter(r["code"] for r in missing)
        print(f"Missing {len(missing)} sources by period: {dict(sorted(by_period.items()))}", file=sys.stderr)
    if not available:
        raise ValueError("No matching source files")
    items = []
    for row in rows:
        pid = row["tablet_id"]
        if pid not in available:
            continue
        text = checked(available[pid].read_bytes().decode("utf-8"), row["source_atf_sha256"], pid, "source")
        if row["edition_source"] == "eBL":
            text = convert(text, version="v1")
        text = checked(text, targets[pid], pid, "conversion")
        items.append(dict(pid=pid, period=row["code"], atf=text))
    if missing and not partial:
        raise ValueError(f"Missing {missing[0]['tablet_id']}.atf and possibly others. Use --partial for a subset.")
    return {"task": "cuneiform-reader-v1", "items": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="one UTF-8 <tablet_id>.atf file per scored tablet")
    parser.add_argument("output", type=Path, help="new private JSON file")
    parser.add_argument("--partial", action="store_true", help="allow absent files, still reject mismatches")
    args = parser.parse_args()
    try:
        archive = HERE / "score.pyz"
        if not archive.is_file():
            raise ValueError("Keep score.pyz beside this helper")
        sys.path.insert(0, str(archive))
        from metrics.atf import ebl_to_cdli

        packet = prepare(args.folder, args.partial, ebl_to_cdli)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(packet, out, ensure_ascii=False)
        print(f"Verified {len(packet['items'])} of 2629 scored references. Keep this output private.")
    except (OSError, ImportError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
