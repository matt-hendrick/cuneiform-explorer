"""Extract the 557 verified August 2022 CDLI editions from a local dump. No network access."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

DUMP = "2896ec253767fa07fcaa5424af6fc25d6a047dc30b99c95f99d57ce75384d836"
LEADS = "11976b3e4c3c68e7432112ffb896d83c35476619fa2d6eaa34ab4498f7444743"


def targets():
    raw = Path(__file__).with_name("reference_leads.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEADS:
        raise ValueError("Use reference_leads.csv from this benchmark archive.")
    rows = csv.DictReader(raw.decode("utf-8").splitlines())
    return {r["tablet_id"]: r["source_atf_sha256"] for r in rows if r["edition_source"] == "CDLI 2022"}


def verified_records(dump):
    expected = targets()
    if not dump.is_file() or dump.stat().st_size != 86_897_831:
        raise ValueError("Expected the 86,897,831-byte August 2022 dump. Check for a Git LFS pointer.")
    raw = dump.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DUMP:
        raise ValueError(f"Wrong dump SHA256. Expected {DUMP}. Use the original download.")
    found = {}
    for match in re.finditer(rb"(?m)^&(P[0-9]{6})\b", raw):
        pid = match[1].decode("ascii")
        if pid not in expected:
            continue
        if pid in found:
            raise ValueError(f"Duplicate record for {pid}.")
        end = raw.find(b"\n&", match.end())
        record = raw[match.start():end] if end != -1 else raw[match.start():]
        text = record.replace(b"\r\n", b"\n").replace(b"\r", b"\n").strip(b"\n")
        if hashlib.sha256(text).hexdigest() != expected[pid]:
            raise ValueError(f"{pid} differs from the expected source ATF.")
        found[pid] = text
    missing = expected.keys() - found.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} records, including {min(missing)}.")
    return found


def extract(dump, folder):
    if folder.is_symlink() or folder.is_junction() or (
        folder.exists() and (not folder.is_dir() or any(folder.iterdir()))
    ):
        raise ValueError("Use a new or empty private folder.")
    records = verified_records(dump)
    folder.mkdir(mode=0o700, exist_ok=True)
    for pid, raw in records.items():
        with (folder / f"{pid}.atf").open("xb") as output:
            output.write(raw)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path, help="original cdliatf_unblocked.atf file")
    parser.add_argument("folder", type=Path, help="new or empty private folder for source ATFs")
    args = parser.parse_args()
    try:
        count = extract(args.dump, args.folder)
        print(f"Verified and extracted {count} CDLI 2022 editions. Keep the files private.")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

