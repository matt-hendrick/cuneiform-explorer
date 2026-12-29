"""Verify saved CDLI 2026 and eBL JSON and extract matching ATF files offline."""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def batch(responses, editions):
    # Python -I excludes the script directory. Reuse the two bundled helpers.
    sys.path.insert(0, str(HERE))
    from extract_atf import extract
    from prepare_references import SOURCES, records

    leads = HERE / "reference_leads.csv"
    expected = {
        row["tablet_id"]
        for row in records(leads.name, SOURCES)
        if row["edition_source"] in ("CDLI 2026", "eBL")
    }
    inputs = sorted(p for p in responses.iterdir() if p.suffix.lower() == ".json")
    if not inputs:
        raise ValueError("No JSON files. Save responses as <tablet_id>.json in the input folder.")
    pending = {}
    seen = set()
    errors = reused = 0
    for path in inputs:
        pid = path.stem
        try:
            if pid not in expected:
                raise ValueError("Use the CDLI 2026 or eBL tablet_id from reference_leads.csv.")
            if pid in seen:
                raise ValueError("Duplicate tablet ID. Keep one JSON response per tablet.")
            seen.add(pid)
            raw = extract(pid, json.loads(path.read_bytes()), leads)
            target = editions / f"{pid}.atf"
            if target.exists():
                if target.read_bytes() != raw:
                    raise ValueError(f"{target} differs. Check the file or use a fresh output folder.")
                reused += 1
            else:
                pending[target] = raw
        except (ValueError, OSError, RecursionError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            errors += 1
    print(f"JSON present for {len(seen)} of {len(expected)} tablets. "
          f"Missing {len(expected - seen)}. Errors {errors}.")
    if errors:
        raise ValueError("No files written. Resolve the errors or move those responses out and retry.")
    editions.mkdir(parents=True, exist_ok=True)
    for target, raw in pending.items():
        with target.open("xb") as f:
            f.write(raw)
    print(f"Verified {len(seen)}. Wrote {len(pending)}. Reused {reused}. Keep these editions private.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path, help="folder of <tablet_id>.json responses")
    parser.add_argument("editions", type=Path, help="private folder for verified ATF files")
    args = parser.parse_args()
    try:
        batch(args.responses, args.editions)
    except (ImportError, ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
