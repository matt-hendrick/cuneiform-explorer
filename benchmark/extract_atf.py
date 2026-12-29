"""Extract a verified single-record CDLI or eBL JSON response into an edition folder."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def extract(pid, payload, leads):
    with leads.open(encoding="utf-8-sig", newline="") as f:
        matches = [r for r in csv.DictReader(f) if r["tablet_id"] == pid]
    if len(matches) != 1 or Path(pid).name != pid or pid in (".", ".."):
        raise ValueError("Supply a tablet_id from reference_leads.csv")
    row = matches[0]
    if row["edition_source"] == "CDLI 2026":
        if isinstance(payload, list) and len(payload) == 1:
            payload = payload[0]
        revision = row["cdli_inscription"].rsplit("/", 1)[-1]
        if (not isinstance(payload, dict) or str(payload.get("id")) != revision
                or str(payload.get("artifact_id")) != str(int(row["edition_id"].removeprefix("P")))):
            raise ValueError("Expected the listed CDLI inscription revision for this tablet")
    elif row["edition_source"] != "eBL":
        raise ValueError("Only CDLI 2026 and eBL JSON are supported")
    if not isinstance(payload, dict) or not isinstance(payload.get("atf"), str):
        raise ValueError("Expected a JSON object with an atf string")
    raw = payload["atf"].replace("\r\n", "\n").replace("\r", "\n").strip("\n").encode()
    # CBS.12841, seal 7. The public edition restarts numbering on that seal.
    if pid == "P267442" and hashlib.sha256(raw).hexdigest() == (
        "7350f6d74f2a02d4c34d34abc95b9c858ee6d8a4937fecc3584d7c1a05e235c6"
    ):
        head, sep, tail = raw.partition(b"@seal 7\n")
        for old, new in [(b"1.", b"15."), (b"2.", b"16."), (b"3.", b"17.")]:
            tail = b"\n".join(new + line[len(old):] if line.startswith(old) else line
                               for line in tail.split(b"\n"))
        raw = head + sep + tail
        print("P267442: restored the benchmark line numbers on seal 7.", file=sys.stderr)
    if hashlib.sha256(raw).hexdigest() != row["source_atf_sha256"]:
        raise ValueError("Source ATF differs. Check the edition ID and revision.")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tablet_id")
    parser.add_argument("response", type=Path, help="saved JSON response")
    parser.add_argument("editions", type=Path, help="folder for verified ATF")
    args = parser.parse_args()
    try:
        data = json.loads(args.response.read_bytes())
        raw = extract(args.tablet_id, data, Path(__file__).with_name("reference_leads.csv"))
        args.editions.mkdir(exist_ok=True)
        output = args.editions / (args.tablet_id + ".atf")
        with output.open("xb") as f:
            f.write(raw)
        print(f"Verified {output}")
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
