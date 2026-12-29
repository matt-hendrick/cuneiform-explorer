"""Turn directory of NabuOCR prediction JSON files into public sign-scorer inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

SURFACES = {"obverse", "reverse", "left", "right", "top", "bottom"}


def convert(raw, table, longest):
    surface = "obverse"
    lines = []
    misses = 0
    ignored = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("@"):
            if line[1:] in SURFACES:
                surface = line[1:]
            elif not line.startswith("@column"):
                ignored += 1
            continue
        signs = []
        for word in line.split():
            pos = 0
            while pos < len(word):
                for end in range(min(len(word), pos + longest), pos, -1):
                    sign = table.get(word[pos:end])
                    if sign is not None:
                        signs.append(sign)
                        pos = end
                        break
                else:
                    pos += 1
                    misses += 1
                    signs.append("x")
        lines.append({"surface": surface, "atf": " ".join(signs)})
    return lines, misses, ignored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("benchmark", type=Path, help="Extracted benchmark folder")
    cli.add_argument("raw", type=Path, help="One {tablet_id}.json per tablet with pid and text fields")
    cli.add_argument("submission", type=Path)
    cli.add_argument("--archive", action="store_true", help="Only Ur III and Old Babylonian")
    args = cli.parse_args()
    sys.path.insert(0, str(args.benchmark / "score.pyz"))
    from metrics.atf import to_ascii

    blob = (args.benchmark / "f42beeef4037ba3b-ogsl-sl.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != "f42beeef4037ba3b8b970a6ccbfba64140f2e202a13edf1da7f75c88ab42873b":
        raise ValueError("Wrong OGSL version")
    table = {}
    for name, record in json.loads(blob)["signs"].items():
        if isinstance(record, dict) and record.get("utf8"):
            table.setdefault(record["utf8"], to_ascii(name))
    longest = max(map(len, table))
    predictions = []
    misses = ignored = 0
    with (args.benchmark / "tablets.csv").open(encoding="utf-8", newline="") as roster:
        for row in csv.DictReader(roster):
            if row["scored"] != "yes" or (args.archive and row["code"] not in ("ob", "ur3")):
                continue
            pid = row["tablet_id"]
            if Path(pid).name != pid or pid in ("", ".", ".."):
                raise ValueError("Unsafe ID")
            raw = json.loads((args.raw / f"{pid}.json").read_bytes())
            if raw.get("pid") != pid:
                raise ValueError(f"Wrong tablet {pid}")
            lines, unknown, markers = convert(raw["text"], table, longest)
            misses += unknown
            ignored += markers
            predictions.append({"pid": pid, "lines": lines})
    if len(predictions) != (759 if args.archive else 2629):
        raise ValueError("Incorrect number of scored predictions")
    args.submission.write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
    print(f"Converted {len(predictions)} tablets, {misses} unmapped characters, {ignored} other headers")


if __name__ == "__main__":
    main()
