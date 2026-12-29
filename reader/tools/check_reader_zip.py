"""Check that this reader/ folder reproduces the Reader 1.0 source download (reader.zip) byte for byte.

Run from the reader/ folder with any Python 3.12+ (standard library only):

    python tools/check_reader_zip.py                        # against portable-source.json
    python tools/check_reader_zip.py --zip PATH/reader.zip  # also against the download itself

Without --zip: every file portable-source.json lists (its "files" and "notices") must be here with that SHA-256, and
no other file may be here but this folder's own (EXTRAS; caches aside). Those files and portable-source.json are the
whole download; portable-source.json itself is checked only with --zip. With --zip, the download's SHA-256 must also be READER_ZIP_SHA256, its members must be exactly those
files, and each member's bytes must equal the file at the same path here. Any difference stops with exit status 1
and names the file."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

READER_ZIP_SHA256 = "d23ba4452758639425d4d10d70233cec2135cdbe27d434e7a0f06a72bd45bd37"
SOURCE = "portable-source.json"
EXTRAS = frozenset({".gitattributes", "tools/check_reader_zip.py", "tests/test_reader_source.py"})   # this folder's own
SKIPPED = frozenset({"__pycache__", ".venv", ".pytest_cache", ".ruff_cache"})
ROOT = Path(__file__).resolve().parents[1]


def digest(data: bytes) -> str:
    """The SHA-256 of DATA as hex."""
    return hashlib.sha256(data).hexdigest()


def listed(root: Path) -> dict[str, str]:
    """{path: sha256} of every file of the download but portable-source.json itself."""
    doc = json.loads((root / SOURCE).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for section in ("files", "notices"):
        for path, sha in doc[section].items():
            if not isinstance(path, str) or not isinstance(sha, str):
                raise SystemExit(f"{SOURCE}: malformed {section} entry {path!r}")
            out[path] = sha
    return out


def check_tree(root: Path) -> list[str]:
    """The problems of ROOT against its portable-source.json (empty: none)."""
    want = listed(root)
    problems = [f"missing: {p}" for p in sorted(want) if not (root / p).is_file()]
    problems += [f"changed: {p}" for p in sorted(want)
                 if (root / p).is_file() and digest((root / p).read_bytes()) != want[p]]
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not SKIPPED.intersection(rel.parts) and rel.as_posix() not in {*want, SOURCE, *EXTRAS}:
            problems.append(f"not part of the download: {rel.as_posix()}")
    return problems


def check_zip(root: Path, zip_path: Path) -> list[str]:
    """The problems of ROOT against the download ZIP_PATH (empty: none)."""
    got = digest(zip_path.read_bytes())
    if got != READER_ZIP_SHA256:
        return [f"{zip_path.name}: SHA-256 {got}, expected {READER_ZIP_SHA256}"]
    want = {*listed(root), SOURCE}
    problems: list[str] = []
    with zipfile.ZipFile(zip_path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        if len(names) != len(set(names)):
            problems.append("duplicate member names in the download")
        problems += [f"download member not listed: {n}" for n in sorted(set(names) - want)]
        problems += [f"listed file absent from the download: {n}" for n in sorted(want - set(names))]
        for n in sorted(set(names) & want):
            local = root / n
            if not local.is_file() or local.read_bytes() != z.read(n):
                problems.append(f"differs from the download: {n}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Run the checks; print each problem and return 1 on any, else 0."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--zip", type=Path, help="the Reader 1.0 source download (reader.zip) to compare byte for byte")
    ap.add_argument("--root", type=Path, default=ROOT, help="the reader/ folder (default: this tool's parent)")
    args = ap.parse_args(argv)
    problems = check_tree(args.root)
    if args.zip is not None:
        problems += check_zip(args.root, args.zip)
    for p in problems:
        print(p, file=sys.stderr)
    if problems:
        print(f"FAILED: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    n = len(listed(args.root)) + 1
    print(f"OK: all {n} files of the download reproduced byte for byte" + (" (checked against the ZIP)" if args.zip else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
