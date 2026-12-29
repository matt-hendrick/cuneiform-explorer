"""Assemble the installable research source from ../reader (the shared package) and this research/ folder.

Run from the research/ folder with any Python 3.12+ (standard library only):

    python tools/combine_sources.py --out build/combined [--replace]

Writes, into OUT, every file SHA256SUMS lists (the checksum list of the Reader 1.0 research source), plus that
list. Each path comes from research/ when it is here (or from the research path MOVED names for it), else from
../reader (at the same path, or at the reader path RENAMED names for it). A path both folders hold must differ
(README.md and pyproject.toml); the same bytes in both stops, as no file is stored twice. Every file written must
have the digest SHA256SUMS gives it, and OUT must end with exactly the listed files, so OUT is the research source
byte for byte. Any problem stops with exit status 1 and names the file. OUT must be absent or empty; --replace
first removes an OUT this tool wrote before (one holding the same SHA256SUMS) and refuses any other folder.

OUT is a uv project: from it, `uv sync --locked` installs the research environment."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

SUMS = "SHA256SUMS"
# research paths whose bytes are stored once, in ../reader, at another path
RENAMED = {
    "READER-NOTICE.md": "NOTICE.md",
    "benchmark/records/cdli_envelope_assets_2026.json": "benchmark/cdli_envelope_assets_2026.json",
    "benchmark/records/set_catalogue_v0.json": "benchmark/set_catalogue_v0.json",
    "benchmark/records/sign_names_v2.json": "benchmark/sign_names_v2.json",
    "scripts/release/READER.md": "README.md",
    "scripts/release/SCORING.md": "SCORING.md",
}
# research paths kept in this folder under another name (README.md here is the folder's own front page)
MOVED = {"README.md": "docs/research-source-README.md"}
SKIPPED = frozenset({"__pycache__", ".venv", ".pytest_cache", ".ruff_cache"})
EXTRAS = frozenset({"README.md", ".gitattributes", ".gitignore", "tools/combine_sources.py"})   # this folder's own
ROOT = Path(__file__).resolve().parents[1]


class CombineError(Exception):
    """A check failed; the message names the file."""


def digest(data: bytes) -> str:
    """The SHA-256 of DATA as hex."""
    return hashlib.sha256(data).hexdigest()


def tree_files(root: Path) -> dict[str, Path]:
    """{posix path: file} for every file under ROOT, cache folders skipped."""
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if SKIPPED.intersection(rel.parts) or not p.is_file():
            continue
        out[rel.as_posix()] = p
    return out


def sums(text: str) -> dict[str, str]:
    """{path: sha256} of a SHA256SUMS text ("<hex>  <path>" lines)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        sha, sep, path = line.partition("  ")
        if not sep or len(sha) != 64 or path in out:
            raise CombineError(f"{SUMS}: malformed or repeated line: {line!r}")
        out[path] = sha
    return out


def plan(research: Path, reader: Path) -> dict[str, Path]:
    """{combined path: source file}, every source checked against SHA256SUMS."""
    listed = sums((research / SUMS).read_text(encoding="utf-8"))
    known = {MOVED.get(p, p) for p in listed} | EXTRAS | {SUMS}
    stray = sorted(p for p in tree_files(research) if p.split("/")[0] != "build" and p not in known)
    if stray:
        raise CombineError(f"files in research/ that {SUMS} does not list: {stray}")
    out: dict[str, Path] = {SUMS: research / SUMS}
    for path, sha in sorted(listed.items()):
        here, there = research / MOVED.get(path, path), reader / RENAMED.get(path, path)
        if here.is_file() and there.is_file() and here.read_bytes() == there.read_bytes():
            raise CombineError(f"stored in both folders (one copy expected): {path}")
        src = here if here.is_file() else there
        if not src.is_file():
            raise CombineError(f"in neither folder: {path}")
        if digest(src.read_bytes()) != sha:
            raise CombineError(f"digest differs from {SUMS}: {path} (from {'research' if src == here else 'reader'}/)")
        out[path] = src
    return out


def prepare(out: Path, research: Path, *, replace: bool) -> None:
    """Make OUT an empty folder; with REPLACE, first remove an earlier combination (same SHA256SUMS) there."""
    if out.exists() and any(out.iterdir()):
        mine = (out / SUMS).is_file() and (out / SUMS).read_bytes() == (research / SUMS).read_bytes()
        if not (replace and mine):
            raise CombineError(f"{out} is not empty" + ("" if mine else " and was not written by this tool"))
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def combine(research: Path, reader: Path, out: Path, *, replace: bool) -> int:
    """Write the combined source to OUT and check it; return the number of files written."""
    files = plan(research, reader)
    prepare(out, research, replace=replace)
    for path, src in files.items():
        dst = out / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    written = tree_files(out)
    if set(written) != set(files):
        raise CombineError(f"{out} holds other files than {SUMS} lists")
    return len(written)


def main(argv: list[str] | None = None) -> int:
    """Combine; print the result or the problem (exit 1)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True, help="the folder to write the combined source into")
    ap.add_argument("--reader", type=Path, default=ROOT.parent / "reader", help="the reader/ folder (default: ../reader)")
    ap.add_argument("--root", type=Path, default=ROOT, help="the research/ folder (default: this tool's parent)")
    ap.add_argument("--replace", action="store_true", help="remove an earlier combination in OUT first")
    args = ap.parse_args(argv)
    try:
        n = combine(args.root.resolve(), args.reader.resolve(), args.out.resolve(), replace=args.replace)
    except CombineError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    print(f"OK: {n} files written to {args.out}; every file matches {SUMS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
