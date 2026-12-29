"""CPU checks of the reader/ subtree that need no models, photos or private data.

Run from the reader/ subtree root after `uv sync --locked --no-default-groups --group portable --group dev`:
`uv run --no-sync pytest tests -p no:cacheprovider`."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from cuneiform.paths import portable_source

ROOT = Path(__file__).resolve().parents[1]


def test_reader_source_manifest_verifies() -> None:
    """The Reader's own source check (run before every read) accepts this tree, the staging files included."""
    got = portable_source.verify(ROOT)
    assert got["dirty"] is False


def test_reader_source_manifest_rejects_a_changed_file(tmp_path: Path) -> None:
    """A copy with one module changed by a byte fails the Reader's source check, naming the file."""
    for rel in ("pyproject.toml", "uv.lock", "README.md", "SCORING.md", portable_source.MANIFEST):
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    for folder in ("src/cuneiform", "scripts", "benchmark", "tools/viewer"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                dst = tmp_path / p.relative_to(ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(p.read_bytes())
    portable_source.verify(tmp_path)
    target = tmp_path / "src/cuneiform/score.py"
    target.write_bytes(target.read_bytes() + b"\n")
    try:
        portable_source.verify(tmp_path)
    except ValueError as e:
        assert "src/cuneiform/score.py" in str(e)
    else:
        raise AssertionError("a changed module passed the source check")


def test_cli_help_runs_without_torch() -> None:
    """The `cuneiform` command starts on the torch-free install and lists its commands."""
    r = subprocess.run([sys.executable, "-m", "cuneiform.portable.cli", "--help"], capture_output=True, text=True,
                       check=False, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    for command in ("setup", "read", "info", "viewer"):
        assert command in r.stdout
