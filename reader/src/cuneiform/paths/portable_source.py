"""Identify a portable source distribution without Git (I-688).

The release checksum authenticates the download against the published digest. The manifest
detects local changes after extraction. It cannot establish the publisher's identity.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

MANIFEST = "portable-source.json"


def verify(root: Path) -> dict[str, Any]:
    """Hash the installed tree, never opening a path supplied by the manifest."""
    raw = (root / MANIFEST).read_bytes()
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("files"), dict):
        raise ValueError("unknown portable source manifest")
    commit = doc.get("commit")
    if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid portable source commit")
    paths = _files(root)
    expected = doc["files"]
    for path in paths:
        key = path.relative_to(root).as_posix()
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(key):
            raise ValueError(f"unexpected or changed portable source file: {key}")
    if len(paths) != len(expected):
        raise ValueError("missing portable source file")
    return {"commit": commit, "dirty": False, "diff_sha1": None, "changed": [],
            "portable_source_sha256": hashlib.sha256(raw).hexdigest()}


def _files(root: Path) -> list[Path]:
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for name in ("README.md", "SCORING.md"):
        guide = root / name
        if guide.is_file() or guide.is_symlink():  # Older distributions can lack either guide.
            paths.append(guide)
    for name in ("src/cuneiform", "scripts", "benchmark", "tools/viewer"):
        folder = root / name
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"missing or linked source folder: {name}")
        for path in folder.rglob("*"):
            if "__pycache__" in path.parts:
                continue
            if path.is_symlink():
                raise ValueError(f"linked source file: {path}")
            if path.is_file():
                paths.append(path)
    return paths
