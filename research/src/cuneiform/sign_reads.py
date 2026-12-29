"""Pinned sign-only release settings for added periods (I-699).

A snapshot maps each period to {reader_sha1, read}. The latter holds every read entry
in recipe format, with no training settings, record sets or inherited defaults.
Only release commands opt in. Nothing here registers a benchmark model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import TYPE_CHECKING, Any

from . import recipefile as RF, runwords


if TYPE_CHECKING:
    from pathlib import Path


def _validate(period: str, row: dict[str, Any]) -> None:
    from .recipe import lm_version

    if (error := runwords.sign_only_problem(period)) is not None:
        raise ValueError(error)
    if set(row) != {"reader_sha1", "read"} or not re.fullmatch("[a-f0-9]{40}", str(row["reader_sha1"])):
        raise ValueError(f"{period}: expected read settings and a pinned reader_sha1")
    read = row["read"]
    if not isinstance(read, dict) or set(read) != {k for k, d in RF.KEYS.items() if d.side == "read"}:
        raise ValueError(f"{period}: expected exactly the recipe read keys")
    _entries(period, read)
    for key in ("MODEL", "LM_PATH"):
        path = read[key]["value"]
        if not path.startswith("data/") or "\\" in path or ":" in path or set(path.split("/")) & {"", ".", ".."}:
            raise ValueError(f"{period}: expected {key} under data/")
    lm = read["LM_PATH"]
    if "sha1" not in lm or lm_version(lm["value"]) != read["LM_VERSION"]["value"]:
        raise ValueError(f"{period}: pin LM_PATH and use its filename version as LM_VERSION")


def _entries(period: str, read: dict[str, Any]) -> None:
    for key, entry in read.items():
        errors = RF.entry_problems(key, entry, top=False)
        if errors:
            raise ValueError(f"{period} {key}: {errors}")
        value = entry["value"]
        if key in {"COLUMNS", "CROP_ROUTE"}:
            if value is not None and (period, key, value) != ("ed3", "COLUMNS", "width"):
                raise ValueError(f"{period}: {key} incompatible with the live portable route")
        elif value is None or (RF.KEYS[key].kind == "float" and not math.isfinite(float(value))):
            raise ValueError(f"{period}: missing or invalid {key}")


def load(path: Path, digest: str | None = None) -> dict[str, Any]:
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path}: sign-only settings changed")
    rows = json.loads(raw)
    if not isinstance(rows, dict) or not rows:
        raise ValueError(f"{path}: expected sign-only periods")
    for period, row in rows.items():
        if not isinstance(row, dict):
            raise ValueError(f"{period}: expected a sign-only settings object")
        _validate(period, row)
    return rows


def extend(rec: dict[str, Any], rows: dict[str, Any]) -> dict[str, Any]:
    if overlap := rows.keys() & rec["periods"].keys():
        raise ValueError(f"sign-only settings would replace benchmark periods {sorted(overlap)}")
    added = {p: {"read": row["read"], "train": None} for p, row in rows.items()}
    return {**rec, "periods": {**rec["periods"], **added}}


def verify(period: str, row: dict[str, Any], data: Path) -> None:
    """Verify selected local assets before bundling or using GPU time."""
    from . import engines, evalsets, lmbuild, periods, unread
    from .reader import decode

    read = row["read"]
    model = data / read["MODEL"]["value"].removeprefix("data/")
    if unread.reader_sha1(model) != row["reader_sha1"]:
        raise ValueError(f"{period}: weights or vocabulary changed")
    lm = data / read["LM_PATH"]["value"].removeprefix("data/")
    if engines.sha1_file(lm) != read["LM_PATH"]["sha1"]:
        raise ValueError(f"{period}: {lm} differs from the recipe")
    build = decode.load_lm(str(lm)).build
    if {p.strip() for p in build["period"].split(",")} != set(periods.get(period).cdli):
        raise ValueError(f"{period}: wrong sign LM period for {lm}")
    if lmbuild.lm_gold_parse(lm, build) != read["GOLD_PARSE"]["value"]:
        raise ValueError(f"{period}: wrong gold parse for {lm}")
    evalsets.read_lm_sources(lm, build)
