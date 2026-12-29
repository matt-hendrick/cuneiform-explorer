"""I-541. Extra measured texts for two sign LMs. Exclusions still come from the production guard.

F-0598 compared r2's input variants to the actual converter v2 training texts. Pin the complete
effective (id, ATF) set, including CDLI. An ID match alone misses W.20030.110's changed numerals.
The supplemental evidence applies only to the pool check, never to evaluation or source exclusions.
"""
from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import time

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

TABLE = "derived/i541_v7_candidates/frozen_relatives_v6_candidate_v7parse_r2.json"
TABLE_SHA1 = "c03de33d1d379f73ba471b28f705d7cd832d59fc"
POOL_SHA256 = "6ed066f8c18272a890f679a6b08312284624dcae3ec9c7dbe696b4cd990caa34"
# SHA256 of the sorted training pairs, JSON UTF-8. LB excludes W.20030.110.
FITS = {
    "Hellenistic,Parthian": "7d1feaf193ab698575de56b6e9025ea66cf136c7bbc741b77c0c323ac4e465f5",
    "Achaemenid": "76db2005768358bdc5d05383ec1204e491da38a7584229d90469ca8b42d64ef1",
}


def stamp(period: str) -> dict[str, str]:
    if period not in FITS:
        raise ValueError(f"No supplemental LM measurement for {period}")
    return {"version": "v6-candidate-v7parse-r2", "sha1": TABLE_SHA1, "pool_sha256": POOL_SHA256,
            "fit_sha256": FITS[period]}


def verify_stamp(build: Mapping[str, Any], expected: Mapping[str, str]) -> None:
    """An archived fit needs no candidate registration to check its training receipt."""
    if "lm_coverage" not in build:
        return

    if (build.get("gold_parse") != "v7" or build.get("cdli_snapshot") != "2026"
            or build.get("frozen_relatives") != expected
            or build["lm_coverage"] != stamp(build.get("period", ""))):
        raise ValueError("Invalid supplemental LM measurement stamp")

def source_recipe(build: dict[str, Any], keys: tuple[str, ...], expected: dict[str, str] | None) -> dict[str, Any]:
    recipe = {k: build[k] for k in keys}
    if expected is not None:
        verify_stamp(build, expected)
        recipe["lm_coverage"] = build["lm_coverage"]
    return recipe


def file_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def ids_sha(ids: Iterable[str]) -> str:
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()


def write_source(path: Path, model: Path, recipe: dict[str, Any], ids: list[str], how: str) -> Path:
    rec = {"lm": model.name, "lm_sha1": file_sha1(model),
           "recipe": recipe, "n": len(ids), "source_ids_sha1": ids_sha(ids),
           "how": how, "written": time.strftime("%Y-%m-%d %H:%M"), "ids": ids}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
