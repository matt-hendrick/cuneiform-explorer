# strict-ok: unreached run by hand (CPU study): I-541 D6 training inputs for review before cropping
"""Join D6 training photos to verified v7 labels by object, preserving missing photos and flagged relatives.

CUNEIFORM_DATA=<main data> CUDA_VISIBLE_DEVICES=-1 uv run python scripts/studies/i541_join.py OUT
OUT is a fresh review directory outside the data tree. No crops, trainer index, split or production changes.
Photo and label paths in the output are relative to derived/i541_v7_candidates.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "data"), str(Path(__file__).resolve().parent)]
import i541_stage as S  # noqa: E402
import i541_v7_candidates as C  # noqa: E402

from cuneiform import atf, compositions, evalsets, idaliases, leakguard, relativescandidate, sealedsets  # noqa: E402
from cuneiform.paths import repo_files  # noqa: E402

Row = dict[str, Any]
PARENT_META = "c87e3c0835890ed1c88af54554bd244ac1edd8061cb74a73bbdd70668e50a1ed"  # I-472_parent.md


class Guard(NamedTuple):
    pool: frozenset[str]
    blocked: set[str]
    flags: dict[str, set[str]]
    selection_blocked: set[str]


def guard(root: Path) -> Guard:
    cand = root / "frozen_relatives_v6_candidate_v7parse_r2.json"
    if hashlib.sha1(cand.read_bytes()).hexdigest() != S.GUARD_SHA1 or relativescandidate.register(cand) != S.R2:
        raise ValueError("expected the pinned r2 candidate")
    doc = S.read(cand)
    pool = sealedsets.pool_ids(evalsets.bench, S.R2)
    if compositions.ids_sha1(pool) != doc["pool"]["ids_sha1"]:
        raise ValueError("candidate pool differs from r2")
    excluded, flags = C.table_maps(doc, sealedsets.confirmed_same_object(evalsets.bench))
    parent = C.data() / "models/mp-face-46e3/meta.json"
    if S.V.sha256(parent) != PARENT_META:
        raise ValueError("expected the I-472 parent holdouts")
    held = set(S.read(parent)["val_pids"])
    for period in C.PERIODS:
        held.update(evalsets.split_pids(S.read(repo_files.benchmark_path(f"sets/{period}_sets_v1.json"))))
    blocked = leakguard.exclusions(False) | leakguard.exclusions(False, S.R2) | held | set(excluded)
    return Guard(pool, blocked, flags, leakguard.exclusions(True, S.R2))


def index(rows: list[Row], key: str) -> dict[str, Row]:
    found = {r[key]: r for r in rows}
    if len(found) != len(rows):
        raise ValueError(f"ambiguous {key} in join inputs")
    return found


def check_object(man: Row, ids: set[str], g: Guard, seen: set[str]) -> None:
    pid = man["registry_id"]
    names = {pid, man["P"], *man["links"], *man["ebl_ids"], man["label"]["of"], *(p["of"] for p in man["photos"])}
    if not names - {None, ""} <= ids:
        raise ValueError(f"{pid}: photo or label not in the registry object's alias group")
    if ids & seen or ids & g.blocked or not ids & g.pool:
        raise ValueError(f"{pid}: duplicate, excluded or unmeasured object")
    seen.update(ids)


def check_photo(root: Path, man: Row, photo: Row, selected: set[str], seen: set[str]) -> None:
    pid, had = man["registry_id"], photo["had"]
    if photo["period"] != man["period"] or photo["registry_id"] != pid:
        raise ValueError(f"{pid}: fetch identity mismatch")
    if had is None:
        if not photo["failures"] or len(photo["failures"]) != len(man["photos"]) or "path" in photo:
            raise ValueError(f"{pid}: unexplained missing photo")
        return
    matches = [opt for opt in man["photos"] if opt["of"] == had and opt["isolated_path"] == photo["path"]
               and all(opt[k] == photo[k] for k in ("kind", "url", "source"))]
    if len(matches) != 1 or (photo["kind"] == "ebl api" and had not in selected):
        raise ValueError(f"{pid}: unverified photo option or eBL selection")
    path = root / photo["path"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{pid}: photo outside candidate tree")
    prov = S.read(path.with_suffix(".jpg.prov.json"))
    sha = hashlib.sha1(path.read_bytes()).hexdigest()
    if (path.stat().st_size != photo["bytes"] or sha != photo["sha1"] or sha != prov["sha1"]
            or prov["source"] != photo["source"] or prov["image_url"] != photo["url"] or sha in seen):
        raise ValueError(f"{pid}: repeated image or inconsistent photo provenance")
    seen.add(sha)


def texts(root: Path, p: str, manifests: list[Row]) -> dict[str, dict[str, Row]]:
    wanted = index([m["label"] for m in manifests], "of")
    uses_ebl = any(r["source"] == "eBL export" for r in wanted.values())
    result = {}
    for v in ("v1", "v2"):
        path = root / f"texts/pool_{p}_{v}.jsonl"
        if atf.texts_converter(path) != (v if uses_ebl else atf.NO_EBL):
            raise ValueError(f"{p}: wrong converter for {path.name}")
        records = index(S.lines(path), "pid")
        expected = {i for i, r in wanted.items() if v == "v1" or r["v7"]["text_differs"]}
        if records.keys() != expected:
            raise ValueError(f"{p}: {v} text keys differ from manifest")
        result[v] = records
    return result


class Sources(NamedTuple):
    ebl: dict[str, str]
    cdli: dict[str, Any]


class Seen(NamedTuple):
    ids: set[str]
    hashes: set[str]


def join(root: Path, pool: Row, src: Sources, g: Guard, seen: Seen) -> list[Row]:
    p = pool["candidates"][0]["period"]
    rows = C.manifest(root, p)
    manifests = index(rows, "registry_id")
    candidates = index(pool["candidates"], "registry_id")
    logs = index(S.lines(root / f"photos/{p}/fetch_log.jsonl"), "registry_id")
    if logs.keys() != manifests.keys() or manifests.keys() != candidates.keys():
        raise ValueError(f"{p}: pool, manifest and fetch log differ")
    labels = texts(root, p, rows)
    sel = S.lines(root.parent / f"i541_d6/lm/{p}_lm_selection.jsonl")
    aliases = idaliases.load()
    selected = {i for i, s in index(sel, "id").items() if not s.get("cdli") or s["cdli"] in idaliases.close({i}, aliases)}
    selected -= evalsets.ebl_exclusions(sel, g.selection_blocked)
    result = []
    for pid, man in manifests.items():
        c, photo = candidates[pid], logs[pid]
        ids = idaliases.close({pid}, aliases)
        check_object(man, ids, g, seen.ids)
        if (man["period"] != p or any(c[k] != man[k] for k in ("period", "P", "ebl_ids", "links"))
                or man["photos"] != C.photo_rows(c, p)):
            raise ValueError(f"{pid}: manifest conflicts with original pool")
        check_photo(root, man, photo, selected, seen.hashes)
        lab, text = C.label(c, src.ebl, src.cdli, pool["gold_parse"])
        key = lab["of"]
        version = "v2" if lab["v7"]["text_differs"] else "v1"
        if lab != man["label"] or labels["v1"][key]["atf"] != c["gold"] or labels[version][key]["atf"] != text:
            raise ValueError(f"{pid}: text or label provenance mismatch")
        result.append({"period": p, "registry_id": pid, "aliases": sorted(ids), "label": lab,
                       "texts_file": f"texts/pool_{p}_{version}.jsonl", "photo": photo,
                       "flagged_relatives": sorted({t for i in ids for t in g.flags.get(i, ())}),
                       "photo_id_absent_from_texts": bool(photo["had"] and photo["had"] not in labels["v1"])})
    return result


def scan(out: Path) -> None:
    root = C.data() / "derived/i541_v7_candidates"
    if out.resolve().is_relative_to(C.data().resolve()):
        raise ValueError("use an output directory outside the data tree")
    out.mkdir()
    g = guard(root)
    summary = S.read(root / "manifests/summary.json")["periods"]
    pools = {p: C.pool(p) for p in C.PERIODS}
    for p, pool in pools.items():
        raw = root.parent / f"i300/pool_{p}.json"
        if (hashlib.sha1(raw.read_bytes()).hexdigest() != summary[p]["pool_file_sha1"]
                or len(pool["candidates"]) != summary[p]["candidates"] or pool["candidates"][0]["period"] != p):
            raise ValueError(f"{p}: wrong source pool")
    all_rows = [r for pool in pools.values() for r in pool["candidates"]]
    src = Sources(C.ebl_atf({r["gold_source"].split()[3] for r in all_rows if r["gold_source"].startswith("eBL ATF of ")}),
                  C.cdli_atf({r["P"] for r in all_rows if r["P"]}))
    seen = Seen(set(), set())
    joined = []
    for pool in pools.values():
        rows = join(root, pool, src, g, seen)
        print(rows[0]["period"], len(rows), "objects", len(seen.hashes), "photos so far", flush=True)
        joined.extend(rows)
    path = out / "review.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as fh:
        for row in joined:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=fh)
    C.jdump({"status": "review only", "parent_meta_sha256": PARENT_META, "guard": S.R2,
             "guard_sha1": S.GUARD_SHA1, "rows_sha256": S.V.sha256(path), "labels": C.V7,
             "candidates": len(joined), "photos": len(seen.hashes), "periods": dict(Counter(r["period"] for r in joined)),
             "missing": [r["registry_id"] for r in joined if r["photo"]["had"] is None],
             "photo_id_absent_from_texts": sum(r["photo_id_absent_from_texts"] for r in joined)},
            out / "summary.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    scan(Path(sys.argv[1]))
