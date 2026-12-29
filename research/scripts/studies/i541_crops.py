# strict-ok: unreached run by hand (I-541): isolated training crop rehearsal, never a published face set
"""Stage the pinned I-541 D6 join as review crops. No splits, trainer indexes or production changes.

CUNEIFORM_DATA=<main data> GOLD_PARSE=v7 CUDA_VISIBLE_DEVICES=-1 uv run python scripts/studies/i541_crops.py JOIN OUT
JOIN is the verified i541_join.py output. OUT must be new and outside the data tree.
--sample N includes up to N photo-backed objects per period and route in hash order, plus all missing photos.
--overrides FILE (repeatable; one per period and route) applies a panel override file's confirmed entries
(cuneiform.paneloverrides: swap the views, drop a face or drop the object), each object's applied entries
and the views they were decided on recorded in its objects.jsonl line, the file's path, version and sha256 in
summary.json. With none named the build is the same as before the option existed. An id the file names that is not an
object of its period and route stops the build (I-541, F-0528).
Only a completed build has summary.json. Inspect size, layout and source warnings before using any images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "data"), str(Path(__file__).resolve().parent)]
import build_face_dataset as B  # noqa: E402
import i541_join as J  # noqa: E402
import i541_stage as S  # noqa: E402
import i541_v7_candidates as C  # noqa: E402

from cuneiform import atf, facefilter, idaliases, imaging  # noqa: E402
from cuneiform import paneloverrides as PO  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Mapping

Row = dict[str, Any]
JOIN = "096244215ada8da23ad8ec223f8d391bb2678ea75ed04ec36d4dd890df4e81bb"  # i541_join.py at 9f61b34299
# I-541_routes: missing partner and lateral geometry alone can miss horizontal panels.
MIXED = {"P253289", "P250682", "P286090", "P393109", "P215240", "P358711"}


def inventory(join: Path, root: Path) -> list[Row]:
    """The exact join pins the photo provenance, original selections and permitted relative flags."""
    path = join / "review.jsonl"
    receipt = S.read(join / "summary.json")
    if S.V.sha256(path) != JOIN or receipt["rows_sha256"] != JOIN or receipt["guard_sha1"] != S.GUARD_SHA1:
        raise ValueError("expected the reviewed I-541 join")
    rows = S.lines(path)
    guard = J.guard(root)
    aliases = idaliases.load()
    seen: set[str] = set()
    for item in rows:
        ids = set(item["aliases"])
        if (ids != idaliases.close({item["registry_id"]}, aliases) or ids & (guard.blocked | seen)
                or not ids & guard.pool):
            raise ValueError(f"{item['registry_id']}: changed or excluded alias group")
        seen.update(ids)
    return rows


def lateral(boxes: Mapping[str, tuple[int, ...]], face: str, k: int) -> str:
    """I-652_edges screen, using the original broad face even for a row in a narrow column."""
    other = "reverse" if face == "obverse" else "obverse"
    if other not in boxes:
        return "unpaired"
    x, y, w, h = boxes[face]
    u, t, b, a = boxes[other]
    if max(y, t) < min(y + h, t + a):
        return "overlap"
    sides = {side for side in ("left", "right") for key, box in boxes.items()
             if key.startswith(side) and imaging.beside(box, boxes[face]) >= 0.3}
    if len(sides) != 1 or w <= b:
        return ""
    over = u - x if "right" in sides else x + w - u - b
    return ("left" if "right" in sides else "right") if 2 * k * over >= w else ""


def annotate(folder: Path, rows: list[Row], boxes: Mapping[str, tuple[int, ...]]) -> None:
    """Keep original builder PNGs, including short and over-cap diagnostic crops."""
    J.index(rows, "file")
    for row in rows:
        row["size_drop"] = facefilter.drop_reason(row)
        row["layout_review"] = lateral(boxes, row["face"], row.get("k", 1))
        row["crop_sha256"] = S.V.sha256(folder / "faces" / row["file"])
        row["visible"] = len(row["signs"]) - row["signs"].count(facefilter.NL)


def overridden(pid: str, tablet: Any, faces: dict[str, Any], boxes: dict[str, tuple[int, ...]],
               override: PO.PanelOverrides) -> tuple[Row, dict[tuple[str, str], str]]:
    """Apply OVERRIDE's confirmed entries for PID to FACES in place: ({"override": provenance}, its drop list). The
    views the entries were decided on must be the filter's views now, and a dropped face must have gold (rule 4)."""
    before = {name: boxes[name] for name in B.FACES if name in boxes}
    want = override.views(pid)
    if want is not None and want != before:
        raise ValueError(f"{pid}: panel override {override.version} was decided on the views {want}, but the view "
                         f"filter names {before} (rule 4)")
    if override.swaps(pid):
        B.exchange_views(faces, pid, f"panel override {override.version}")
    entries = override.applied[pid]
    for e in entries:
        if e["action"] == "drop_face" and not any(line.surface == e["face"] for line in tablet.lines):
            raise ValueError(f"{pid}: panel override {override.version} drops its {e['face']}, which has no gold lines")
    return ({"override": {"version": override.version, "sha256": override.sha256, "path": override.path,
                          "views_before": before, "entries": list(entries)}}, override.drop_list(pid))


class Photos(NamedTuple):
    """Where the join's photographs are (ROOT) and their catalogue object types by photo id (TYPES)."""
    root: Path
    types: Row


def render(folder: Path, item: Row, tablet: atf.Text, photo: tuple[Any, Any],
           override: PO.PanelOverrides | None = None) -> Row:
    """Cut one object's rows from PHOTO (image, object type); OVERRIDE: a panel override file naming it."""
    pid = item["registry_id"]
    image = photo[0]
    found, vf = B.photo_faces(image, photo[1])
    faces = {f.name: f for f in found}
    boxes = {name: tuple(map(int, f.box)) for name, f in faces.items()}
    make = B.column_rows if B.is_multi(tablet) else B.face_rows
    if override is None:
        provenance: Row = {}
        rows, drops = make(image, faces, tablet, pid, folder)
    else:
        provenance, drop_list = overridden(pid, tablet, faces, boxes, override)
        boxes = {name: tuple(map(int, f.box)) for name, f in faces.items()}    # named as the crops are cut
        with B.panel_drops(drop_list):
            rows, drops = make(image, faces, tablet, pid, folder)
    annotate(folder, rows, boxes)
    warnings = B.PG.builder_warnings(pid, B.PG.gold_faces(tablet), views=set(faces))
    return {"views": boxes, "view_filter": vf, "warnings": list(warnings), "drops": drops,
            "known_mixed": pid in MIXED, "rows": rows, **provenance}


def build(photos: Photos, folder: Path, item: Row, tablet: Any, override: PO.PanelOverrides | None = None) -> Row:
    photo = item["photo"]
    pid = item["registry_id"]
    lines = [line for line in tablet.lines if line.surface in B.FACES] if tablet is not None else []
    if override is not None and (not photo["had"] or all(atf.unknown_position(line.label) for line in lines)):
        raise ValueError(f"{pid}: panel override {override.version} lists it, but it has no photo or no face gold to "
                         "correct (rule 4)")
    if not photo["had"]:
        return {"drops": ["missing photo"], "rows": []}
    if not lines or all(atf.unknown_position(line.label) for line in lines):
        return {"drops": [B.EXCERPT_GOLD if lines else B.NO_FACE_GOLD], "rows": []}
    path = photos.root / photo["path"]
    if hashlib.sha1(path.read_bytes()).hexdigest() != photo["sha1"]:
        raise ValueError(f"{pid}: changed source photograph")
    otype = photos.types[photo["had"]]
    return {"object_type": otype, **render(folder, item, tablet, (imaging.load(str(path)), otype), override)}


def tally(counts: Counter[str], result: Row) -> None:
    counts["objects"] += 1
    counts["objects without rows"] += not result["rows"]
    counts["known mixed objects"] += result.get("known_mixed", False)
    counts["photo gold warnings"] += len(result.get("warnings", []))
    counts.update(f"drop: {d}" for d in result["drops"])
    for row in result["rows"]:
        reason = row["size_drop"] or "passing"
        counts[f"{reason} rows"] += 1
        counts[f"{reason} signs"] += row["visible"]
        if row["layout_review"] and not row["size_drop"]:
            counts[f"inspect {row['layout_review']} rows"] += 1
            counts[f"inspect {row['layout_review']} signs"] += row["visible"]


def label(item: Row, texts: Row) -> atf.Text:
    lab = item["label"]
    key = lab["of"]
    version = "v2" if lab["v7"]["text_differs"] else "v1"
    text = texts[version][key]["atf"]
    if C.sha1(text) != lab["v7"]["gold_v2_sha1"]:
        raise ValueError(f"{key}: changed training text")
    tablet = atf.parse(text, item["registry_id"], **B.PARSE_OPTS)
    if sum(B.FT.face_target([line])[1] for line in tablet.lines) != lab["v7"]["visible_signs"]:
        raise ValueError(f"{key}: changed visible targets")
    return tablet


def load_overrides(files: list[Path], rows: list[Row]) -> dict[str, dict[str, PO.PanelOverrides]]:
    """{period: {route: panel overrides}} of the named FILES: one per period and route, of a period this build
    stages, every id it names (applied or for review) an object of that period (rule 4: a typo or a file made for
    another join stops before anything is built). The route is checked as each object is parsed (period)."""
    out: dict[str, dict[str, PO.PanelOverrides]] = {}
    for f in files:
        o = PO.read(f)
        if o.period not in C.PERIODS:
            raise ValueError(f"{f}: period {o.period!r} is not one this build stages ({C.PERIODS})")
        if o.route in out.setdefault(o.period, {}):
            raise ValueError(f"{f}: a second panel override file for {o.period} {o.route}")
        unknown = sorted(o.ids() - {i["registry_id"] for i in rows if i["period"] == o.period})
        if unknown:
            raise ValueError(f"{f}: {len(unknown)} ids are not {o.period} objects of this join: {' '.join(unknown[:10])}")
        out[o.period][o.route] = o
    return out


def period(root: Path, folder: Path, items: list[Row], sample: int | None,
           overrides: Mapping[str, PO.PanelOverrides] | None = None) -> Row:
    """Stage one period's objects; OVERRIDES ({route: panel overrides}) applies those files' confirmed entries."""
    p = items[0]["period"]
    by_route: dict[str, PO.PanelOverrides] = dict(overrides) if overrides is not None else {}
    texts = J.texts(root, p, items)
    types, miss = B.object_types([i["photo"]["had"] for i in items if i["photo"]["had"]])
    counts: dict[str, Counter[str]] = {"single": Counter(), "column": Counter()}
    applied: dict[str, list[str]] = {r: [] for r in counts}
    for route in counts:
        (folder / route / "faces").mkdir(parents=True)
    paths = {r: folder / r / "objects.jsonl" for r in counts}
    with paths["single"].open("x", encoding="utf8") as single, paths["column"].open("x", encoding="utf8") as column:
        for i, item in enumerate(sorted(items, key=lambda d: C.sha1(d["registry_id"]))):
            tablet = label(item, texts)
            route = "column" if B.is_multi(tablet) else "single"
            pid = item["registry_id"]
            for r, o in by_route.items():
                if r != route and pid in o.ids():
                    raise ValueError(f"{o.path}: lists {pid} for the {r} route, but it is a {route} object")
            n = counts[route]
            o = by_route.get(route)
            applies = o is not None and pid in o.applied
            if item["photo"]["had"] and sample is not None and n["objects"] - n["drop: missing photo"] >= sample:
                if applies:                          # a confirmed correction never checked or applied is not silent
                    raise ValueError(f"{o.path}: --sample {sample} leaves out {pid}, which it corrects: build "
                                     "without --sample or without the file")
                continue
            result = build(Photos(root, types), folder / route, item, tablet, o if applies else None)
            if applies:
                applied[route].append(pid)
            tally(n, result)
            print(json.dumps({**item, **result}, ensure_ascii=False, sort_keys=True),
                  file=column if route == "column" else single)
            if i % 250 == 0:
                print(p, i, item["registry_id"], flush=True)
    return {"counts": counts, "untyped_pool": miss, "sha256": {r: S.V.sha256(path) for r, path in paths.items()},
            **({"overrides": {r: {**o.record(), "built": sorted(applied[r])} for r, o in by_route.items()}}
               if by_route else {})}


def scan(join: Path, out: Path, sample: int | None, overrides: list[Path] | None = None) -> None:
    if (B.GOLD_PARSE != "v7" or B.DRY_RUN or B.SWAPS or B.DROPS or B.VIEW_FILTER != "v1"
            or B.EXCLUSIONS != "training"):
        raise ValueError("use GOLD_PARSE=v7 and the default training builder without swaps, drops or DRY_RUN "
                         "(panel corrections go in --overrides files)")
    if out.resolve().is_relative_to(C.data().resolve()) or (sample is not None and sample < 1):
        raise ValueError("choose a fresh output outside the data tree and a positive sample")
    cv2.setNumThreads(1)
    root = C.data() / "derived/i541_v7_candidates"
    rows = inventory(join, root)
    ovr = load_overrides(overrides or [], rows)
    out.mkdir()
    summary = {}
    for p in C.PERIODS:
        summary[p] = period(root, out / p, [i for i in rows if i["period"] == p], sample, ovr.get(p))
        print(p, summary[p]["counts"], flush=True)
    C.jdump({"status": "review only", "join_sha256": JOIN, "sample": sample, "periods": summary,
             "gold_parse": B.GOLD_PARSE, "view_filter": B.VIEW_FILTER, "guard": S.R2,
             **({"overrides": {p: {r: o.sha256 for r, o in by.items()} for p, by in ovr.items()}} if ovr else {})},
            out / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("join", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--overrides", type=Path, action="append", default=[])
    opts = parser.parse_args()
    scan(opts.join, opts.out, opts.sample, opts.overrides)
