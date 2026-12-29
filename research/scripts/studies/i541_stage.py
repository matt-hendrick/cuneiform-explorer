# strict-ok: unreached run by hand (CPU study): I-541 training-only v7 inventory for I-472
"""Build a review inventory of the fixed I-454 training crops. No evaluation reads or trainer index.

CUNEIFORM_DATA=<main data> CUDA_VISIBLE_DEVICES=-1 uv run python scripts/studies/i541_stage.py OUT

OUT must be new and outside the data tree. A complete inventory has a final review.json.
Inspect exceptions separately before proposing a build. Never pass these rows to stock split_for.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "data"), str(Path(__file__).resolve().parent)]
import i472_vocab as V  # noqa: E402
import i541_v7_candidates as C  # noqa: E402
import texts_reconvert as TR  # noqa: E402

from cuneiform import atf, corpus, evalsets, facetarget, idaliases, leakguard, relativescandidate  # noqa: E402
from cuneiform.facefilter import MAX_TOKENS  # noqa: E402
from cuneiform.paths import data_root  # noqa: E402

Row = dict[str, Any]
R2 = "v6-candidate-v7parse-r2"
GUARD_SHA1 = "c03de33d1d379f73ba471b28f705d7cd832d59fc"
REVIEW = {"K.19999", "K.20333", "K.19501", "HS.157"}  # I-583_views.md


def read(path: Path) -> Row:
    return json.loads(path.read_bytes())


def lines(path: Path) -> list[Row]:
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def source(folder: Path, data: Path) -> tuple[Path, Path | None]:
    """Trace subset and historical relabel records to the actual photo and label inputs."""
    if (folder / "subset.json").exists():
        folder = data.parent / str(read(folder / "subset.json")["source"])
    if (folder / "relabel.json").exists():
        r = read(folder / "relabel.json")
        train = data.parent / str(r["train_dir"])
        if r["texts_file"]:
            return train, data.parent / str(r["texts_file"])
        # The three historical CDLI sets had no texts.jsonl. A missing eBL file must never switch to CDLI.
        if train.name in {"train_ur3_d", "train_mb", "train_mb2"}:
            return train, None
        return train, train / "texts.jsonl"
    train = data.parent / str(read(folder / "tablet_drops.meta.json")["input_dir"])
    gold = read(folder / "drops.json")["gold_source"]
    if "texts_file" in gold:
        return train, data.parent / str(gold["texts_file"])
    if gold.get("cdli_snapshot") != "2022":
        raise ValueError(f"{folder}: unknown label source")
    return train, None


def by_id(records: list[Row], ids: set[str], key: str) -> dict[str, Row]:
    wanted = [r for r in records if r[key] in ids]
    found = {r[key]: r for r in wanted}
    if len(wanted) != len(found) or found.keys() != ids:
        raise ValueError(f"missing or duplicate {key}: {sorted(ids - found.keys())[:5]}")
    return found


def manifest_text(record: Row, text: str, frm: str, exports: dict[str, str],
                  cdli: dict[str, dict[str, str]]) -> tuple[str, str]:
    """A photograph may have an eBL ID and a CDLI label. Verify against the named text source."""
    desc = str(record["gold_source"])
    if desc.startswith("eBL ATF of ") and not desc.endswith(f"(converter {frm})"):
        raise ValueError(f"{record['id']}: manifest and file converters disagree")
    _, target = C.label({**record, "gold": text}, exports, cdli, V.V7)
    return target, desc


def validate_manifest(manifest: dict[str, Row], period: str, aliases: dict[str, set[str]]) -> None:
    """Cover both names of the object with the guard that screened its parent training ID."""
    for pid, rec in manifest.items():
        names = {rec["registry_id"], rec["P"]} - {None, ""}
        if rec["period"] != period or not names <= idaliases.close({pid}, aliases):
            raise ValueError(f"{pid}: manifest period or object conflicts with the guarded inventory")


def labels(path: Path | None, ids: set[str], period: str, exports: tuple[dict[str, str], dict[str, list[str]]],
           cdli: dict[str, dict[str, str]]) -> dict[str, tuple[str, str]]:
    if path is None:
        return {pid: (cdli["2022"][pid], "CDLI 2022") for pid in ids}
    texts = by_id(lines(path), ids, "pid")
    frm = atf.texts_converter(path)
    if path.parent.name.endswith("new300"):
        manifest = by_id([r for r in lines(path.parent / "manifest.jsonl") if r["fetched"]], ids, "id")
        validate_manifest(manifest, period, idaliases.load())
        return {pid: manifest_text(manifest[pid], row["atf"], frm, exports[0], cdli) for pid, row in texts.items()}
    if frm == atf.NO_EBL:
        return {pid: (row["atf"], "no eBL") for pid, row in texts.items()}
    new, _, kept, bad = TR.reconvert(list(texts.values()), frm, C.V7["ebl_converter"], *exports)
    if bad:
        raise ValueError(f"{path}: {bad[:5]}")
    for pid in kept:
        if not any(snapshot.get(pid) == texts[pid]["atf"] for snapshot in cdli.values()):
            raise ValueError(f"{pid}: unmatched by eBL and by both CDLI snapshots")
    return {r["pid"]: (r["atf"], kept.get(r["pid"], f"eBL {frm} to v2")) for r in new}


def guarded(data: Path) -> tuple[list[Row], list[str], set[str]]:
    """Pin the parent inventory and holdouts before relabelling. Candidate registration is process-local."""
    V.job_env(data)
    settings = read(data / "derived/i454/progress.json")["settings"][V.PARENT]
    replay = V.arm_a(data, settings)
    rows = replay["tr"]
    hold = sorted(replay["val_pids"])
    cand = data / "derived/i541_v7_candidates/frozen_relatives_v6_candidate_v7parse_r2.json"
    if hashlib.sha1(cand.read_bytes()).hexdigest() != GUARD_SHA1 or relativescandidate.register(cand) != R2:
        raise ValueError("expected the pinned I-541 r2 table")
    aliases = idaliases.load()
    ids = idaliases.close({r["pid"] for r in rows}, aliases)
    if len(set(hold)) != 2250 or ids & idaliases.close(set(hold), aliases) or any(V.d6_overlap(rows).values()):
        raise ValueError("parent holdout or D6 split conflict")
    if ids & leakguard.exclusions(False, R2):
        raise ValueError("parent training inventory hits the candidate face guard")
    blocked = set((data / "derived/i454/exclude.txt").read_text(encoding="utf8").split())
    return rows, hold, idaliases.close(blocked, aliases)


def relabel(row: Row, tablet: atf.Text) -> tuple[Row, str]:
    import build_face_dataset as builder

    section = [line for line in tablet.lines if line.surface == row["face"]
               and ("column" not in row or line.column == row["column"])]
    if "band" in row:
        start, end = builder.band_range(len(section), *row["band"])
        section = section[start:end]
    if len(section) != row["n_lines"]:
        return {"parsed_lines": len(section)}, "line count"
    seq, visible, clean = facetarget.face_target(section)
    new = {"signs": seq, "visible": visible, "clean_frac": clean, "dollars": builder.row_dollars(tablet, row)}
    return new, "short" if visible < 3 else "long" if len(seq) > MAX_TOKENS else ""

def scan(data: Path, out: Path) -> None:
    rows, hold, blocked = guarded(data)
    groups: dict[Path, list[Row]] = defaultdict(list)
    for row in rows:
        groups[Path(row["path"]).parent.parent].append(row)
    gates = leakguard.exclusions(True, R2)
    totals: Counter[str] = Counter()
    periods: dict[str, Counter[str]] = defaultdict(Counter)
    sources = {}
    exports = TR.GR.export()
    cdli = {snap: corpus.texts(snap) for snap in ("2022", "2026")}
    opts = atf.gold_parse_options(V.V7)
    with (out / "review_rows.jsonl").open("x", encoding="utf8") as kept, (out / "exceptions.jsonl").open(
            "x", encoding="utf8") as rejected:
        for folder, items in groups.items():
            train, path = source(folder, data)
            selection = train / "selection.jsonl"
            excluded = set()
            if selection.exists() or train.name.startswith("ebl_photos") or train.name.endswith("new300"):
                excluded = evalsets.ebl_exclusions(lines(selection), gates)
            manifest = train / "manifest.jsonl"
            sources[folder.name] = {"train": str(train), "texts": str(path) if path else "CDLI 2022",
                                    "texts_sha256": V.sha256(path) if path else None,
                                    "manifest_sha256": V.sha256(manifest) if manifest.exists() else None,
                                    "selection_sha256": V.sha256(selection) if selection.exists() else None}
            period, = {r["period"] for r in items}
            targets = labels(path, {r["pid"] for r in items}, period, exports, cdli)
            parsed = {}
            for r in items:
                pid = r["pid"]
                text, route = targets[pid]
                if pid not in parsed:
                    parsed.clear()  # adjacent bands and faces use the same parse
                    parsed[pid] = atf.parse(text, pid, **opts)
                new, reason = relabel(r, parsed[pid])
                issues = [reason] if reason else []
                if pid in excluded:
                    issues.append("selection")
                if pid in blocked:
                    issues.append("excluded alias")
                if pid in REVIEW:
                    issues.append("I-583 mixed views")
                if "signs" in new and new["signs"] != r["signs"]:
                    totals["changed"] += 1
                totals.update(issues)
                result = "review" if not issues else "exception"
                totals[result] += 1
                periods[r["period"]][result] += 1
                rec = {**{k: v for k, v in r.items() if k not in ("dollars", "clean_frac", "signs")},
                       **new, "crop_sha256": V.sha256(Path(r["path"])), "route": route,
                       "source": folder.name, "v7_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "issues": issues}
                print(json.dumps(rec, ensure_ascii=False), file=rejected if issues else kept)
            print(folder.name, len(items), totals, flush=True)
    report = {"status": "REVIEW ONLY - incomplete training inputs", "parent": V.PARENT, "parent_sha256": V.R.PINS["tr"],
              "guard": R2, "guard_sha1": GUARD_SHA1, "parse": C.V7, "holdouts": hold, "sources": sources,
              "periods": periods, "counts": totals, "parent_rows": len(rows),
              "files": {p.name: V.sha256(p) for p in out.glob("*.jsonl")}}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    data = data_root.data_dir().resolve()
    out = parser.parse_args().out.resolve()
    if out.is_relative_to(data):
        raise ValueError("choose a new directory outside the data tree")
    out.mkdir()
    scan(data, out)


if __name__ == "__main__":
    main()
