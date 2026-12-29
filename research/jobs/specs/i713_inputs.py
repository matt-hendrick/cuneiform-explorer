"""Pinned I-713 archived validation inputs. No references or test photos.

Before the job, materialize just the 243 eligible LB detector records with
python -m jobs.specs.i713_inputs --project-lb. The native detector summary
examines every box in its folder, so ID filtering alone is insufficient.
"""

import argparse
import json
import tempfile
from pathlib import Path

from cuneiform import edges, envelope, evalsets, facecrops as fc, idaliases, records, viewfilter
from cuneiform import detr_inputs as di
from cuneiform.paths.data_root import data_of
from cuneiform.reader import paired_seeds as seeds
from jobs.specs import i472_new_periods as pilot
from jobs.specs.i686_ed3_read import signature
from jobs.specs.i686_lb_detr import digest

LB = "logs/openai-successor713/lb149_boxes"
CANDIDATE = "benchmark/records/sign_reads_v1_candidate.json"
SURFACES = ["left", "bottom", "top"]
ROSTERS = {
    "oa": "d80c18570c4ee6cd1ee07fd944681c64114c4389327843d86d53a7ba30287992",
    "ed3": "b1ff58019c4d11f0fc3650425004ff90e8c43a89205bf1047739e4a338d2cd63",
    "oakk": "b9f6f711ea823ae103ed6010a8de4668a4bbd450bc79c928121f66b8c79273c4",
    "ach": "cd12a6105c0705fd401478e15e440437fcd6f5084f902dad4ddf3a37e1081a7c",
    "lb": "945401aa85471cf9e0daa4de4039cb95548c86a67b525b92730b6fd2abc5073c",
}
PINS = {
    "oa": "788b1a9603a91ef864963368a8c3ef10f17701ffdc5915633f6117f6b473b5de",
    "ed3": "812d181170073800ddf8a19ab75dc1686fa6a69a55a7fb158c8139acff81e703",
    "oakk": "af89c458378e84b690e56e53806ef6764644cb7ec6781fd4d3e009d0c5a1c980",
    "ach": "6c15d3df0086d9f9cb3f60593218c46cfd47413fc731ef93649a99849852505a",
    "lb": "1c89d1a5277e681bc4d09d6e10713388266bfef839270bd0bd682a60069cb684",
}


def require(ok, why):
    if not ok:
        raise ValueError(f"I-713: {why}")


def local(root, name):
    return data_of(root) / Path(name).relative_to("data") if name.startswith("data/") else root / name


def ids_for(period):
    code = f"{period}-val"
    ids = next(x for c, _, x, _ in evalsets.frozen_sets() if c == code)
    ids = sorted(seeds.lb_sample(ids) if period == "lb" else ids)
    require(signature(ids) == ROSTERS[period], f"{period} roster")
    aliases = idaliases.close(ids)
    require(seeds.LB_HELD_OUT not in aliases and len(aliases) == sum(len(idaliases.close([p])) for p in ids), "aliases")
    return ids


def roster(ctx, period):
    ids = ids_for(period)
    src = pilot.command(period, "b")["argv"][2]
    require(sorted(f.name for f in (ctx.run_dir(src) / "tablets").iterdir()) == ids, f"{period} source")
    require(records.read_set_code(ids, src, None)[0] == f"{period}-val", "set code")
    require(edges.version() == "v3" and viewfilter.version() == "v0", "release route")
    require(edges.record(period, "v3")["surfaces"] == (SURFACES if period == "oa" else []), "surfaces")
    require(len(envelope.candidates(ids)) == (5 if period == "oa" else 0), "envelopes")
    return ids


def lb_payload(root):
    env = pilot.command("lb", "b")["env"]
    ids = ids_for("lb")
    faces, boxes = (local(root, env[k]) for k in ("FACES_DIR", "DETR_DIR"))
    stems = [f"{pid}_{s}" for pid in ids for s in "or" if (faces / f"{pid}_{s}.jpg").is_file()]
    require(len(stems) == 243, "LB detector support")
    rec = json.loads((boxes / di.RECORD).read_bytes())
    # All sparse records belong to eligible faces. Only the size changes.
    require(set(rec["replaced"]) <= set(rec["sparse"]) <= set(stems), "LB sparse membership")
    payload = {s + ".json": (boxes / (s + ".json")).read_bytes() for s in stems}
    payload[di.RECORD] = json.dumps(dict(rec, files=len(stems)), sort_keys=True).encode()
    return payload


def project(root):
    payload = lb_payload(root)
    target = root / LB
    require(not target.exists() and not target.is_symlink(), "LB projection already exists")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "boxes"
        folder.mkdir()
        for name, raw in payload.items():
            (folder / name).write_bytes(raw)
        di.summarize(folder)
        folder.rename(target)


def read_settings(root, period):
    settings = json.loads((root / CANDIDATE).read_bytes())[period]["read"]
    require(settings["COLUMNS"]["value"] is None and settings["MODEL"]["value"] == "data/models/mp-face-472b79", "route")
    read = {k: settings[k]["value"] for k in ("NSCALE", "DETR_K", "LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK")}
    env = pilot.command(period, "b")["env"]
    read.update(READ_PERIOD=period, NEAR_COPIES="v6", LM_SAME_OBJECT="v6", FACES_DIR=env["FACES_DIR"],
                DETR_DIR=LB if period == "lb" else env["DETR_DIR"])
    if period == "oa":
        read.update({k: env[k] for k in ("EDGES_DIR", "ENVELOPE_DIR", "ENVELOPE_DETR_DIR")})
    return read


def add_faces(items, paths, ids, extra=False):
    folder, boxes = paths
    manifest = fc.load_manifest(folder)
    require(set(ids) <= manifest["tablets"].keys(), "missing face")
    stems = set()
    for pid in ids:
        for side in fc.SURFACES:
            name = manifest["tablets"][pid][side].get("file")
            if name is None:
                continue
            require(name == fc.crop_name(pid, side), "face name")
            stem = Path(name).stem
            stems.add(stem)
            surface = envelope.SURFACES[side] if extra else side
            items[pid]["crops"][surface] = digest(folder / name)
            items[pid]["detector"][surface] = digest(boxes / (stem + ".json"))
    require({p.stem for p in di.box_files(boxes)} == stems, "unlisted detector")
    summary = di.summarize(boxes)
    require(summary[di.CKPT_FIELD] == di.CKPT_SHA1 and summary["sparse_redetect"] != extra, "detector")
    return dict(summary, dir=None)


def oa_inputs(root, read, items):
    folder = local(root, read["EDGES_DIR"])
    edgeset = fc.load_edges(folder)
    strips = {}
    for pid in items:
        for side in SURFACES:
            name = edgeset["tablets"][pid][side].get("file")
            if name:
                require(name == f"{pid}_edge_{side}.jpg", "strip name")
                strips[name] = digest(folder / name)
    paths = tuple(local(root, read[k]) for k in ("ENVELOPE_DIR", "ENVELOPE_DETR_DIR"))
    env = add_faces(items, paths, envelope.candidates(list(items)), extra=True)
    return [digest(folder / "edges.json"), strips, digest(paths[0] / fc.MANIFEST), env]


def inventory(root, read, ids):
    p = read["READ_PERIOD"]
    require(ids == ids_for(p), "unexpected roster")
    items = {pid: dict(crops={}, detector={}) for pid in ids}
    paths = tuple(local(root, read[k]) for k in ("FACES_DIR", "DETR_DIR"))
    if p == "lb":
        require(not paths[1].is_symlink() and not paths[1].is_junction(), "LB link")
        for name, raw in lb_payload(root).items():
            f = paths[1] / name
            require(not f.is_symlink() and f.read_bytes() == raw, "LB detector drift")
    base = add_faces(items, paths, ids)
    extras = oa_inputs(root, read, items) if p == "oa" else []
    lm = local(root, read["LM_PATH"])
    pin = signature([read, items, digest(paths[0] / fc.MANIFEST), base, extras,
                     digest(lm), digest(lm.with_suffix(".sources.json"))])
    return pin, items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-lb", action="store_true", required=True)
    parser.parse_args()
    project(Path.cwd())
