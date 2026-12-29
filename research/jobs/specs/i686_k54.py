"""I-686. W on 54 screened Kassite validation tablets at release geometry. No scoring."""

import hashlib
from dataclasses import replace
from pathlib import Path

from cuneiform import detr_inputs, edges, envelope, evalsets, idaliases, records, runs, unread
from cuneiform.jobs import profilejob
from cuneiform.paths.data_root import data_of
from jobs.specs import i686_wlive as w
from jobs.specs.i686_wlive import digest, pinned, require

FOLDER = Path("logs/openai-k54-686")
RECEIPT = "5f09100d510ce40fbaa36a613cd8203204e1f0a8f0a3d27f6d7fbeee27ca9860"
ROSTER = "cdc66fdb96e361dad32f65b59bc8ed732c8002da3fa271efba06fe7262bc3be5"
BOXES = "8fb27c629c445ac1b23fe79169e69d2cc226879faf3beecb495d8475f85201fc"
CODE = "mb-kassite-valv2"
INFERRED = "mb-kassite-val"
SRC = "_i686_k54"
DST = "i686-k54.mp-face-30.beam"


def roster(root):
    path = root / FOLDER / "ids.txt"
    require(digest(path) == ROSTER, "roster pin")
    ids = path.read_text(encoding="utf8").splitlines()
    block = pinned(root / "logs/openai-beamready686/lm-exposure.json", w.EXPOSURE)[CODE]
    skip = set(block["union"])
    full = next(set(v) for c, _, v, _ in evalsets.frozen_sets() if c == CODE)
    require(skip == set(block["visual"]) | set(block["lm"]) and skip <= full, "screen")
    require(len(ids) == 54 and ids == sorted(full - skip), "eligible set")
    aliases = idaliases.close(ids)
    require(not aliases & idaliases.close(skip | {"P304918"}) and
            len(aliases) == sum(len(idaliases.close([i])) for i in ids), "alias")
    require(records.read_set_code(ids, SRC, DST)[0] == INFERRED and not runs.set_gold(CODE), "set identity")
    require(edges.read_period(ids, "mb", names=(SRC, DST))[0] == "mb" and not envelope.candidates(ids), "route")
    return ids


def geometry(root, ids):
    folder = root / FOLDER
    doc = pinned(folder / "receipt.json", RECEIPT)
    require(digest(folder / "object_types.json") == doc["object_types"], "object types")
    require(digest(folder / "faces/faces.json") == doc["manifest"], "manifest")
    require(set(doc["source"]) == {f"data/img/{i}.jpg" for i in ids}, "source images")
    source = {i: {"sha256": doc["source"][f"data/img/{i}.jpg"]} for i in ids}
    data = data_of(root)
    for i in ids:
        require(digest(data / "img" / f"{i}.jpg") == source[i]["sha256"], i)
    names = {f"{i}_{s}.jpg" for i in ids for s in "or"}
    require(set(doc["faces"]) == names, "face roster")
    require(all(digest(folder / "faces" / k) == doc["faces"][k] for k in names), "changed crops")
    pin, boxes = w.bundle(folder / "boxes")
    require(pin == BOXES, "detector inputs")
    merged = dict(detr_inputs.summarize(folder / "boxes"), dir=(FOLDER / "boxes").as_posix())
    require(merged["files"] == 108 and merged["redetected_faces"] == 10, "retry")
    return dict(source=source, crops=doc, boxes=boxes, env_boxes={}, merged=merged)


def prepare(root, arm):
    require(arm == w.W, "W only")
    return matched(root, arm, SRC, DST)


def matched(root, arm, src, dst):
    ids = roster(root)
    require(records.read_set_code(ids, src, dst)[0] == INFERRED, "set")
    model = data_of(root) / Path(arm.model).relative_to("data")
    require(unread.reader_sha1(model) == arm.reader
            and hashlib.sha1((model / "face.pt").read_bytes()).hexdigest() == arm.weights, "reader identity")
    recipe = pinned(w.recipefile.path(root), "75f1222d1bebdab9de274eea2a1e1a4754b383672431b335d6459029222d1826")
    inv = pinned(root / w.PREP.parent / "route/inventory.json", w.INV)
    meta = pinned(root / "logs/openai-beamready686/metadata.json",
                  "8c690b556766556798965222b9f830f143cfd706b7a77a97a2f5fa5ef06dcd09")
    rd, name, lm = w.guarded_recipe(recipe, "mb", dict(inv["mb"], ids=ids), meta["mb-recipe"]["side_sha256"], model)
    surfaces = edges.record("mb", "v3")["surfaces"]
    require(surfaces == ["left", "bottom", "top"] and edges.version() == "v3", "edges")
    read = dict(rd["env"], LM_PATH=name, LIVE_CROP="v1", READ_PERIOD="mb", DETR_DIR=(FOLDER / "boxes").as_posix(),
                OBJECT_TYPES=(FOLDER / "object_types.json").as_posix(), NEAR_COPIES="v6", LM_SAME_OBJECT="v6")
    return {"mb": dict(src=src, dst=dst, ids=ids, folder=FOLDER, model=model, lm=lm, settings=rd, read=read,
                       cohort=(CODE, INFERRED, len(ids)), surfaces=surfaces, **geometry(root, ids),
                       argv=["scripts/recog/face_infer.py", arm.model, src, dst])}


def screen(profile, ctx, _src, _done):
    return w.read_routes(profile, ctx, prepare, w.W)


def decide(result):
    verdict = "READ" if result else "REHEARSED"
    return dict(verdict=verdict, line="VERDICT I-686: " + verdict, reads=result, detector=BOXES, inputs=RECEIPT,
                exposure=w.EXPOSURE, native=w.VERSION)


PROFILE = replace(
    w.PROFILE,
    title="W live Kassite validation baseline",
    question="Can W read the 54 screened Kassite objects on matched release inputs?",
    rule="Verify both faces and edge coverage. No scoring. Pair with the other MB panel separately.",
    arms=tuple(profilejob.Arm(f"{SRC}_{step}", ()) for step in ("geometry", "read")),
    screen=screen,
    decide=decide,
)
