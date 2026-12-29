"""I-472 validation detector. W is the runner reference only. No training, read or selection by text.

Use each layout and eBL candidate at 1x. Up2 only on the final reader faces.
Edges scale from the obverse, and the OA envelope read uses plain boxes.
"""

import hashlib
import json
from pathlib import Path

from cuneiform import detr_inputs as di
from cuneiform.jobs import gpufree, profilejob, redetectsets

PREP = "logs/openai-d6prepare472"
PIN = "d10164f1925ce69441dc069be579bb6b0a426dafb75389c86f0ddc71eaf6ce06"
MIXED = ("lb", "ach")
DIRECT = ("oakk", "ed3", "oa")


class D6(redetectsets.RedetectSets):
    def new(self, name):
        # view_select.select uses the literal candidate folder name.
        if name.endswith("_views"):
            return f"data/ext/detr_out/{name}"
        return super().new(name)


SETS = D6(
    card="I-472",
    title="D6 validation detector",
    backend="transformers",
    redetect=tuple(f"d6_{p}_val" for p in DIRECT) + tuple(f"d6_{p}_val_layout" for p in MIXED),
    plain=("d6_oa_val_envelope",) + tuple(f"d6_{p}_val_views" for p in MIXED),
    check_inputs=(),
    estimate="2,214 crops at 1x plus sparse final faces",
)


def frozen(root):
    prep = root / PREP
    raw = (prep / "sha256.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("D6 input index changed")
    hashes = json.loads(raw)
    check_routes(root, prep)
    check_crops(root, prep, hashes)


def check_routes(root, prep):
    for p in DIRECT + MIXED:
        doc = json.loads((root / f"benchmark/sets/{p}_sets_v1.json").read_bytes())
        if doc["val"] != (prep / f"{p}-val.txt").read_text(encoding="utf8").split():
            raise ValueError(f"{p} validation IDs changed")
        if p in MIXED:
            for part, route in (("layout", "cdli-main"), ("ebl", "ebl")):
                ids = (prep / f"{p}-val-{part}.txt").read_text(encoding="utf8").split()
                if ids != [i for i in doc["val"] if doc["labels"][i]["photo_route"] == route]:
                    raise ValueError(f"{p} {part} roster changed")


def check_crops(root, prep, hashes):
    for key, digest in hashes.items():
        f = (root if key.startswith("data/ext/detr_in/") else prep) / key
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"D6 input changed: {f}")
    for name in SETS.names():
        folder = Path(redetectsets.DETR_IN) / name
        expected = {Path(k).stem for k in hashes if k.startswith(folder.as_posix() + "/") and k.endswith(".jpg")}
        if not expected or expected != {f.stem for f in (root / folder).glob("*.jpg")}:
            raise ValueError(f"{name} crop roster changed")


def check_boxes(ctx, name, folder, up=False):
    want = {f.stem for f in ctx.path(f"data/ext/detr_in/{name}").glob("*.jpg")}
    path = ctx.path(folder)
    ctx.check(bool(want) and {f.stem for f in di.box_files(path)} == want, f"{folder} box roster drift")
    s = di.summarize(path)
    ctx.check(
        s[di.CKPT_FIELD] == di.CKPT_SHA1
        and s["backends"] == {SETS.backend: len(want)}
        and s["score_thr"] == [0.3]
        and s["sparse_redetect"] == up,
        f"{folder} detector drift",
    )
    if up:
        r = s["redetect"]
        ctx.check(
            r["base_dir"] == folder.removesuffix("_up2")
            and r["min_boxes"] == di.MIN_BOXES
            and tuple(r["test_scale"]) == di.REDETECT_SCALE
            and (not s["sparse_faces"] or str(r.get("device")).startswith("cuda")),
            f"{folder} sparse drift",
        )
    else:
        ctx.check(s["test_scales"] == {di.scale_name(di.BASE_SCALE): len(want)}, f"{folder} scale drift")
    return s


def screen(p, ctx, _src, _done):
    try:
        frozen(ctx.root)
    except (OSError, ValueError) as exc:
        ctx.stop(str(exc))
    redetectsets.checks(ctx, SETS)
    if ctx.preflight_only:
        raise profilejob.Preflight
    gpufree.check(ctx)
    redetectsets.detect(ctx, SETS)
    results = {}
    if ctx.live:
        for name in SETS.names():
            folder = SETS.new(name)
            results[folder] = check_boxes(ctx, name, folder)
            if name in SETS.redetect:
                results[folder + "_up2"] = check_boxes(ctx, name, folder + "_up2", True)
    return p.decide(results)


def decide(results):
    verdict = "DETECTED" if results else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-472: {verdict}", "folders": results, "inputs": PIN}


PROFILE = profilejob.Profile(
    card="I-472",
    title=SETS.title,
    question="Do all pinned validation crops have recipe detector outputs?",
    rule="Stop on missing or changed inputs. No model decision.",
    source_job=None,
    source_model="mp-face-30",
    arms=tuple(profilejob.Arm(f"_i472_detr_{arm}", ()) for arm in ("layout", "views")),
    steps=1,
    warmup=0,
    loss_window=1,
    decide=decide,
    screen=screen,
)
