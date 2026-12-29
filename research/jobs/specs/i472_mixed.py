"""I-472 mixed D6 validation. Select before cutting edges, redetect only selected sparse faces."""

import json

from cuneiform import detr_inputs as di
from cuneiform.jobs import detector, gpufree, profilejob
from jobs.specs import i472_detr as base

NAMES = tuple(f"d6_{p}_val" for p in base.MIXED)
BUILD = "scripts/studies/i472_mix.py"


def check_sources(ctx):
    base.frozen(ctx.root)
    for name in NAMES:
        for suffix in ("_layout", "_views"):
            source = name + suffix
            folder = base.SETS.new(source)
            ctx.check(di.full_record(ctx.path(folder)) == ("cuda", base.SETS.backend), f"{folder} unfinished")
            base.check_boxes(ctx, source, folder)


def check_merge(ctx, faces, plain):
    """On resume a valid record alone cannot distinguish two selections with the same face names."""
    merged = ctx.path(plain + "_up2")
    record = json.loads((merged / di.RECORD).read_bytes())
    redo = f"{plain}_sparse_ts{di.REDETECT_SCALE[1]}"
    ctx.check(record["redetect_dir"] == redo, f"{plain} wrong sparse folder")
    sparse, replaced = set(), set()
    for file in di.box_files(ctx.path(plain)):
        chosen = file
        if len(json.loads(file.read_bytes())["boxes"]) < di.MIN_BOXES:
            sparse.add(file.stem)
            jpg = file.stem + ".jpg"
            ctx.check(
                (ctx.path(faces) / jpg).read_bytes() == (ctx.path(faces + "_sparse") / jpg).read_bytes(),
                f"{jpg} stale sparse crop",
            )
            candidate = ctx.path(redo) / file.name
            if len(json.loads(candidate.read_bytes())["boxes"]) >= di.MIN_BOXES:
                replaced.add(file.stem)
                chosen = candidate
        ctx.check((merged / file.name).read_bytes() == chosen.read_bytes(), f"{file.name} stale sparse merge")
    ctx.check(sparse == set(record["sparse"]) and replaced == set(record["replaced"]), f"{plain} sparse roster")


def screen(p, ctx, _src, _done):
    try:
        check_sources(ctx)
    except (di.DetrInputError, OSError, ValueError) as exc:
        ctx.stop(str(exc))
    device = detector.redetect_device(ctx)
    ctx.check(device.startswith("cuda "), f"D6 requires cuda for sparse redetection, got {device}")
    if ctx.preflight_only:
        raise profilejob.Preflight
    ctx.run([BUILD], env={"CUDA_VISIBLE_DEVICES": "-1"}, writes="mixed validation faces, boxes, edges and sources")
    gpufree.check(ctx)
    results = {}
    for name in NAMES:
        faces, plain = f"data/ext/detr_in/{name}", f"data/ext/detr_out/{name}"
        up = plain + "_up2"
        if ctx.live:
            base.check_boxes(ctx, name, plain)
        if not ctx.path(f"{up}/{di.RECORD}").exists():
            detector.redetect(ctx, [faces, plain], up, name, device)
        if ctx.live:
            results[up] = base.check_boxes(ctx, name, up, True)
            check_merge(ctx, faces, plain)
    return p.decide(results)


def decide(results):
    verdict = "MIXED" if results else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-472: {verdict}", "folders": results, "inputs": base.PIN}


PROFILE = profilejob.Profile(
    card="I-472",
    title="Mixed D6 validation, LB and Ach",
    question="Can all validation tablets be routed with the recipe detector and compatible edge sets?",
    rule="Require frozen sources, joined crops and sparse redetection. No reader or model decision.",
    source_job=None,
    source_model="mp-face-30",
    arms=tuple(profilejob.Arm(f"_i472_mixed_{p}", ()) for p in base.MIXED),
    steps=1,
    warmup=0,
    loss_window=1,
    decide=decide,
    screen=screen,
)
