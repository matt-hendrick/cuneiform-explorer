"""I-686. Full B79/E4 comparison on the 75 q95 Ach deployment layouts.

After detector review, pin the raw verdict SHA256 and native inventory SHA256.
Use the I-713 export pin and Ach source roster only. No archived reads or scores.
"""

import hashlib
import re
from dataclasses import replace

from cuneiform import evalsets, ondisk, readcounts
from cuneiform.jobs import gpufree, profilejob
from cuneiform.reader import decode, face_arrays
from cuneiform.paths import repo_files
from jobs.specs import i686_ach_detr as detector, i686_e4 as live
from jobs.specs import i713_inputs as frozen, i713_validate as paired
from jobs.specs.i713_inputs import digest, local, signature

DETECTOR_SHA256 = "fc96dba771f69220eb0cee9d0b187aa85f815b45f0f70d22a85efc056cb2760b"
NATIVE_SHA256 = "f540b76f1e6bfd52e1c09fd271b7db003f679059ef89279d8fe972c3965e9e6e"


def require(ok, reason):
    if not ok:
        raise ValueError(f"I-686 Ach: {reason}")


def check_pins():
    pins = (DETECTOR_SHA256, NATIVE_SHA256, paired.EXPORT_SHA256)
    require(all(re.fullmatch("[0-9a-f]{64}", p) for p in pins), "review pins required")


def command(arm):
    script, model, source, _ = paired.command({"READ_PERIOD": "ach"}, arm)
    require(source == "_ach-val", "Ach source")
    return [script, model, source, f"i686-ach75-{arm}.{paired.MODELS[arm].name}.sign"]


def winners(root, ids, verdict_sha256):
    d = detector
    raw = repo_files.log_file("i686_ach_detr.verdict.json", root).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == verdict_sha256, "detector verdict")
    verdict = ondisk.LibraryVerdict.loads(raw).as_dict()
    require(verdict["job"] == "i686_ach_detr" and verdict["spec"] == "jobs/specs/i686_ach_detr.py"
            and verdict["card"] == "I-686" and verdict["verdict"] == "DETECTED"
            and verdict["code_state"]["dirty"] is False and verdict["commit"] == verdict["code_state"]["commit"]
            and verdict["inputs"] == d.PIN and verdict["crops"] == d.CROPS, "detector identity")
    plan = d.seeded.pinned(root / d.PREP / "plan.json", d.PIN)
    faces = d.common.verify_faces(root, d.PREP, d.CROPS, 75)
    require(sorted((root / d.PREP / "ids.txt").read_text().split()) == ids, "staged roster")
    seeds = d.coverage(plan, faces)
    d.seeded.check_hashes(root, d.BASE, seeds)
    merged = d.common.verify_outputs(root, faces, d.BASE, d.sr.sparse_dir(d.FACES, d.BASE))
    require(verdict["merged"] == {"ach": merged}, "detector winners")
    manifest = frozen.fc.load_manifest(root / d.FACES)
    require(manifest["jpeg_quality"] == 95 and sorted(manifest["tablets"]) == ids, "native manifest")
    return merged["dir"]


def expected_fallback(root, read, items):
    folder = local(root, read["DETR_DIR"])
    result = {}
    for pid, item in items.items():
        result[pid] = {}
        require(set(item["detector"]) == set(item["crops"]) == {"obverse", "reverse"}, "paired faces")
        for side, pin in item["detector"].items():
            box = detector.seeded.pinned(folder / f"{pid}_{side[0]}.json", pin)
            if face_arrays.detr_n(box["boxes"], box["height"], 1.) is None:
                result[pid][side] = readcounts.FEW_BOXES
    return result


def inventory(ctx):
    ids = frozen.roster(ctx, "ach")
    require(len(ids) == 75 and "P363787" in ids and frozen.envelope.version() == "v0", "Ach cohort")
    read = frozen.read_settings(ctx.root, "ach")
    read.update(FACES_DIR=detector.FACES.as_posix(), DETR_DIR=winners(ctx.root, ids, DETECTOR_SHA256))
    key, items = frozen.inventory(ctx.root, read, ids)
    require(key == NATIVE_SHA256 and read["NSCALE"] == "detr" and read["DETR_K"] == "1.0"
            and sorted(items) == ids, "native inputs")
    return read, items, expected_fallback(ctx.root, read, items)


def guard(root, ids, readers, read):
    lm = str(local(root, read["LM_PATH"]))
    reason, _ = evalsets.lm_read_problem(decode.load_lm(lm), ids, lm, near_copies="v6", same_object="v6")
    require(reason is None, reason)
    for reader in readers.values():
        path = local(root, reader.model.as_posix())
        problem = evalsets.lineage_problem(path, ids, every_frozen=True, unknown_ok=False)
        require(problem is None, problem)


def progress(ctx, arm, reader, evidence):
    read, items, expected = evidence
    folder = ctx.run_dir(command(arm)[-1])
    require(not folder.is_symlink() and not folder.is_junction(), "output link")
    if not folder.exists():
        return {}
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    # Same native script, model and source as paired.command. Only the destination name changes.
    paired.check_config(ctx.root, cfg, read, arm, reader)
    pipeline = cfg["pipeline"]
    require(not pipeline["legacy"] and not pipeline["flags"] and pipeline["behaviour"] == dict(
        view_filter="v0", envelope="v0", sparse_redetect="v0", edges="v3", decode_witness="v1"), "pipeline")
    rows = live.predictions(folder, items, "ach", reader)
    require(all(row["fallback"] == expected[i] and not row["envelope"] for i, row in rows.items()),
            "scale fallback or envelope")
    return rows


def arm_read(ctx, arm, reader, evidence, preflight):
    read, items, _ = evidence
    argv = command(arm)
    folder = ctx.run_dir(argv[-1])
    n = len(progress(ctx, arm, reader, evidence))
    env = dict(read, **paired.base.VERSION)
    if preflight:
        rc, text = ctx.run(argv, dict(env, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"), live.UNSET, capture=True)
        if ctx.mode != "plan":
            require(rc == 0 and "INPUTS OK:" in text and f"({len(items)} tablets)" in text, "input check")
    elif n < len(items):
        if folder.exists():
            env["RESUME"] = "1"
        gpufree.check(ctx)
        ctx.run(argv, env, live.UNSET, writes=argv[-1])
    return n


def finish(ctx, readers, evidence, reused):
    rows, records = {}, {}
    for arm, reader in readers.items():
        rows[arm] = progress(ctx, arm, reader, evidence)
        require(rows[arm].keys() == evidence[1].keys(), "incomplete paired result")
        run = command(arm)[-1]
        folder = ctx.run_dir(run)
        records[arm] = dict(run=run, n=len(rows[arm]), reused=reused[arm],
                            config_sha=digest(folder / "config.json"), preds_sha=digest(folder / "preds.parquet"))
    require(rows["e2"] == rows["e4"], "different layouts")
    return dict(arms=records, layout=signature(rows["e2"]))


def decide(result):
    verdict = "READ" if result else "REHEARSED"
    return dict(verdict=verdict, line=f"VERDICT I-686: {verdict}", detector=DETECTOR_SHA256,
                inputs=NATIVE_SHA256, roster=frozen.ROSTERS["ach"], control=paired.CONTROL_SHA256,
                final=paired.EXPORT_SHA256, **result)


def screen(profile, ctx, _src, _done):
    try:
        check_pins()
        readers = paired.readers(ctx.root)
        evidence = inventory(ctx)
        guard(ctx.root, sorted(evidence[1]), readers, evidence[0])
        for arm, reader in readers.items():
            arm_read(ctx, arm, reader, evidence, True)
        if ctx.preflight_only:
            raise profilejob.Preflight
        reused = {arm: arm_read(ctx, arm, reader, evidence, False) for arm, reader in readers.items()}
        if not ctx.live:
            return profile.decide({})
        require(paired.readers(ctx.root) == readers and inventory(ctx) == evidence, "input drift")
        return profile.decide(finish(ctx, readers, evidence, reused))
    except (OSError, ValueError, KeyError, frozen.di.DetrInputError, frozen.fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    paired.PROFILE,
    card="I-686",
    title="Full paired Ach75 deployment validation",
    question="Do the two fixed readers read all 75 validation objects on matching native inputs?",
    rule="Require matched q95 crops, detector winners, surfaces, bands and fallbacks. No scoring.",
    arms=tuple(profilejob.Arm("_i686_ach75_read_" + arm, ()) for arm in paired.MODELS),
    decide=decide,
    screen=screen,
)
