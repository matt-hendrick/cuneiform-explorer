"""I-713 paired final epoch vs B79. Archived crops and the v1 candidate sign decoder.

Pin EXPORT_SHA256 with bundle(data/models/mp-face-713b79e4) only after the
reviewed I-713 export. Reads only. Score after registry diff, never here.
"""

import hashlib
from dataclasses import replace
from pathlib import PurePosixPath

from cuneiform import evalsets, ondisk, runs, unread
from cuneiform.jobs import gpufree, profilejob
from cuneiform.paths import code_state
from cuneiform.reader import decode, face_onnx
from jobs.specs import i686_ed3_read as base
from jobs.specs import i713_inputs as frozen
from jobs.specs.i713_inputs import digest, local, require, signature

EXPORT_SHA256 = "6c24c653dba68471943cd7f26f91ee1a5d2524ed3b6c8e929fbfd426b44589a8"
CONTROL_SHA256 = "611e4eac5f1b3b81b462a0ca78e4c06f816ffc3e7f5c7ce826de0470e5e0b8b8"
FINAL = PurePosixPath("data/models/mp-face-713b79e4")
MODELS = {"e2": base.B79.model, "e4": FINAL}


def bundle(folder):
    return signature({k: digest(folder / k) for k in ("face.pt", "arch.json", "vocab.json", "meta.json")})


def readers(root):
    return checked_readers(root, MODELS, (CONTROL_SHA256, EXPORT_SHA256), base.B79, check_training)


def checked_readers(root, models, pins, control, check):
    result = {}
    meta = {}
    for arm, relative in models.items():
        path = local(root, relative.as_posix())
        pin = pins[0] if arm == "e2" else pins[1]
        require(bool(pin) and bundle(path) == pin, f"{arm} bundle not pinned or changed")
        meta[arm] = ondisk.ModelMeta.read(path / "meta.json").as_dict()
        result[arm] = base.Reader(relative, face_onnx.reader_sha1(path, None), unread.reader_sha1(path))
    require(result["e2"] == control and result["e4"].weights != control.weights, "reader identity")
    check(meta["e2"], meta["e4"])
    return result


def check_training(control, final):
    code = final["code_state"]
    require(code["commit"] == "6ba0645c0c2751cf810aa4307f08263dffd1c12b" and code["dirty"] is False, "training")
    require(final["kept_epoch"] == 4 and final["keep"] == "last" and final["seed"] == 79, "epoch")
    check_pair(control, final)
    require(final["paired_schedule"]["counts"] == [40085, 40115, 40194, 40114], "updates")


def check_pair(control, final):
    for k in ("paired_init", "train_index_sha256", "n_train", "val_pids", "sel_pids"):
        require(control[k] == final[k], k)
    first, second = control["paired_schedule"], final["paired_schedule"]
    require(first["arm"] == second["arm"] == "b" and first["inputs"] == second["inputs"], "training data")
    require(first["head"] == second["head"] and first["plans"] == second["plans"][:2], "initialization or plan")


def command(read, arm, reader=None):
    period = read["READ_PERIOD"]
    model = MODELS[arm] if reader is None else reader.model
    src = frozen.pilot.command(period, "b")["argv"][2]
    dst = f"i713-{period}-{arm}.{model.name}.sign"
    return [base.SCRIPT, model.as_posix(), src, dst]


def guarded(ctx, period, models):
    ids = frozen.roster(ctx, period)
    read = frozen.read_settings(ctx.root, period)
    pin, items = frozen.inventory(ctx.root, read, ids)
    require(pin == frozen.PINS[period], f"{period} inputs or recipe changed")
    lm = local(ctx.root, read["LM_PATH"])
    problem, _ = evalsets.lm_read_problem(decode.load_lm(str(lm)), ids, str(lm), near_copies="v6", same_object="v6")
    require(problem is None, problem)
    for model in models.values():
        reason = evalsets.lineage_problem(local(ctx.root, model.model.as_posix()), ids, every_frozen=True, unknown_ok=False)
        require(reason is None, reason)
    return read, items


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def check_config(root, cfg, read, arm, reader):
    period = read["READ_PERIOD"]
    script, model, src, _ = command(read, arm, reader)
    require(cfg["code_state"]["commit"] == code_state.commit(root, short=False)
            and cfg["code_state"]["dirty"] is False, "code")
    require(cfg["script"] == script and cfg["source_run"] == src and cfg["set_code"] == period + "-val", "source")
    require(cfg["device"] == "cuda" and cfg["env"] == read and cfg["scale"] == "detr", "settings")
    require(cfg["model"] == model and cfg["model_sha1"] == reader.weights
            and cfg["weights_vocab_sha1"] == reader.combined, "reader")
    lm = read["LM_PATH"]
    require(cfg["decoding"] == "beam + sign LM" and
            cfg["lm"] == dict(path=lm, sha1=sha1(local(root, lm)), alpha=0.3, beta=1, blank=1), "beam")
    require(cfg["crop_route"]["route"] == "saved" and cfg["crop_route"]["jpeg_quality"] == (92 if period == "oa" else 95)
            and cfg["faces_manifest_sha1"] == sha1(local(root, read["FACES_DIR"]) / "faces.json"), "crops")
    detector = frozen.di.summarize(local(root, read["DETR_DIR"]))
    require(cfg["detr_inputs"] == dict(detector, dir=read["DETR_DIR"]), "boxes")
    edge = cfg["edges"]
    require(edge["version"] == "v3" and edge["period"] == period and "i472_neighbour" not in edge
            and edge["surfaces"] == (frozen.SURFACES if period == "oa" else []), "edges")
    env = cfg["envelope"]
    require(env["version"] == "v0" and env["candidates"] == (5 if period == "oa" else 0), "envelope")
    if period == "oa":
        require(edge["manifest_sha1"] == sha1(local(root, read["EDGES_DIR"]) / "edges.json")
                and env["manifest_sha1"] == sha1(local(root, read["ENVELOPE_DIR"]) / "faces.json"), "OA extras")


def check_row(pid, row, item, period, reader):
    require(row["pid"] == pid and row["input_sha256"] == item and row["faces_read"] == sorted(item["crops"]), "faces")
    require(row["unread"]["model"] == dict(name=reader.model.name, sha1=reader.combined), "reader stamp")
    require(not row.get("faces_too_large"), "oversize")
    done = row.get("edges_read", {})
    groups = [set(done), set(row.get("edges_absent", {})), set(row.get("edges_unread", {}))]
    expected = set(frozen.SURFACES) if period == "oa" else set()
    require(set.union(*groups) == expected and sum(map(len, groups)) == len(expected), "edge coverage")
    surfaces = set(row["faces_read"]) | set(done)
    require(all(line["surface"] in surfaces and line["column"] == "0" for line in row["lines"]), "layout")
    return {k: row.get(k) for k in ("edges_read", "edges_unread", "edges_absent", "faces_banded", "envelope")}


def progress(ctx, read, arm, reader, items):
    folder = ctx.run_dir(command(read, arm, reader)[-1])
    require(not folder.is_symlink() and not folder.is_junction(), "linked output")
    if not folder.exists():
        return {}
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    check_config(ctx.root, cfg, read, arm, reader)
    ids = runs.pred_pids(folder)
    require(len(set(ids)) == len(ids) and set(ids) <= items.keys(), "prediction roster")
    preds = runs.preds(folder, pids=ids) if ids else {}
    require(set(preds) == set(ids), "prediction coverage")
    return {k: check_row(k, v, items[k], read["READ_PERIOD"], reader) for k, v in preds.items()}


def preflight(ctx, read, items, models):
    for arm, reader in models.items():
        progress(ctx, read, arm, reader, items)
        env = dict(read, **base.VERSION, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1")
        rc, text = ctx.run(command(read, arm, reader), env, base.UNSET, capture=True)
        if ctx.mode != "plan":
            require(rc == 0 and "INPUTS OK:" in text and f"({len(items)} tablets)" in text, "inputs")


def pair(ctx, read, items, models):
    response = {}
    layouts = {}
    for arm, reader in models.items():
        argv = command(read, arm, reader)
        n = len(progress(ctx, read, arm, reader, items))
        if n < len(items):
            gpufree.check(ctx)
            env = dict(read, **base.VERSION)
            if ctx.run_dir(argv[-1]).exists():
                env["RESUME"] = "1"
            ctx.run(argv, env, base.UNSET, writes=argv[-1])
        if ctx.live:
            layouts[arm] = progress(ctx, read, arm, reader, items)
            require(len(layouts[arm]) == len(items), "partial read")
            folder = ctx.run_dir(argv[-1])
            response[arm] = dict(run=argv[-1], n=len(items), reused=n,
                                 config_sha=digest(folder / "config.json"), preds_sha=digest(folder / "preds.parquet"))
    if ctx.live:
        require(layouts["e2"] == layouts["e4"], "unequal surfaces")
    return response


def decide(results):
    verdict = "READ" if results else "REHEARSED"
    return dict(verdict=verdict, line=f"VERDICT I-713: {verdict}", inputs=frozen.PINS,
                control=CONTROL_SHA256, final=EXPORT_SHA256, periods=results)


def screen(profile, ctx, _src, _done, *, load_readers=readers):
    try:
        models = load_readers(ctx.root)
        for period in frozen.ROSTERS:
            read, items = guarded(ctx, period, models)
            preflight(ctx, read, items, models)
        if ctx.preflight_only:
            raise profilejob.Preflight
        results = {}
        for period in frozen.ROSTERS:
            read, items = guarded(ctx, period, models)
            result = pair(ctx, read, items, models)
            if ctx.live:
                require(frozen.inventory(ctx.root, read, sorted(items))[0] == frozen.PINS[period], "input drift")
                results[period] = result
        require(load_readers(ctx.root) == models, "model drift")
        return profile.decide(results)
    except (OSError, ValueError, KeyError, frozen.di.DetrInputError, frozen.fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    base.PROFILE,
    card="I-713",
    title="Matched B79 validation on 674 D6 objects",
    question="Can both final checkpoints read the same archived images using the candidate decoder?",
    rule="Paired e2 and e4, no selection or scoring here. Whole ED III and v3 edges. No posterior cache.",
    arms=tuple(profilejob.Arm(f"_i713_validate_{arm}", ()) for arm in MODELS),
    decide=decide,
    screen=screen,
)
