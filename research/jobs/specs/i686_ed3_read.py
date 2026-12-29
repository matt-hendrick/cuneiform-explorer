"""I-472/I-686. ED III validation only, matching the proposed B79 release read.

No adopted ED III reader in current_recipe. Use the q95 main faces and
merged CUDA boxes audited against live crops in F-0654 follow-up. Unlike
the D6 pilot use ordinary face_infer with no borrowed edges. No envelopes
apply. Width should reduce omissions but may invent fragments. Only change
COLUMNS between arms. No shared emissions. Stop unless both runs cover the
same 150 objects and every pinned input. No scoring or adoption here.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath

from cuneiform import edges, envelope, evalsets, idaliases, ondisk, records, runs, unread, viewfilter
from cuneiform import columns, detr_inputs as di, facecrops as fc
from cuneiform.jobs import gpufree, profilejob
from cuneiform.paths import code_state
from cuneiform.paths.data_root import data_of
from cuneiform.reader import decode, face_onnx, paired_seeds
from jobs.specs import i686_lb_read as common
from jobs.specs.i686_lb_detr import digest

SRC = "_ed3-val"
DEST = {arm: f"i686-ed3-{arm}.mp-face-472b79.sign" for arm in ("whole", "width")}
ROSTER = "b1ff58019c4d11f0fc3650425004ff90e8c43a89205bf1047739e4a338d2cd63"
INPUTS = "e1f94d7fb7344f3f97f4f2c9c25082d01c07838d9704bbef3c9a64c81db19fc6"
DETECTOR = "4bf7b2b7eb540dbc82e8d98a14f84b812e2c4058e8e8429ee4e28682accf34fd"
MANIFEST = "0868f8ffeaf69872c90c36b83ac053469e0c998d"
FACES = PurePosixPath("data/ext/detr_in/d6_ed3_val")
BOXES = PurePosixPath("data/ext/detr_out/d6_ed3_val_trf_up2")
LM = PurePosixPath("data/models/signlm_ed3_4g_v7_v5.pkl")
PIN = "27dbe4652613c39b0e86f3fc34149d52f2552774f37fae0c4abbde199db322cc"
SIDE = "0a5d6549106ee712d5d2786f0998c89522cd34c6996c629f05d8caa0477f4a83"
LM_SHA1 = "605383ccca806aca56058e258710df9199f36d15"
VERSION = dict(GOLD_PARSE="v7", GOLD_REVISION="v1", CDLI_SNAPSHOT="2026")
UNSET = common.UNSET + ("INPUTS_ONLY", "LINEAGE_APART", "LINEAGE_UNKNOWN_OK", "LM_UNRECORDED")
SCRIPT = "scripts/recog/face_infer.py"


@dataclass(frozen=True)
class Reader:
    model: PurePosixPath
    weights: str
    combined: str


B79 = Reader(common.MODEL, common.WEIGHTS, common.READER)


def require(ok, reason):
    if not ok:
        raise ValueError(f"I-686 ED III: {reason}")


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def command(arm):
    read = dict(
        READ_PERIOD="ed3",
        NSCALE="detr",
        DETR_K="1.0",
        FACES_DIR=FACES.as_posix(),
        DETR_DIR=BOXES.as_posix(),
        LM_PATH=LM.as_posix(),
        LM_ALPHA="0.3",
        LM_BETA="1.0",
        LM_BLANK="1",
        NEAR_COPIES="v6",
        LM_SAME_OBJECT="v6",
    )
    if arm == "width":
        read["COLUMNS"] = "width"
    return [SCRIPT, common.MODEL.as_posix(), SRC, DEST[arm]], read


def roster(ctx, destinations=DEST):
    folder = ctx.run_dir(SRC) / "tablets"
    ids = sorted(f.name for f in folder.iterdir())
    require(len(ids) == 150 and signature(ids) == ROSTER, "roster")
    aliases = idaliases.close(ids)
    require(
        paired_seeds.LB_HELD_OUT not in aliases and len(aliases) == sum(len(idaliases.close([i])) for i in ids),
        "aliases",
    )
    require(set(ids) == next(set(x) for c, _, x, _ in evalsets.frozen_sets() if c == "ed3-val"), "frozen set")
    for dst in destinations.values():
        require(
            records.read_set_code(ids, SRC, dst)[0] == "ed3-val"
            and edges.read_period(ids, "ed3", names=(SRC, dst))[0] == "ed3",
            "period",
        )
    require(edges.version() == "v3" and not edges.record("ed3", "v3")["surfaces"], "edges")
    require(viewfilter.version() == "v0" and not envelope.candidates(ids), "views")
    return ids


def inputs(root, ids):
    data = data_of(root)
    faces = data / FACES.relative_to("data")
    boxes = data / BOXES.relative_to("data")
    require(hashlib.sha1((faces / fc.MANIFEST).read_bytes()).hexdigest() == MANIFEST, "manifest")
    manifest = fc.load_manifest(faces)
    require(manifest["jpeg_quality"] == 95 and set(manifest["tablets"]) == set(ids), "faces")
    items = {}
    names = set()
    widths = {}
    for pid in ids:
        files, _ = fc.faces_of(manifest, faces, pid)
        crops, detector = {}, {}
        widths[pid] = {}
        for side, path in files.items():
            require(path == faces / fc.crop_name(pid, side), "crop name")
            names.add(path.stem)
            crops[side] = digest(path)
            raw = (boxes / (path.stem + ".json")).read_bytes()
            detector[side] = hashlib.sha256(raw).hexdigest()
            record = json.loads(raw)
            widths[pid][side] = len(columns.width_columns(record["boxes"], record["width"]))
        items[pid] = dict(crops=crops, detector=detector)
    require(len(names) == 299 and names == {f.stem for f in di.box_files(boxes)}, "detector coverage")
    require(signature(items) == INPUTS, "changed face or detector")
    require(signature(dict(di.summarize(boxes), dir=BOXES.as_posix())) == DETECTOR, "detector provenance")
    require(sum(n > 1 for parts in widths.values() for n in parts.values()) == 105, "width layout")
    return {pid: (items[pid], widths[pid]) for pid in ids}


def guards(root, ids, reader=B79):
    model = data_of(root) / reader.model.relative_to("data")
    require(
        unread.reader_sha1(model) == reader.combined and face_onnx.reader_sha1(model, None) == reader.weights,
        "B79" if reader == B79 else reader.model.name,
    )
    reason = evalsets.lineage_problem(model, ids, every_frozen=True, unknown_ok=False)
    require(reason is None, reason)
    path = model.parent.resolve(strict=True) / LM.name
    side = path.with_suffix(".sources.json")
    require(all(x.resolve() == x and x.stat().st_nlink == 1 for x in (path, side)), "LM link")
    require(digest(path) == PIN and digest(side) == SIDE, "LM digest")
    lm = decode.load_lm(str(path))
    reason, _ = evalsets.lm_read_problem(lm, ids, str(path), near_copies="v6", same_object="v6")
    require(reason is None, reason)


def check_config(cfg, arm, commit, make_command=command, reader=B79):
    _, read = make_command(arm)
    require(cfg["code_state"]["commit"] == commit and cfg["code_state"]["dirty"] is False, "code")
    require(cfg["script"] == SCRIPT and cfg["source_run"] == SRC and cfg["set_code"] == "ed3-val", "source")
    require(cfg["device"] == "cuda" and cfg["env"] == read and cfg["scale"] == "detr", "settings")
    require(
        cfg["model"] == reader.model.as_posix()
        and cfg["model_sha1"] == reader.weights
        and cfg["weights_vocab_sha1"] == reader.combined,
        "reader",
    )
    require(
        cfg["decoding"] == "beam + sign LM"
        and cfg["lm"] == dict(path=LM.as_posix(), sha1=LM_SHA1, alpha=0.3, beta=float(read["LM_BETA"]), blank=1),
        "beam",
    )
    require(
        cfg["faces_manifest_sha1"] == MANIFEST
        and cfg["crop_route"]["jpeg_quality"] == 95
        and cfg["crop_route"]["route"] == "saved",
        "crop",
    )
    require(signature(cfg["detr_inputs"]) == DETECTOR, "boxes")
    edge = cfg["edges"]
    require(
        edge["version"] == "v3" and edge["period"] == "ed3" and not edge["surfaces"] and "i472_neighbour" not in edge,
        "edges",
    )
    require(cfg["envelope"]["version"] == "v0" and cfg["envelope"]["candidates"] == 0, "envelope")


def check_row(pid, row, item, arm, reader=B79):
    expected, widths = item
    faces = sorted(expected["crops"])
    require(row["pid"] == pid and row["input_sha256"] == expected and row["faces_read"] == faces, "face inputs")
    require(row["unread"]["model"] == dict(name=reader.model.name, sha1=reader.combined), "reader stamp")
    require(
        not row.get("faces_too_large") and not row.get("edges_read") and not row.get("envelope", {}).get("read"),
        "views",
    )
    for line in row["lines"]:
        side = line["surface"]
        require(side in faces, "surface")
        n = widths[side] if arm == "width" else 1
        require(line["column"] in (["0"] if n == 1 else [str(i + 1) for i in range(n)]), "column")


def progress(ctx, arm, items, make_command=command, reader=B79):
    """Only allow the native RESUME path after validating every saved row."""
    argv, _ = make_command(arm)
    folder = ctx.run_dir(argv[-1])
    require(not folder.is_symlink() and not folder.is_junction(), "output link")
    if not folder.exists():
        return 0
    config = folder / "config.json"
    cfg = ondisk.RunConfig.read(config).as_dict()
    check_config(cfg, arm, code_state.commit(ctx.root, short=False), make_command, reader)
    ids = runs.pred_pids(folder)
    require(len(set(ids)) == len(ids) and set(ids) <= items.keys(), "prediction roster")
    if ids:
        preds = runs.preds(folder, pids=ids)
        require(set(preds) == set(ids), "missing predictions")
        for pid, row in preds.items():
            check_row(pid, row, items[pid], arm, reader)
    return len(ids)


def run_arm(ctx, arm, items, make_command=command, reader=B79):
    argv, read = make_command(arm)
    dst = argv[-1]
    n = progress(ctx, arm, items, make_command, reader)
    if n < len(items):
        gpufree.check(ctx)
        env = dict(read, **VERSION)
        if n:
            env["RESUME"] = "1"
        ctx.run(argv, env, UNSET, writes=dst)
    if not ctx.live:
        return {}
    require(progress(ctx, arm, items, make_command, reader) == len(items), "incomplete read")
    folder = ctx.run_dir(dst)
    return dict(
        run=dst,
        reused=n,
        n=len(items),
        config_sha=digest(folder / "config.json"),
        preds_sha=digest(folder / "preds.parquet"),
    )


def decide(result):
    verdict = "READ" if result else "REHEARSED"
    return dict(verdict=verdict, line=f"VERDICT I-686: {verdict}", inputs=INPUTS, lm=PIN, arms=result)


def screen(profile, ctx, _src, _done, *, arms=tuple(DEST), make_command=command, reader=B79):
    destinations = {arm: make_command(arm)[0][-1] for arm in arms}
    try:
        ids = roster(ctx, destinations)
        items = inputs(ctx.root, ids)
        guards(ctx.root, ids, reader)
        for arm in arms:
            progress(ctx, arm, items, make_command, reader)
            argv, read = make_command(arm)
            require(argv[1] == reader.model.as_posix(), "command reader")
            env = dict(read, **VERSION, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1")
            rc, text = ctx.run(argv, env, UNSET, capture=True)
            if ctx.mode != "plan":
                require(rc == 0 and f"edges none, envelope candidates 0, DETR_DIR {BOXES} " in text, "input validation")
        if ctx.preflight_only:
            raise profilejob.Preflight
        result = {}
        for arm in arms:
            if ctx.live:
                require(roster(ctx, destinations) == ids and inputs(ctx.root, ids) == items, "input drift")
                guards(ctx.root, ids, reader)
            output = run_arm(ctx, arm, items, make_command, reader)
            if ctx.live:
                result[arm] = output
        return profile.decide(result)
    except (OSError, ValueError, KeyError, di.DetrInputError, fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    common.PROFILE,
    # Inherit the LB profile harness. B79 came from i472_pair, so it lacks a train_face profile recipe.
    title="ED III B79 paired q95 validation",
    question="Can we read the same 150 objects whole and with width splitting?",
    rule="Only COLUMNS changes. Pin every face, detector, LM and reader. No scoring.",
    arms=tuple(profilejob.Arm(f"_i686_ed3_{arm}", ()) for arm in DEST),
    decide=decide,
    screen=screen,
)


def replication(seed, weights, combined):
    """I-472. Only the paired model and destinations differ from F-0657. No seed ranking."""
    require(seed in (80, 81), "replication seed")
    reader = Reader(common.MODEL.with_name(f"mp-face-472b{seed}"), weights, combined)

    def paired_command(arm):
        argv, env = command(arm)
        dst = f"i472-ed3-{arm}.{reader.model.name}.sign"
        return [argv[0], reader.model.as_posix(), SRC, dst], env

    def receipt(result):
        rec = decide(result)
        return dict(rec, line=f"VERDICT I-472: {rec['verdict']}", seed=seed, reader_sha1=reader.combined)

    return replace(
        PROFILE,
        card="I-472",
        title=f"ED III B{seed} paired q95 validation",
        arms=tuple(profilejob.Arm(f"_i472_ed3_b{seed}_{arm}", ()) for arm in DEST),
        decide=receipt,
        screen=partial(screen, make_command=paired_command, reader=reader),
    )
