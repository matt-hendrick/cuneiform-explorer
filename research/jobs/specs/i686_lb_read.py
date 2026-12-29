"""I-686. B79 validation signs only. Pin the completed detector verdict before scheduling."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath

from cuneiform import crop_set_build, edges, envelope, evalsets, idaliases, ondisk, records, runs, unread, viewfilter
from cuneiform.paths import repo_files
from cuneiform.paths.data_root import data_of
from cuneiform.jobs import gpufree, profilejob
from cuneiform.reader import decode, face_onnx, paired_seeds
from jobs.specs import i686_lb_detr as D

DETECTOR = Path("logs/i686_lb_detr.verdict.json")
DETECTOR_SHA256 = "eedf736c147d649465d62b2825bf343f2cbb813a7f50ecc86c5bcc5d0819c01e"
# Job arguments are repo-relative. Resolve local files separately for preflight.
MODEL = PurePosixPath("data/models/mp-face-472b79")
WEIGHTS = "3c3472f5a16170ffd5cfa4482a82995ba5208d8b"
READER = "2eec5706ce530efb5992727c483933c9527f2619"
LM = Path("logs/openai-mix686/v1/signlm_lb_4g_v7_v5_r2.pkl")
RECEIPT = LM.parent / "lb.receipt.json"
PIN = "47788b81fcf2fc04e778579fab8cf84b8a24d40e21c1ef150ca5e9ac23ee023d"
SRC, DST = "_i686_lb147", "i686-lb147.mp-face-472b79.sign"
ARGV = ["scripts/recog/face_infer.py", MODEL.as_posix(), SRC, DST]
READ = dict(
    READ_PERIOD="lb",
    NSCALE="detr",
    DETR_K="1.0",
    FACES_DIR=D.FACES.as_posix(),
    DETR_DIR=D.UP2.as_posix(),
    LM_PATH=LM.as_posix(),
    LM_ALPHA="0.3",
    LM_BETA="1.0",
    LM_BLANK="1",
    NEAR_COPIES="v6",
    LM_SAME_OBJECT="v6",
)
ENV = dict(READ, GOLD_PARSE="v7", GOLD_REVISION="v1", CDLI_SNAPSHOT="2026")
UNSET = (
    "PORTABLE_READ",
    "READER_ONNX",
    "READER_SHA1",
    "LM_SOURCES_FROM_SNAPSHOT",
    "COLUMN_DIR",
    "FACE_MAX_CELLS",
    "NBEST_DUMP",
    "READER_WITH_VOCAB_SHA1",
    "FACE_CLAHE",
    "LINE_MODEL",
    "NSCALE_MULT",
    "DETR_FALLBACK",
    "EDGES_DIR",
    "COLUMNS",
    "LOGP_CACHE",
    "LOGP_CACHE_DEVICE",
    "ENVELOPE_DIR",
    "ENVELOPE_DETR_DIR",
    "LIVE_CROP",
    "RESUME",
    "PIPELINE_LEGACY",
)


def require(ok, message):
    if not ok:
        raise ValueError(f"I-686 LB147: {message}")


def roster(root):
    D.frozen(root)
    ids = (root / D.PREP / "ids.txt").read_text(encoding="utf8").split()
    blocked = {paired_seeds.LB_HELD_OUT, "P363858", "P364062"}
    require(not idaliases.close(ids) & idaliases.close(blocked), "excluded object")
    require(sum(len(idaliases.close([i])) for i in ids) == len(idaliases.close(ids)), "duplicate object")
    require(records.read_set_code(ids, SRC, DST)[0] == "lb-val", "set")
    require(edges.read_period(ids, "lb", names=(SRC, DST))[0] == "lb", "period")
    require(edges.version() == "v2" and not edges.record("lb", "v2")["surfaces"], "edges")
    require(viewfilter.version() == "v0" and not envelope.candidates(ids), "view route")
    return ids


def detector(root):
    path = repo_files.log_file(DETECTOR.name, root)
    raw = path.read_bytes()
    record = json.loads(raw)
    require(record["verdict"] == "DETECTED" and record["inputs"] == D.PIN, "detector verdict")
    require(record["merged"] == D.complete(root, D.frozen(root)), "merged boxes")
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == DETECTOR_SHA256, f"unverified detector digest {digest}")
    return record["merged"]


def guards(root, ids):
    require(D.digest(root / RECEIPT) == PIN, "LM receipt")
    rec = json.loads((root / RECEIPT).read_bytes())
    lm = root / LM
    require(rec["lm"] == D.digest(lm) and rec["side"] == D.digest(lm.with_suffix(".sources.json")), "LM")
    require(unread.reader_sha1(data_of(root) / MODEL.relative_to("data")) == READER, "B79")
    require(face_onnx.reader_sha1(data_of(root) / MODEL.relative_to("data"), None) == WEIGHTS, "weights")
    error = evalsets.lineage_problem(data_of(root) / MODEL.relative_to("data"), ids, unknown_ok=False, every_frozen=True)
    require(error is None, error)
    model = decode.load_lm(str(lm))
    require(model.build["texts_used"] == rec["n"] == 3074 and model.build["gold_parse"] == "v7", "fit")
    error, _ = evalsets.lm_read_problem(model, ids, str(lm), near_copies="v6", same_object="v6")
    require(error is None, error)


def prepare_source(ctx, ids, source_name, dest, prep):
    src = ctx.run_dir(source_name)
    D.fresh(ctx.root, (ctx.run_dir(dest),))
    require(not src.is_symlink() and not src.is_junction(), "source link")
    if not src.exists():
        crop_set_build.source_run_from_list(src, ctx.root / prep / "ids.txt")
    folder = src / "tablets"
    require(list(src.iterdir()) == [folder] and not folder.is_symlink() and not folder.is_junction(), "source contents")
    require({f.name for f in folder.iterdir()} == set(ids), "source roster")
    require(
        all(
            f.is_dir() and not f.is_symlink() and not f.is_junction() and not any(f.iterdir()) for f in folder.iterdir()
        ),
        "source data",
    )


def outputs(ctx, ids, merged):
    folder = ctx.run_dir(DST)
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    require(cfg["source_run"] == SRC and cfg["set_code"] == "lb-val" and cfg["device"] == "cuda", "read")
    require(cfg["model"] == MODEL.as_posix() and cfg["model_sha1"] == WEIGHTS and cfg["env"] == READ, "settings")
    sha = hashlib.sha1((ctx.root / LM).read_bytes()).hexdigest()
    require(cfg["lm"] == dict(path=READ["LM_PATH"], sha1=sha, alpha=0.3, beta=1, blank=1), "beam")
    edge = cfg["edges"]
    require(edge["period"] == "lb" and edge["version"] == "v2" and not edge["surfaces"], "edge output")
    require("i472_neighbour" not in edge and cfg["envelope"]["candidates"] == 0, "extra views")
    require(cfg["crop_route"]["route"] == "saved" and cfg["crop_route"]["jpeg_quality"] == 95, "crop")
    require(
        cfg["faces_manifest_sha1"] == hashlib.sha1((ctx.root / D.FACES / "faces.json").read_bytes()).hexdigest(),
        "manifest",
    )
    require(cfg["detr_inputs"] == {k: v for k, v in merged.items() if k != "merged_sha256"}, "detector config")
    require(set(runs.pred_pids(folder)) == set(ids), "prediction roster")
    preds = runs.preds(folder, pids=ids)
    for pid, row in preds.items():
        require(row["faces_read"] == ["obverse", "reverse"] and not row.get("faces_too_large"), pid)
        require(all(line["surface"] in row["faces_read"] for line in row["lines"]), pid)
    return dict(
        config_sha=D.digest(folder / "config.json"),
        preds_sha=D.digest(folder / "preds.parquet"),
        output=hashlib.sha256(json.dumps(preds, sort_keys=True).encode()).hexdigest(),
        n=len(preds),
    )


def decide(result):
    label = "READ" if result else "REHEARSED"
    return dict(verdict=label, line=f"VERDICT I-686: {label}", detector=DETECTOR_SHA256, receipt=PIN, **result)


def validate_inputs(ctx, ids, source, command):
    argv, env, unset = command
    if ctx.mode != "plan":
        prepare_source(ctx, ids, *source)
    return ctx.run(argv, dict(env, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"), unset, capture=True)


def screen(p, ctx, _src, _done):
    try:
        merged = detector(ctx.root)
        ids = roster(ctx.root)
        guards(ctx.root, ids)
        rc, text = validate_inputs(ctx, ids, (SRC, DST, D.PREP), (ARGV, ENV, UNSET))
        if ctx.mode != "plan":
            require(rc == 0 and "edges none, envelope candidates 0," in text, "input validation")
        if ctx.preflight_only:
            raise profilejob.Preflight
        if ctx.live:
            require(detector(ctx.root) == merged and roster(ctx.root) == ids, "input drift")
            guards(ctx.root, ids)
            prepare_source(ctx, ids, SRC, DST, D.PREP)
        gpufree.check(ctx)
        ctx.run(ARGV, ENV, UNSET, writes=DST)
        if ctx.live:
            require(detector(ctx.root) == merged, "detector drift")
            return p.decide(outputs(ctx, ids, merged))
        return p.decide({})
    except (OSError, ValueError, KeyError) as exc:
        ctx.stop(str(exc))
        return p.decide({})


PROFILE = replace(
    D.PROFILE,
    title="LB147 B79 live layout signs",
    question="Do all 147 validation pairs complete?",
    rule="Verified q95 crops and merged boxes, ordinary LB route, sign beam only. No scoring.",
    arms=tuple(profilejob.Arm(f"_i686_lb147_{s}", ()) for s in ("inputs", "read")),
    decide=decide,
    screen=screen,
)
