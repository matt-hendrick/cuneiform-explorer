"""I-686 OA150 B79 q95 research read. Set DETECTOR_SHA256 after independent detector verification.
No inference at import. For a read-only precheck call roster(root) and guards(root, ids) only.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path, PurePosixPath

from cuneiform import edges, envelope, evalsets, idaliases, ondisk, periods, records, runs, unread, viewfilter
from cuneiform import detr_inputs as di, facecrops as fc, readcounts, sparse_redetection as sr
from cuneiform.paths import repo_files
from cuneiform.paths.data_root import data_of
from cuneiform.jobs import gpufree, profilejob
from cuneiform.reader import decode, face_onnx, paired_seeds
from jobs.specs import i686_oa_detr as D
from jobs.specs.i686_lb_read import prepare_source, validate_inputs

common = D.common
DETECTOR = Path("logs/i686_oa_detr.verdict.json")
DETECTOR_SHA256 = "03f3fb62f997b6fac838e641be212fe612aaaa45da43213cb6860870b8081946"
# Job arguments are repo-relative. Resolve local files separately for preflight.
MODEL = PurePosixPath("data/models/mp-face-472b79")
WEIGHTS = "3c3472f5a16170ffd5cfa4482a82995ba5208d8b"
READER = "2eec5706ce530efb5992727c483933c9527f2619"
LM = Path("logs/openai-wcache686/signlm_oa_4g_v7_v5.pkl")
PIN = "579be627889a680e2007d177bf3e1bb316031d13ea9c8acdc766177b80bce448"
SIDE = "341ed7067b068003894782cb9c8c8ca4647bb08c0c87e10f27f1b99b864a0403"
LM_SHA1 = "564b2fa43228e983ef986f0c6c7cfe0b324b0c2f"
STRIPS = D.PREP / "faces_edges"
SURFACES = ["left", "bottom", "top"]
ENV_IN = PurePosixPath("data/ext/detr_in/d6_oa_val_envelope")
ENV_OUT = PurePosixPath("data/ext/detr_out/d6_oa_val_envelope_trf")
SRC, DST = "_i686_oa150", "i686-oa150.mp-face-472b79.sign"
ARGV = ["scripts/studies/i472_read.py", MODEL.as_posix(), SRC, DST]
READ = dict(
    READ_PERIOD="oa",
    NSCALE="detr",
    DETR_K="1.0",
    FACES_DIR=D.FACES.as_posix(),
    DETR_DIR=sr.merged_dir(D.BASE).as_posix(),
    EDGES_DIR=STRIPS.as_posix(),
    ENVELOPE_DIR=ENV_IN.as_posix(),
    ENVELOPE_DETR_DIR=ENV_OUT.as_posix(),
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
    "COLUMNS",
    "LOGP_CACHE",
    "LOGP_CACHE_DEVICE",
    "LIVE_CROP",
    "RESUME",
    "PIPELINE_LEGACY",
    "INPUTS_ONLY",
    "LM_UNRECORDED",
    "LINEAGE_UNKNOWN_OK",
    "LINEAGE_APART",
    "OBJECT_TYPES",
)


def require(ok, message):
    if not ok:
        raise ValueError(f"I-686 OA150: {message}")


def digest(p):
    return common.digest(p)


def roster(root):
    D.frozen(root)
    ids = (root / D.PREP / "ids.txt").read_text(encoding="utf8").split()
    require(paired_seeds.LB_HELD_OUT not in idaliases.close(ids), "excluded object")
    require(sum(len(idaliases.close([i])) for i in ids) == len(idaliases.close(ids)), "aliases")
    require(records.read_set_code(ids, SRC, DST)[0] == "oa-val", "set")
    require(edges.read_period(ids, "oa", names=(SRC, DST))[0] == "oa", "period")
    require(
        edges.version() == "v2" and not edges.record("oa", "v2")["surfaces"] and viewfilter.version() == "v0",
        "release settings",
    )
    frozen = next(row for code, _, row, _ in evalsets.frozen_sets() if code == "oa-val")
    require(sorted(ids) == sorted(frozen), "exact pilot roster")
    donor = periods.get("oa").group
    require(donor == "ob" and edges.record(donor, "v2")["surfaces"] == SURFACES, "borrowed pilot surfaces")
    doc = json.loads((root / D.PREP / "verified.json").read_bytes())
    require(digest(root / STRIPS / "edges.json") == doc["edges_manifest"], "edge manifest")
    em = fc.load_edges(root / STRIPS)
    require(edges.check_set(em, root / D.FACES, "v2", "v0", root / STRIPS) is None, "strip route")
    require(set(em["tablets"]) == set(ids) and em["jpeg_quality"] == 95 and not doc["guard_q95"], "strip identity")
    require({f.name for f in (root / STRIPS).iterdir()} == set(doc["strips"]) | {"edges.json"}, "strip folder")
    require(len(doc["strips"]) == 560 and sum(doc["available"][s] for s in SURFACES) == 419, "strip counts")
    for name, row in doc["strips"].items():
        require(digest(root / STRIPS / name) == row["sha256"], name)
    ev = doc["envelope"]
    require(digest(data_of(root) / ENV_IN.relative_to("data") / "faces.json") == ev["manifest"], "envelope manifest")
    manifest = fc.load_manifest(data_of(root) / ENV_IN.relative_to("data"))
    require(
        set(manifest["tablets"]) == set(ids)
        and manifest["jpeg_quality"] == 95
        and envelope.builder_names(manifest["builder"], "v0"),
        "envelope set",
    )
    names = set(ev["crops"])
    require(
        len(names) == 10 and names == {i + "_" + s for i in envelope.candidates(ids) for s in "or"}, "envelope roster"
    )
    require(
        {p.stem for p in (data_of(root) / ENV_IN.relative_to("data")).glob("*.jpg")} == names == {p.stem for p in di.box_files(data_of(root) / ENV_OUT.relative_to("data"))},
        "envelope files",
    )
    for name, row in ev["crops"].items():
        require(
            digest(data_of(root) / ENV_IN.relative_to("data") / (name + ".jpg")) == row["sha256"]
            and digest(data_of(root) / ENV_OUT.relative_to("data") / (name + ".json")) == row["box_sha256"],
            name,
        )
    summary = di.summarize(data_of(root) / ENV_OUT.relative_to("data"))
    summary["dir"] = ENV_OUT.as_posix()
    require(summary == ev["detector"], "envelope boxes")
    return ids


def detector(root):
    raw = repo_files.log_file(DETECTOR.name, root).read_bytes()
    record = json.loads(raw)
    require(record["verdict"] == "DETECTED" and record["inputs"] == D.PIN, "detector verdict")
    require(
        record["merged"] == common.verify_outputs(root, D.frozen(root), D.BASE, sr.sparse_dir(D.FACES, D.BASE)),
        "merged boxes",
    )
    h = hashlib.sha256(raw).hexdigest()
    require(h == DETECTOR_SHA256, f"unverified detector digest {h}")
    return record["merged"]


def guards(root, ids):
    # Managed job checkouts link logs back to the main checkout. Trust only
    # that root, keeping the no-links check below it and both content pins.
    p = (root / "logs").resolve(strict=True) / LM.relative_to("logs")
    side = p.with_suffix(".sources.json")
    require(all(x.resolve() == x and x.stat().st_nlink == 1 for x in (p, side)), "LM link")
    require(
        digest(p) == PIN and digest(side) == SIDE and hashlib.sha1(p.read_bytes()).hexdigest() == LM_SHA1, "LM digest"
    )
    lm = decode.SignLM.load(str(p))
    require(
        lm.build["texts_used"] == 4663
        and lm.build["gold_parse"] == "v7"
        and lm.build["period"] == "Old Assyrian"
        and lm.build["source_ids_file"] == side.name,
        "LM fit",
    )
    problem, _ = evalsets.lm_read_problem(lm, ids, str(p), near_copies="v6", same_object="v6")
    require(problem is None, problem)
    require(
        unread.reader_sha1(data_of(root) / MODEL.relative_to("data")) == READER and face_onnx.reader_sha1(data_of(root) / MODEL.relative_to("data"), None) == WEIGHTS, "reader"
    )
    problem = evalsets.lineage_problem(data_of(root) / MODEL.relative_to("data"), ids, unknown_ok=False, every_frozen=True)
    require(problem is None, problem)


def outputs(ctx, ids, merged):
    from cuneiform.reader import face_arrays
    from PIL import Image

    folder = ctx.run_dir(DST)
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    require(cfg["source_run"] == SRC and cfg["set_code"] == "oa-val" and cfg["device"] == "cuda", "read")
    require(
        cfg["script"] == ARGV[0]
        and cfg["model"] == MODEL.as_posix()
        and cfg["model_sha1"] == WEIGHTS
        and cfg["env"] == READ,
        "settings",
    )
    require(
        cfg["decoding"] == "beam + sign LM"
        and cfg["lm"] == dict(path=READ["LM_PATH"], sha1=LM_SHA1, alpha=0.3, beta=1, blank=1),
        "beam",
    )
    require(cfg["crop_route"]["route"] == "saved" and cfg["crop_route"]["jpeg_quality"] == 95, "crop")

    def sha1(p):
        return hashlib.sha1((ctx.root / p).read_bytes()).hexdigest()

    require(cfg["faces_manifest_sha1"] == sha1(D.FACES / "faces.json"), "faces")
    require(cfg["detr_inputs"] == {k: v for k, v in merged.items() if k != "merged_sha256"}, "detector config")
    ed = cfg["edges"]
    require(
        ed["period"] == "oa"
        and ed["i472_neighbour"] == "ob"
        and ed["version"] == "v2"
        and ed["surfaces"] == SURFACES
        and ed["route"] == "saved"
        and ed["manifest_sha1"] == sha1(STRIPS / "edges.json"),
        "edges",
    )
    ev = cfg["envelope"]
    require(
        ev["version"] == "v0"
        and ev["candidates"] == 5
        and ev["manifest_sha1"] == sha1(data_of(ctx.root) / ENV_IN.relative_to("data") / "faces.json")
        and ev["detr_checkpoint_sha1"] == di.CKPT_SHA1
        and ev["detr_backends"] == {"transformers": 10},
        "envelope",
    )
    require(sorted(runs.pred_pids(folder)) == sorted(ids), "prediction roster")
    preds = runs.preds(folder, pids=ids)
    strips = fc.load_edges(ctx.root / STRIPS)["tablets"]
    cands = set(envelope.candidates(ids))
    count = skips = 0
    for i, row in preds.items():
        extras = list(envelope.SURFACES.values()) if i in cands else []
        require(
            row["pid"] == i
            and row["faces_read"] == sorted(["obverse", "reverse", *extras])
            and not row.get("faces_too_large")
            and not row.get("faces_absent"),
            i,
        )
        require(row["envelope"]["read"] == extras and row["unread"]["model"] == dict(name=MODEL.name, sha1=READER), i)
        done, unread_edges, absent = row["edges_read"], row["edges_unread"], row["edges_absent"]
        require(
            set(done) | set(unread_edges) | set(absent) == set(SURFACES)
            and len(done) + len(unread_edges) + len(absent) == 3,
            i,
        )
        require(all(l["surface"] in row["faces_read"] or l["surface"] in done for l in row["lines"]), i)
        box = json.loads((ctx.root / READ["DETR_DIR"] / (i + "_o.json")).read_bytes())
        for s in SURFACES:
            entry = strips[i][s]
            if "absent" in entry:
                require(absent[s] == entry["absent"], i)
                continue
            with Image.open(ctx.root / STRIPS / entry["file"]) as img:
                n = face_arrays.detr_n(box["boxes"], img.height, 1.0)
            if n is None:
                require(unread_edges[s] == readcounts.EDGE_NO_SCALE, i)
                skips += 1
            else:
                require(done[s] == dict(view=entry["view"], rot=entry["rot"], n=n), i)
                count += 1
    require(count + skips == 419, "strip coverage")
    return dict(
        config_sha=digest(folder / "config.json"),
        preds_sha=digest(folder / "preds.parquet"),
        n=len(preds),
        strips_read=count,
        no_scale=skips,
    )


def decide(result):
    label = "READ" if result else "REHEARSED"
    return dict(
        verdict=label,
        line=f"VERDICT I-686: {label}",
        detector=DETECTOR_SHA256,
        lm=PIN,
        sidecar=SIDE,
        inputs=D.PIN,
        **result,
    )


def screen(p, ctx, _src, _done):
    try:
        merged = detector(ctx.root)
        ids = roster(ctx.root)
        guards(ctx.root, ids)
        rc, text = validate_inputs(ctx, ids, (SRC, DST, D.PREP), (ARGV, ENV, UNSET))
        if ctx.mode != "plan":
            require(
                rc == 0
                and f"edges left,bottom,top from {STRIPS.as_posix()}, envelope candidates 5 from {ENV_IN.as_posix()}, DETR_DIR {READ['DETR_DIR']} "
                in text,
                "input validation",
            )
        if ctx.preflight_only:
            raise profilejob.Preflight
        if ctx.live:
            require(detector(ctx.root) == merged and roster(ctx.root) == ids, "input drift")
            guards(ctx.root, ids)
            prepare_source(ctx, ids, SRC, DST, D.PREP)
        gpufree.check(ctx)
        ctx.run(ARGV, ENV, UNSET, writes=DST)
        if ctx.live:
            require(detector(ctx.root) == merged and roster(ctx.root) == ids, "detector drift")
            return p.decide(outputs(ctx, ids, merged))
        return p.decide({})
    except (OSError, ValueError, KeyError, di.DetrInputError, fc.FaceSetError) as exc:
        ctx.stop(str(exc))
        return p.decide({})


PROFILE = replace(
    D.PROFILE,
    title="OA150 B79 q95 beam and pilot edges",
    question="Do all 150 validation objects complete?",
    rule="Verified q95 crops and merged boxes, OA envelopes and pilot OB strips, sign beam only. No scoring.",
    arms=tuple(profilejob.Arm(f"_i686_oa150_{s}", ()) for s in ("inputs", "read")),
    decide=decide,
    screen=screen,
)
