"""I-686 W matched validation on eligible MB, NA, NB and OB. No scores or record changes.

Read-only guards before live mode. Live stages empty sources, checks all live dimensions
on CPU before GPU, then writes four new, explicitly restricted research reads.
The NB destination selects its corrected gold version. Its nine exclusions
are intentional. All four are diagnostic subsets, never reads of record.
Before fitting, verify the scored parser, revision, gold set and subset
against the verdict. The native settings here do not replace a run summary.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from cuneiform import atf, edges, envelope, evalsets, idaliases, objecttypes, ondisk, records, runs, unread
from cuneiform import detr_inputs as di, recipebehaviour, recipefile, tokenoptions
from cuneiform import photo_identity as pi
from cuneiform.jobs import gpufree, profilejob
from cuneiform.paths import repo_files
from cuneiform.paths.data_root import data_of
from cuneiform.portable import release, reader_paths
from cuneiform.reader import decode
from jobs.specs import i686_cal_detr as detector, i686_lb_read as common
from jobs.specs.i686_cal_detr import pinned
from jobs.specs.i686_lb_detr import digest

PREP = detector.PREP
VERDICT = "11e5d1d480ad6b233eb19a3b58ee6cdf6862a4d32eabdd75a252af9acecc4cef"
INV = "9274d25dce52fdecc4b40fa770e57fd2bb09252e6479d73e5cced577f1820c23"
EXPOSURE = "0c4b39c1c36905875f44eaa95bc0a8ead33229837d88796ddad06b44f8d55127"
MODEL = "data/models/mp-face-30"
READER = "f41006179f0d433c6f21ae323244d418b2342fda"
WEIGHTS = "217d309c5bad44be9c1b4145298928a2984ddfd4"
SETS = {
    "mb": ("mb-val3v3", "mb-val3", 65),
    "na": ("na-valv2", "na-val", 136),
    "nb": ("nb-ebl-valv2", "nb-ebl-valv2", 141),
    "ob": ("ob-val", "ob-val", 197),
}
PANELS = {**SETS, "ur3": ("ur3-val-readv3", None, 245)}
ENVELOPES = {"ob": 8, "ur3": 3}
UNSET = tuple(k for k in common.UNSET if k not in ("LIVE_CROP", "ENVELOPE_DIR", "ENVELOPE_DETR_DIR")) + (
    "FACES_DIR",
    "INPUTS_ONLY",
    "LINEAGE_UNKNOWN_OK",
    "LINEAGE_APART",
    "LM_UNRECORDED",
)
VERSION = dict(GOLD_PARSE="v5", GOLD_REVISION="v1", CDLI_SNAPSHOT="2026")


def require(ok, detail):
    if not ok:
        raise ValueError(f"I-686 W live: {detail}")


@dataclass(frozen=True)
class Reader:
    tag: str
    model: str
    reader: str
    weights: str
    periods: tuple[str, ...]
    study: str = "i686"


W = Reader("wlive", MODEL, READER, WEIGHTS, tuple(SETS))
B79 = Reader("blive", common.MODEL.as_posix(), common.READER, common.WEIGHTS, ("na", "nb"))


def names(p, ids, arm=W):
    require(p in arm.periods, "unexpected period")
    name = Path(arm.model).name
    code, inferred, n = PANELS[p]
    src = f"_{arm.study}_{arm.tag}_{p}"
    dst = f"{arm.study}-{arm.tag}-{p}.{name}.beam"
    if p == "nb":
        dst = f"{code}.{arm.study}-{arm.tag}-subset{n}.{name}.beam"
        fixes = set(runs.set_gold(code))
        require(runs.gold_set_of_run(dst) == code and len(fixes) == 2 and fixes <= set(ids), "NB corrections")
    require(
        records.read_set_code(ids, src, dst)[0] == inferred and edges.read_period(ids, p, names=(src, dst))[0] == p, p
    )
    return src, dst


def bundle(folder):
    hashes = {f.name: digest(f) for f in folder.glob("*.json")}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def check_settings(p, current, prior):
    # The v3 change adds Old Assyrian edges. Never waive a changed edge policy.
    require(prior["edges"] == "v2" and current["edges"] == edges.version() == "v3"
            and current == dict(prior, edges="v3")
            and edges.record(p, "v3") == edges.record(p, "v2"), "snapshot settings")


def routes(root, arm=W):
    inv = pinned(root / PREP.parent / "route/inventory.json", INV)
    flags = pinned(root / "logs/openai-beamready686/lm-exposure.json", EXPOSURE)
    meta = pinned(
        root / "logs/openai-beamready686/metadata.json",
        "8c690b556766556798965222b9f830f143cfd706b7a77a97a2f5fa5ef06dcd09",
    )
    inputs = pinned(root / PREP / "inputs.json", detector.INPUTS)
    verdict = pinned(repo_files.log_file("i686_cal_detr.verdict.json", root), VERDICT)
    require(verdict["verdict"] == "DETECTED" and verdict["inputs"] == detector.PIN, "detector")
    recipe = pinned(recipefile.path(root), "75f1222d1bebdab9de274eea2a1e1a4754b383672431b335d6459029222d1826")
    options = atf.gold_parse_options("v5")
    options.pop("dollar_surfaces")
    require(atf.GOLD_PARSE == "v5" and options == tokenoptions.DEFAULTS and runs.GOLD_REVISION == "v1", "native parse")
    data = data_of(root)
    model = data / Path(arm.model).relative_to("data")
    require(
        unread.reader_sha1(model) == arm.reader and hashlib.sha1((model / "face.pt").read_bytes()).hexdigest() == arm.weights,
        arm.tag,
    )
    frozen = {c: set(ids) for c, _, ids, _ in evalsets.frozen_sets() if c in {s[0] for s in PANELS.values()}}
    shared = set()
    jobs = {}
    for p in arm.periods:
        code, _, n = PANELS[p]
        folder = PREP / "q95" / p
        ids = inv[p]["ids"]
        blocked = flags[code]
        skip = set(blocked["union"])
        require(
            skip == set(blocked["visual"]) | set(blocked["lm"])
            and set(blocked["hard"] + blocked["unresolved"]) <= skip <= frozen[code],
            code,
        )
        require(inv[p]["set"] == code and ids == sorted(frozen[code] - skip) and len(ids) == n, p)
        aliases = idaliases.close(ids)
        require(
            not aliases & (shared | idaliases.close(skip | {"P304918"}))
            and sum(len(idaliases.close([i])) for i in ids) == len(aliases),
            "alias or exposure",
        )
        shared.update(aliases)
        source = inputs[p]["source"]
        require(ids == sorted(source) == (root / folder / "ids.txt").read_text().splitlines(), "ids")
        typ = folder / "object_types.json"
        require(
            objecttypes.object_types(ids, objecttypes.provided_types(root / typ))
            == {i: t["object_type"] for i, t in source.items()},
            "types",
        )
        for i in ids:
            require(digest(data / "img" / (i + ".jpg")) == source[i]["sha256"], i)
        src, dst = names(p, ids, arm)
        rd, name, lm = guarded_recipe(recipe, p, inv[p], meta[p + "-recipe"]["side_sha256"], model)
        check_settings(p, rd, inputs[p]["read"])
        jobs[p] = dict(
            src=src,
            dst=dst,
            ids=ids,
            folder=folder,
            argv=["scripts/recog/face_infer.py", arm.model, src, dst],
            source=source,
            model=model,
            lm=lm,
            settings=rd,
            **layout(root, p, source, verdict, dict(rd["env"], LM_PATH=name)),
        )
    return jobs


def guarded_recipe(recipe, p, inventory, side_hash, model):
    ids = inventory["ids"]
    data = model.parents[1]
    entry = recipefile.resolved(recipe, p, "read")
    rd = release.read_settings(entry)[0]
    require(
        entry["MODEL"]["value"] == MODEL and rd["live_crop"] == "v1" and rd["crop_quality"] == 95,
        "recipe",
    )
    name = entry["LM_PATH"]["value"]
    lm = data / Path(name).relative_to("data")
    require(
        digest(lm) == inventory["lm_sha256"] and digest(evalsets.lm_sources_path(lm)) == side_hash,
        "LM identity",
    )
    problem = evalsets.lineage_problem(model, ids, unknown_ok=False, every_frozen=True, apart=False)
    require(problem is None, problem)
    problem, _ = evalsets.lm_read_problem(decode.load_lm(str(lm)), ids, str(lm), near_copies="v6", same_object="v6")
    require(problem is None, problem)
    return rd, name, lm


def layout(root, p, source, verdict, env):
    ids = sorted(source)
    folder = PREP / "q95" / p
    typ = folder / "object_types.json"
    surfaces = {"na": [], "ur3": ["left"]}.get(p, ["left", "bottom", "top"])
    require(edges.version() == "v3" and edges.record(p, "v3")["surfaces"] == surfaces, p)
    det = folder / (f"i686_{p}_faces_up2" if p in ("mb", "ur3") else f"i686_cal_{p}_trf_up2")
    if p == "ur3":
        pin = "e65af68daf1928274ee46076b520312f7acb4663829c575ce84c430623fb226f"
        manifest = "ec6d277954f6e306b02cd16d3dc3e1eb1ffcae506d51fbab2dc39fa6adb708a5"
    elif p == "mb":
        pin = "a893fb1c1f52910586fd8e9118c1306265f8f816a61d400a4902f006c43911d3"
        manifest = "1c8140517bef29f1f7615edd83053d1ba87c9fcab97a52ace0ab3939b1fbe02d"
    else:
        pin = verdict["merged"][p]["merged_sha256"]
        manifest = detector.PERIODS[p][0]
    merged_pin, boxes = bundle(root / det)
    require(merged_pin == pin, "merged detector")
    env_boxes = {}
    summary = dict(di.summarize(root / det), dir=det.as_posix())
    if p not in ("mb", "ur3"):
        require(dict(summary, merged_sha256=pin) == verdict["merged"][p], "detector summary")
    crops = pinned(root / folder / "crops.json", manifest)
    require({f.stem + ".jpg" for f in di.box_files(root / det)} == set(crops["faces"]), "surface roster")
    read = dict(
        env,
        LIVE_CROP="v1",
        READ_PERIOD=p,
        DETR_DIR=det.as_posix(),
        OBJECT_TYPES=typ.as_posix(),
        NEAR_COPIES="v6",
        LM_SAME_OBJECT="v6",
    )
    cands = set(envelope.candidates(ids))
    require(
        cands == {i for i, r in source.items() if r["asset"] or "envelope" in r}
        and len(cands) == ENVELOPES.get(p, 0),
        "envelope roster",
    )
    if p in ENVELOPES:
        ed = folder / f"i686_{p}_envelopes"
        ec = folder / "envelopes"
        env_pin, env_boxes = bundle(root / ed)
        if p == "ur3":
            expected = "e8e1bc253858cc95f9b5ac2949a53fd014d40a54d5cd12f4b9f7f25a67b4e9cf"
            faces = "559e5497a2a959a27f361be9113eba4cf72b652169942fa56c6e23e68ae7e545"
        else:
            expected = "b2e52c1f868ccb7d3f59103835c0f7438d735ebae6a82c2cbc997c363ae0bc36"
            faces = "ffc98c9c8333d10f588b6eec81e71d241ed299099725cfe0606a70ee781be683"
        require(env_pin == expected, "envelope boxes")
        require(digest(root / ec / "faces.json") == faces, "envelope manifest")
        require(all(digest(root / ec / k) == v for k, v in crops["envelopes"].items()), "envelope crops")
        read.update(ENVELOPE_DIR=ec.as_posix(), ENVELOPE_DETR_DIR=ed.as_posix())
    return dict(boxes=boxes, env_boxes=env_boxes, read=read, merged=summary, surfaces=surfaces, crops=crops)


def check_tablet(j, i, row, stats, arm=W):
    require(
        row["pid"] == i
        and row["image"]["sha256"] == j["source"][i]["sha256"]
        and row["unread"]["model"]["sha1"] == arm.reader,
        i,
    )
    faces = {s for s in ("obverse", "reverse") if i + "_" + s[0] + ".jpg" in j["crops"]["faces"]}
    extras = {v for s, v in envelope.SURFACES.items() if i + "_" + s[0] + ".jpg" in j["crops"].get("envelopes", {})}
    require(set(row["faces_read"]) == faces | extras, i)
    for s in faces:
        require(pi.input_proven(row, pi.DETECTOR, s, j["boxes"][f"{i}_{s[0]}.json"]) is True, (i, s, "detector"))
    for face, s in envelope.SURFACES.items():
        if s in extras:
            stem = f"{i}_{face[0]}"
            require(pi.input_proven(row, pi.DETECTOR, s, j["env_boxes"][stem + ".json"]) is True, (i, s, "detector"))
            require(pi.input_proven(row, pi.CROPS, s, j["crops"]["envelopes"][stem + ".jpg"]) is True, (i, s, "crop"))
    a, b, c = (row.get(k, {}) for k in ("edges_read", "edges_unread", "edges_absent"))
    require(set(a) | set(b) | set(c) == set(j["surfaces"]) and len(a) + len(b) + len(c) == len(j["surfaces"]), i)
    require(all(line["surface"] in faces | extras | set(a) for line in row["lines"]), i)
    stats.update(
        objects=1,
        blank=int(not row["lines"]),
        skipped=len(row.get("faces_too_large", [])),
        edges_read=len(a),
        edges_unread=len(b),
    )


def outputs(ctx, p, j, arm=W, *, envelope_count=None):
    code, inferred, _ = j["cohort"] if "cohort" in j else PANELS[p]
    folder = ctx.run_dir(j["dst"])
    cfg = ondisk.RunConfig.read(folder / "config.json").as_dict()
    require(cfg["source_run"] == j["src"] and cfg["set_code"] == inferred and cfg["device"] == "cuda", "source")
    require(cfg["model"] == arm.model and cfg["env"] == j["read"] and cfg["detr_inputs"] == j["merged"], "route")
    identity = recipebehaviour.calibration_input(cfg)
    require(
        identity
        and identity["weights_vocab_sha1"] == arm.reader
        and reader_paths.matches_package(identity, j["model"], j["lm"], j["settings"]),
        "calibration identity",
    )
    route = cfg["crop_route"]
    require(
        route["route"] == "live"
        and route["live_crop"] == "v1"
        and route["photos"] == j.get("photo_root", "data/img")
        and pi.records_inputs(route)
        and route["jpeg_quality"] == 95
        and route["view_filter"]["version"] == "v0",
        "live",
    )
    edge = cfg["edges"]
    require(
        edge["version"] == "v3"
        and edge["period"] == p
        and edge["surfaces"] == j["surfaces"]
        and "i472_neighbour" not in edge,
        "edges",
    )
    expected = ENVELOPES.get(p, 0) if envelope_count is None else envelope_count
    require(cfg["envelope"]["version"] == "v0" and cfg["envelope"]["candidates"] == expected, "envelope")
    require(sorted(runs.pred_pids(folder)) == j["ids"], "output roster")
    stats = Counter()
    for i, row in runs.preds(folder, pids=j["ids"]).items():
        check_tablet(j, i, row, stats, arm)
    return dict(
        dst=j["dst"],
        validation=code,
        inferred=inferred,
        gold_set=runs.gold_set_of_run(j["dst"]),
        roster_sha256=digest(ctx.root / j["folder"] / "ids.txt"),
        objects_sha256=digest(ctx.root / j["read"]["OBJECT_TYPES"]),
        identity=identity,
        stats=dict(stats),
        config_sha=digest(folder / "config.json"),
        preds_sha=digest(folder / "preds.parquet"),
    )


def decide(result):
    verdict = "READ" if result else "REHEARSED"
    return dict(
        verdict=verdict,
        line="VERDICT I-686: " + verdict,
        detector=VERDICT,
        inventory=INV,
        exposure=EXPOSURE,
        native=VERSION,
        reads=result,
    )


def input_report(j, *, envelope_count=None):
    edges_text = ",".join(j["surfaces"]) or "none"
    read = j["read"]
    n = envelope_count
    if n is None:
        n = ENVELOPES[read["READ_PERIOD"]] if "ENVELOPE_DIR" in read else 0
    env = f"{n} from {read['ENVELOPE_DIR']}" if "ENVELOPE_DIR" in read else "0"
    return (
        f"INPUTS OK: runs/{j['src']} ({len(j['ids'])} tablets): faces cut live, edges {edges_text}, "
        f"envelope candidates {env}, DETR_DIR {read['DETR_DIR']} (the model's lineage guard is the job's; nothing read or written)"
    )


def check_geometry(ctx, jobs, *, version=VERSION):
    for p, j in jobs.items():
        if ctx.live:
            common.prepare_source(ctx, j["ids"], j["src"], j["dst"], j["folder"])
        if ctx.live or ctx.mode == "plan":
            rc, msg = ctx.run(
                j["argv"],
                dict(j["read"], **version, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"),
                UNSET,
                capture=True,
            )
            if ctx.live:
                require(rc == 0 and input_report(j) in msg.splitlines(), p)


def screen(profile, ctx, _src, _done, *, arm=W):
    return read_routes(profile, ctx, routes, arm)


def read_routes(profile, ctx, prepare, arm, *, protocol=(VERSION, outputs)):
    version, collect = protocol
    try:
        jobs = prepare(ctx.root, arm)
        for j in jobs.values():
            require(not ctx.run_dir(j["dst"]).exists() and not ctx.run_dir(j["dst"]).is_symlink(), "destination exists")
        if ctx.preflight_only:
            raise profilejob.Preflight
        check_geometry(ctx, jobs, version=version)
        gpufree.check(ctx)
        result = {}
        for p, j in jobs.items():
            ctx.run(j["argv"], dict(j["read"], **version), UNSET, writes=j["dst"])
            if ctx.live:
                result[p] = collect(ctx, j["read"]["READ_PERIOD"], j, arm)
        if ctx.live:
            require(jobs == prepare(ctx.root, arm), "input drift")
        return profile.decide(result)
    except (OSError, ValueError, KeyError, di.DetrInputError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


PROFILE = replace(
    common.PROFILE,
    title="W live release route 539 validation objects",
    question="Can W emit complete guarded q95 validation runs?",
    rule="Fixed eligible subsets, live edges, normal recipe LM. No scoring.",
    arms=tuple(profilejob.Arm("_i686_wlive_" + p, ()) for p in SETS),
    screen=screen,
    decide=decide,
)
