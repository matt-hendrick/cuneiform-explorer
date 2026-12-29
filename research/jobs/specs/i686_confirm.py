"""I-686. One direct, nominated ordinary confirmation read. Never scores or adopts.

Not runnable until a reviewed spec binds an Approval to one job, its plan SHA-256,
authorization record and independent review. No command-line, environment or recipe
default grants access. Keep nomination evidence, plan and outputs private.
The approved plan pins a separate logs/<job>.review.json covering exposure,
object aliases, exclusions and live geometry. Recheck the actual files on
each prepare pass, independently of that review. Never substitute
validation geometry. No sealed sets, paired arm, inherited beams or resume.
"""

import re
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from cuneiform import edges, envelope, evalsets, facecrops, idaliases, records, recipefile, runs, sign_reads, unread
from cuneiform import sparse_redetection as sr
from cuneiform.jobs import gpufree, profilejob, steps, testread
from cuneiform.paths import repo_files
from cuneiform.portable import release
from cuneiform.reader import decode
from cuneiform.release import exclusions
from cuneiform.release.config import MeasureConfig
from jobs.specs import i686_cal_detr as detector, i686_lb_detr as sparse
from jobs.specs import i686_wlive as live, i717_original as joint, i724_decoder as refit
from jobs.specs.i686_wlive import digest, pinned
from jobs.specs.i713_validate import local, sha1, signature


@dataclass(frozen=True)
class Approval:
    job: str
    code: str
    authority: str
    plan_sha256: str
    nomination_sha256: str


APPROVAL: Approval | None = None
ORDINARY = dict(ur3="ur3-t150", ob="ob-genres", na="na-test", mb="mb-test2v3", nb="nb-ebl-test")
ADDED = {p: f"{p}-test" for p in ("ach", "ed3", "lb", "oa", "oakk")}
D6_PHOTOS = "data/derived/i541_d6/photos_sets_v1"


def require(ok, message):
    if not ok:
        raise ValueError(f"I-686 confirmation: {message}")


def approved(ctx, approval=None):
    a = approval if approval is not None else APPROVAL
    if not a or a.job != ctx.job or not a.authority.strip():
        raise ValueError("I-686 confirmation: unbound authorization")
    plan = pinned(ctx.root / "logs" / f"{a.job}.plan.json", a.plan_sha256)
    require(plan["set"] == a.code and plan["role"] == "final_test" and plan["score_parse"] in ("v5", "v7"),
            "unapproved panel")
    p = plan["period"]
    require((ORDINARY | ADDED).get(p) == a.code, "not a nominated ordinary panel")
    routes = ("E24-native",) if p in ADDED else ("W", "E24", "E24-refit")
    require(plan["route"] in routes, "route")
    entry = evalsets.CATALOGUE.sets[a.code]
    require(entry.period == p and entry.role == "test"
            and a.code in evalsets.CATALOGUE.active(p) and a.code not in evalsets.CATALOGUE.sealed(), "not active test")
    return a, plan


def guarded(root, a, plan, ids):
    p, route = plan["period"], plan["route"]
    arm = live.W if route == "W" else joint.candidate(root)
    model = local(root, arm.model)
    require(unread.reader_sha1(model) == arm.reader and sha1(model / "face.pt") == arm.weights, "reader drift")
    problem = evalsets.lineage_problem(model, ids, unknown_ok=False, every_frozen=True, apart=False)
    require(problem is None, problem)
    require(not testread.unaccepted(evalsets.lineage_hits(model, ids), ()), "strict lineage hits")

    recipe = pinned(recipefile.path(root), plan["recipe_sha256"])
    if p in ADDED:
        rows = sign_reads.load(repo_files.benchmark_path("sign_reads_v1_e24_candidate.json", root),
                               "5da420d72dc009c6d2e64c752faa6aeb510af42b35f1e8eed81185a96e4bef50")
        sign_reads.verify(p, rows[p], local(root, "data"))
        recipe = sign_reads.extend(recipe, rows)
    entry = recipefile.resolved(recipe, p, "read")
    settings = release.read_settings(entry)[0]
    if route == "E24-refit":
        name, lm = refit.refit(root, p, ids)
    else:
        name = entry["LM_PATH"]["value"]
        lm = local(root, name)
    version = dict(live.VERSION, GOLD_PARSE="v7" if route in ("E24-refit", "E24-native") else "v5")
    identity = dict(period=p, route=route, model=arm.model, weights=arm.weights, reader=arm.reader,
                    native=version, settings=settings, lm=name, lm_sha256=digest(lm),
                    sources=digest(evalsets.lm_sources_path(lm)))
    require(signature(identity) == a.nomination_sha256, "nominated decoder or reader changed")
    if route != "E24-refit":
        problem, _ = evalsets.lm_read_problem(decode.load_lm(str(lm)), ids, str(lm), near_copies="v6", same_object="v6")
        require(problem is None, problem)
    return arm, model, lm, identity


def verify_files(root, facts, photos="data/img"):
    """Reopen the nominated inputs even when the exposure review returned cached facts."""
    folder = Path(facts["folder"])
    crops = facts["crops"]
    paths = facts["paths"]
    for pid, row in facts["source"].items():
        photo = local(root, f"{photos}/{pid}.jpg")
        require(digest(photo) == row["sha256"], f"photo drift: {pid}")
    require(digest(root / folder / "faces/faces.json") == facts["face_manifest_sha256"], "face manifest")
    faces = detector.crops(root / folder, facts["source"], crops["faces"])
    merged = Path(paths["DETR_DIR"])
    base = merged.with_name(merged.name.removesuffix("_up2"))
    require(sr.merged_dir(base) == merged, "expected merged detector")
    sparse_dir = sr.sparse_dir(folder / "faces", base)
    require(live.bundle(root / base)[0] == facts["base_sha256"]
            and live.bundle(root / sr.redo_dir(base))[0] == facts["retry_sha256"], "sparse detector bytes")
    summary = sparse.verify_outputs(root, faces, base, sparse_dir)
    require(live.bundle(root / merged)[1] == facts["boxes"], "detector bytes")
    summary.pop("merged_sha256")
    require(summary == facts["merged"], "detector summary")
    if facts["envelopes"]:
        verify_envelopes(root, facts)


def verify_envelopes(root, facts):
    paths = facts["paths"]
    crops = facts["crops"]["envelopes"]
    env = root / paths["ENVELOPE_DIR"]
    require(digest(env / "faces.json") == facts["envelope_manifest_sha256"], "envelope manifest")
    manifest = facecrops.load_manifest(env)
    require(envelope.builder_names(manifest["builder"], "v0")
            and sorted(manifest["tablets"]) == sorted(facts["source"]), "envelope roster")
    photos = facts["envelope_photos"]
    require(set(photos) <= set(facts["envelopes"]), "envelope photo roster")
    for row in photos.values():
        require(digest(local(root, row["path"])) == row["sha256"], "envelope photograph")
    found = {}
    for pid in facts["source"]:
        present, _ = facecrops.faces_of(manifest, env, pid)
        for side, path in present.items():
            name = facecrops.crop_name(pid, side)
            require(pid in photos and path == env / name, f"envelope view: {pid} {side}")
            found[name] = digest(path)
    require(found == crops, "envelope crops")
    boxes = root / paths["ENVELOPE_DETR_DIR"]
    require(live.bundle(boxes)[1] == facts["env_boxes"], "envelope detector bytes")


def reviewed_panel(root, a, ids, plan):
    """Compare the independent exposure review to the nominated route and live identities.

    The reviewer supplies the full disallowed roster, including exposure beyond the
    panel. The model, LM and frozen roster checks still run against current inputs.
    """
    pin = plan["exposure_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", pin), "panel exposure digest")
    review = live.pinned(root / "logs" / f"{a.job}.review.json", pin)
    require(review["set"] == a.code and review["nomination_sha256"] == a.nomination_sha256, "panel nomination")
    require(review["exclusions"] == plan["exclusions"] and review["refusals"] == plan["refusals"],
            "reviewed exclusions")
    aliases = idaliases.close(ids)
    denied = review["disallowed"]
    require(isinstance(denied, list) and all(isinstance(i, str) and i and i == i.strip() for i in denied),
            "disallowed IDs")
    blocked = set(denied) | set(plan["exclusions"]) | set(plan["refusals"])
    require(sorted(aliases) == review["aliases"] and not aliases & idaliases.close(blocked), "panel exposure")
    return review["layout"]


def layout(ctx, a, p, ids, plan):
    facts = reviewed_panel(ctx.root, a, ids, plan)
    require(signature(facts) == plan["layout_sha256"] and sorted(facts["source"]) == ids, "layout drift")
    folder = ctx.root / facts["folder"]
    types = folder / ("types.json" if p in ADDED else "object_types.json")
    require((folder / "ids.txt").read_text(encoding="utf-8").splitlines() == ids
            and digest(types) == plan["types_sha256"], "prepared roster or types")
    require(edges.version() == "v3" and facts["surfaces"] == edges.record(p, "v3")["surfaces"], "edge policy")
    require(all(facts["source"][i]["sha256"] for i in ids)
            and all(Path(name).with_suffix(".json").name in facts["boxes"] for name in facts["crops"]["faces"]),
            "face inputs")
    extra = facts["crops"].get("envelopes", {})
    require(all(Path(name).with_suffix(".json").name in facts["env_boxes"] for name in extra), "envelope detector")
    candidates = sorted(envelope.candidates(ids))
    require(all(name.rsplit("_", 1)[0] in candidates for name in extra), "unexpected envelope")
    paths = facts["paths"]
    keys = {"DETR_DIR", "OBJECT_TYPES"}
    if candidates:
        keys.update(("ENVELOPE_DIR", "ENVELOPE_DETR_DIR"))
    require(set(paths) == keys and all(paths.values()) and candidates == facts["envelopes"]
            and (ctx.root / paths["OBJECT_TYPES"]) == types
            and paths["DETR_DIR"] == facts["merged"]["dir"], "detector or envelope inputs")
    verify_files(ctx.root, facts, D6_PHOTOS if p in ADDED else "data/img")
    return facts


def roster(code, dst, plan):
    frozen = frozenset(next(names for c, role, names, _ in evalsets.frozen_sets() if c == code and role == "test"))
    mc = MeasureConfig(set=code, label=code, status="final_test", run=dst, why="nominated route", model_label=None,
                       exclusions=plan["exclusions"], refusals=plan["refusals"], screen=plan["screen"])
    # As in measure_regen.set_rules, a partial forward version cannot be a final_test measure.
    require(not (mc.exclusions or mc.refusals) or len(evalsets.forward_chain(code)) == 1, "partial forward version")
    positive = frozen.difference(mc.exclusions, mc.refusals)
    require(exclusions.screen_problem(mc) is None and not exclusions.accounting(mc, frozen, set(positive)), "exclusions")
    ids = sorted(positive)
    require(ids and signature(ids) == plan["roster_sha256"]
            and len(idaliases.close(ids)) == sum(len(idaliases.close([i])) for i in ids), "panel roster")
    return ids


def reference_signature(code, ids):
    fixes = runs.set_gold_files(code)
    paths = {i: fixes.get(i, runs.GOLD / (i + ".atf")) for i in ids}
    missing = {i for i, path in paths.items() if not path.exists()}
    # F-0021. Keep the whole photo roster and explicitly account for one unscored tablet.
    require(missing == ({"P406443"} if code == "ur3-t150" else set()), "unexpected reference coverage")
    return signature({i: None if i in missing else digest(path) for i, path in paths.items()})


def prepare(ctx, a, plan):
    p, code = plan["period"], plan["set"]
    src = f"_i686_confirm_{p}_{a.plan_sha256[:16]}"
    dst = f"{code}.i686-{plan['route']}-{a.plan_sha256[:16]}.beam"
    ids = roster(code, dst, plan)
    require(len(repo_files.run_places(src, ctx.root)) <= 1, "multiple sources")
    require(records.read_set_code(ids, src, dst)[0] == code and edges.read_period(ids, p, names=(src, dst))[0] == p,
            "set or period mismatch")
    require(runs.gold_set_of_run(dst) == plan["gold_set"] == (code if runs.set_gold(code) else None), "gold set")
    arm, model, lm, identity = guarded(ctx.root, a, plan, ids)
    facts = layout(ctx, a, p, ids, plan)
    require(set(runs.set_gold(code)).issubset(ids), "correction outside eligible roster")
    if p in ADDED:
        # The private plan binds eligible text hashes from this exact D6 file.
        require(plan["score_parse"] == "v7" and not plan["gold_set"]
                and digest(repo_files.benchmark_path(f"{p}_sets_v1.json", ctx.root)) == plan["d6_sha256"], "D6 drift")
    else:
        require(reference_signature(code, ids) == plan["gold_sha256"], "reference drift")
    settings = identity["settings"]
    read = dict(settings["env"], **facts["paths"], READ_PERIOD=p, LIVE_CROP="v1", LM_PATH=identity["lm"],
                NEAR_COPIES="v6", LM_SAME_OBJECT="v6")
    require(read.keys().isdisjoint(live.UNSET) and read.keys().isdisjoint(identity["native"])
            and settings["crop_quality"] == 95
            and settings["live_crop"] == "v1", "unsafe read options")
    argv = [*steps.FACE_INFER, arm.model, src, dst]
    photos = "data/img"
    if p in ADDED:
        photos = local(ctx.root, D6_PHOTOS).resolve().as_posix()
        argv.extend(["--photos", photos])
    return arm, dict(**facts, argv=argv, read=read, src=src, dst=dst, photo_root=photos,
                     ids=ids, settings=settings, model=model, lm=lm, cohort=(code, code, len(ids)),
                     native=identity["native"])


def fresh(ctx, j):
    dst = j["dst"]
    require(not repo_files.run_places(dst, ctx.root) and not ctx.run_dir(dst).is_symlink(), "destination occupied")


def screen(profile, ctx, _src, _done, *, approval=None):
    try:
        a, plan = approved(ctx, approval)
        arm, j = prepare(ctx, a, plan)
        fresh(ctx, j)
        if ctx.preflight_only:
            raise profilejob.Preflight
        n = len(j["envelopes"])
        env = dict(j["read"], **j["native"])
        clear = {*live.UNSET, *j["settings"]["unset"], "ENVELOPE_DIR", "ENVELOPE_DETR_DIR"}
        unset = tuple(sorted(clear - env.keys()))
        if ctx.live:
            live.common.prepare_source(ctx, j["ids"], j["src"], j["dst"], j["folder"])
        if ctx.live or ctx.mode == "plan":
            rc, report = ctx.run(j["argv"], dict(env, INPUTS_ONLY="1", CUDA_VISIBLE_DEVICES="-1"), unset, capture=True)
            if ctx.live:
                require(rc == 0 and live.input_report(j, envelope_count=n) in report.splitlines(), "input report")
                require((arm, j) == prepare(ctx, a, plan), "changed inputs")
                fresh(ctx, j)
        gpufree.check(ctx)
        ctx.run(j["argv"], env, unset, writes=j["dst"])
        if ctx.live:
            result = live.outputs(ctx, plan["period"], j, arm, envelope_count=n)
            result["confirmation"] = result.pop("validation")
            require((arm, j) == prepare(ctx, a, plan), "changed inputs")
            return profile.decide(dict(read=result, plan_sha256=a.plan_sha256, native=j["native"],
                                       nomination_sha256=a.nomination_sha256, score_parse=plan["score_parse"]))
        return profile.decide({})
    except (OSError, ValueError, KeyError, StopIteration, facecrops.FaceSetError, live.di.DetrInputError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})


def decide(result):
    status = "READ" if result else "REHEARSED"
    return dict(verdict=status, line="VERDICT I-686: " + status, **result)


PROFILE = replace(
    live.PROFILE, title="Nominated reader confirmation",
    question="Can the nominated route produce the complete independently authorized read?",
    rule="Only the approved route. No scoring or promotion.",
    arms=tuple(profilejob.Arm("_i686_confirm_" + stage, ()) for stage in ("inputs", "read")),
    screen=screen, decide=decide,
)


def nominated(approval: Approval):
    """Bind exactly one job, keeping the unbound profile inert."""
    return replace(PROFILE, screen=partial(screen, approval=approval))
