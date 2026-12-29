"""I-724. Secondary direct E24 reads on I-717's six original validation panels.

The parent verifies I-717's v5 route. Only the child reads use the F-0735 v7
refits and record v7 parse provenance. No scoring, calibration or adoption.
"""

from dataclasses import replace

from cuneiform import evalsets, records, runs
from cuneiform.jobs import profilejob
from cuneiform.reader import decode
from jobs.specs import i686_wlive as live, i717_original as primary
from jobs.specs.i686_wlive import digest, require

VERSION = dict(live.VERSION, GOLD_PARSE="v7")
# Model and source sidecar SHA-256. MB also covers the Kassite subset.
PINS = {
    "ur3": (
        "logs/openai-wcache686/signlm_ur3_4g_v7_v5.pkl",
        "691f61fe558aaaef69b74f9b1d1f581d23be2628579eec392b76ae6e29b38ef5",
        "fa52349c661ee7bca39c6b4c5a2c855704267dda201e5e0a365da07651a52cc0",
    ),
    "ob": (
        "logs/openai-wcache686/signlm_ob_4g_v7_v5.pkl",
        "c6e961e514ce3b7b951c250cb7d0cbfaa64055ae18ff9932a829b162f2e7a9e7",
        "c41e33e498a9cd3f39883c07afaab1e693ca07c5356dad2d2c6860507e6d452d",
    ),
    "mb": (
        "logs/openai-decoder723/mb_v7_v5.pkl",
        "c00198062ff48593761aefbe326ed0234883dd46277ddddb39bc584e6554f947",
        "224c495035f4bf7c26af9312163500e004dcb58ed77d43e48422b5300c588d68",
    ),
    "na": (
        "logs/openai-decoder723/na_v7_v5.pkl",
        "858a7ae18fb0f675e8bbf93581ea6ad390e4f5d1d281c15a8694790e9929c102",
        "c05aaad6063192726844f92bc21e6d10b9e374101e23194f065d34395f75e8b4",
    ),
    "nb": (
        "logs/openai-decoder723/nb_v7_v5.pkl",
        "b1f0cf6664b0ff31d8a779e9959a86a1a87c32c8546b9915a83c6b7ca1515950",
        "0db4f41331392c8797beba7b2c3026337e502ac59688c777ebe5973e7a6830be",
    ),
}


def refit(root, period, ids):
    name, model, sources = PINS[period]
    path = root / name
    require(digest(path) == model and digest(evalsets.lm_sources_path(path)) == sources, f"{period} refit identity")
    lm = decode.load_lm(str(path))
    require(lm.build["gold_parse"] == "v7" and lm.build["frozen_relatives"]["version"] == "v5", "refit build")
    problem, _ = evalsets.lm_read_problem(lm, ids, str(path), near_copies="v6", same_object="v6")
    require(problem is None, problem)
    return name, path


def prepare(root, arm):
    jobs = {}
    for panel, job in primary.prepare(root, arm).items():
        period = job["read"]["READ_PERIOD"]
        name, path = refit(root, period, job["ids"])
        src = f"_i724_e24_{panel}"
        dst = job["dst"].replace("i717-e24-", "i724-e24-")
        require(dst != job["dst"] and src != job["src"] and digest(job["lm"]) != PINS[period][1], "primary identity")
        inferred = job.get("cohort", live.PANELS[period])[1]
        require(records.read_set_code(job["ids"], src, dst)[0] == inferred
                and runs.gold_set_of_run(dst) == runs.gold_set_of_run(job["dst"]), "validation identity")
        read = dict(job["read"], LM_PATH=name)
        require("LOGP_CACHE" not in read and "LOGP_CACHE_DEVICE" not in read, "unexpected replay")
        jobs[panel] = dict(job, read=read, lm=path, src=src, dst=dst, argv=[*job["argv"][:2], src, dst])
    return jobs


def collect(ctx, period, job, arm):
    result = live.outputs(ctx, period, job, arm)
    rows = runs.preds(ctx.run_dir(job["dst"]), pids=job["ids"])
    retries = {pid: sorted(row["scale_fallback"]) for pid, row in rows.items() if row.get("scale_fallback")}
    return dict(result, scale_fallback=retries)


def decide(result):
    require(not result or tuple(result) == primary.PANELS, "incomplete diagnostic")
    status = "READ" if result else "REHEARSED"
    return dict(verdict=status, line="VERDICT I-724: " + status, reads=result, native=VERSION, refits=PINS,
                training=primary.TRAIN_COMMIT, export=primary.EXPORT_SHA256, exposure=live.EXPOSURE)


def screen(profile, ctx, _src, _done):
    try:
        arm = primary.candidate(ctx.root)
    except (OSError, ValueError, KeyError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})
    return live.read_routes(profile, ctx, prepare, arm, protocol=(VERSION, collect))


PROFILE = replace(
    primary.PROFILE,
    card="I-724",
    title="Secondary E24 validation with the guarded v7 sign models",
    question="Can the same reader and layouts be decoded with the five F-0735 refits?",
    rule="Keep all 838 I-717 validation objects. Report retries separately. No adoption.",
    arms=tuple(profilejob.Arm("_i724_e24_" + p, ()) for p in primary.PANELS),
    screen=screen,
    decide=decide,
)
