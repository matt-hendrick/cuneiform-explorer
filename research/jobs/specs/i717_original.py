"""I-717. Final joint reader on the six screened original-period validation panels.

Training revision pinned to the clean restart. Pin i713_validate.bundle only after export review.
Use the reference route's v5 settings to decode. Score both readers together
under v7 separately, retaining the paired v5 sensitivity (F-0714).
"""

import re
from dataclasses import replace
from pathlib import Path

from cuneiform import idaliases, ondisk, unread
from cuneiform.jobs import profilejob
from cuneiform.paths import repo_files
from jobs.specs import i686_k54 as kassite, i686_wlive as live, i713_validate as pair, i717_train as train
from jobs.specs.i686_wlive import digest, pinned, require

TRAIN_COMMIT = "fa055d541fd47bb11652f819549204e111bf294a"
EXPORT_SHA256 = "38703091385718b6ede782664e77bd34659091867ed3b42d87b4eff7216d75f3"
MODEL = "data/models/mp-face-717s79e24"
PLAN = "04b574203d0a430feca1ef6f464ea04b6681dea0d914b88ba5ab3cff17cb97cf"
W_READS = "5f4f600f13b6460ed7ba4039c7966c3b33dcde464b452205c6d8bb20169985f7"
W_K54 = "b5b9a14e311832977ff43cf069b2223ea308140ca8742ec9d1e82639026eedf7"
W_UR3 = "959471df60b07f042a4bf27c56023e440e0c1d4b68bb691b638f47d9937dc1cd"
PANELS = (*live.PANELS, "k54")


def training(meta, verdict, plan):
    code = verdict["code_state"]
    require(verdict["card"] == "I-717" and verdict["job"] == "i717_train"
            and verdict["commit"] == code["commit"] == TRAIN_COMMIT and code["dirty"] is False
            and meta["code_state"] == code and meta["recipe"]["commit"] == TRAIN_COMMIT, "training revision")
    require(verdict["verdict"] == train.decide(verdict["epochs"])["verdict"] == "TRAINED - NEEDS VALIDATION",
            "incomplete training")
    require(meta["kept_epoch"] == 24 and meta["keep"] == "last" and meta["seed"] == 79 and meta["sel_pids"] == [],
            "epoch or selection")
    sched = meta["joint_schedule"]
    require(meta["joint_init"] == plan["init"] and sched["head"] == plan["init"]["state_sha256"]
            and sched["arm"] == "b" and tuple(sched["counts"]) == train.COUNTS
            and sched["plans"] == [e["digest"] for e in plan["epochs"]]
            and meta["train_index_sha256"] == plan["inputs"] and meta["profile_sha256"] == train.PROBE_SHA
            and meta["preflight_sha256"] == PLAN, "joint schedule")


def candidate(root):
    require(re.fullmatch("[0-9a-f]{40}", TRAIN_COMMIT) and re.fullmatch("[0-9a-f]{64}", EXPORT_SHA256),
            "joint export not pinned")
    model = pair.local(root, MODEL)
    require(pair.bundle(model) == EXPORT_SHA256, "joint export drift")
    meta = ondisk.ModelMeta.read(model / "meta.json").as_dict()
    verdict = pinned(repo_files.log_file("i717_train.verdict.json", root), meta["training_verdict_sha256"])
    training(meta, verdict, pinned(root / "logs/openai-plan717/preflight.json", PLAN))
    return live.Reader("e24", MODEL, unread.reader_sha1(model), pair.sha1(model / "face.pt"), tuple(live.PANELS), "i717")


def controls(root):
    # W's Ur III beam was replayed on CPU from CUDA emissions. It is not a registry run.
    folder = root / "logs/openai-label686/wur3"
    replay = pinned(folder / "beam.json", W_UR3)
    require(replay["arm"] == "beam" and replay["hits"] == 732 and replay["objects"] == 245, "W cache")
    path = folder / "wur3_245_beam"
    require(digest(path / "config.json") == "fab1ef4edc806afbea1084c32098683be46647168c5b9bb5d3ea8fdfc8ebb186"
            and digest(path / "preds.parquet") == "d973345d83654d6c14e9107c18e58f61e8d670472422ff49ea59f3511186f0f6",
            "W replay drift")
    refs = pinned(repo_files.log_file("i686_wlive.verdict.json", root), W_READS)["reads"]
    refs["k54"] = pinned(repo_files.log_file("i686_k54.verdict.json", root), W_K54)["reads"]["mb"]
    for ref in refs.values():
        path = repo_files.run_dir(ref["dst"], root)
        require(digest(path / "config.json") == ref["config_sha"] and digest(path / "preds.parquet") == ref["preds_sha"],
                "W reference drift")


def prepare(root, arm):
    require(candidate(root) == arm, "changed reader")
    controls(root)
    jobs = live.routes(root, arm)
    dst = f"i717-e24-k54.{Path(arm.model).name}.beam"
    jobs["k54"] = kassite.matched(root, arm, "_i717_e24_k54", dst)["mb"]
    # Primary read only. No 34 GiB cache for a speculative second decoder.
    ids = [i for j in jobs.values() for i in j["ids"]]
    require(tuple(jobs) == PANELS and len(ids) == len(set(ids)) == 838
            and len(idaliases.close(ids)) == sum(len(idaliases.close([i])) for i in ids), "panel overlap")
    return jobs


def screen(profile, ctx, _src, _done):
    try:
        arm = candidate(ctx.root)
    except (OSError, ValueError, KeyError) as exc:
        ctx.stop(str(exc))
        return profile.decide({})
    return live.read_routes(profile, ctx, prepare, arm)


def decide(result):
    require(not result or tuple(result) == PANELS, "incomplete panel")
    status = "READ" if result else "REHEARSED"
    return dict(verdict=status, line="VERDICT I-717: " + status, reads=result, training=TRAIN_COMMIT,
                export=EXPORT_SHA256, native=live.VERSION, controls=[W_READS, W_K54, W_UR3], exposure=live.EXPOSURE)


PROFILE = replace(
    live.PROFILE,
    card="I-717",
    title="Joint E24 on 838 screened original-period validation objects",
    question="Can the fresh reader reproduce the W release route on all six panels?",
    rule="Matched inputs, explicitly versioned sets, Kassite separate. No scoring or adoption.",
    arms=tuple(profilejob.Arm("_i717_e24_" + p, ()) for p in PANELS),
    screen=screen,
    decide=decide,
)
