"""I-472 original validation. Export both final checkpoints, then cache greedy CTC reads for paired scoring."""

import hashlib
import json
from functools import partial

from cuneiform import evalsets, ondisk, runs
from cuneiform.jobs import gpufree, profilejob, steps

ROOT = "logs/openai-original472"
PIN = "8349d594a3ebcb0e654001dd4d1427c43cead400112ad242b06277c79fc16dd3"
CPU = {"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "GOLD_PARSE": "v7"}
EXPORT = ["scripts/studies/i472_export.py", "logs", "data"]


def check_inputs(ctx, code, item):
    a, b = item["plan"]
    envs = [{k: v for k, v in c["env"].items() if k != "LOGP_CACHE"} for c in (a, b)]
    ctx.check(envs[0] == envs[1] and "LM_ALPHA" not in envs[0], f"{code} unequal settings or beam")
    fixed = runs.set_gold_files(runs.gold_set_of_run(a["argv"][-1]))
    ctx.check(sorted(fixed) == item["corrected"], f"{code} corrections changed")
    for pid, (sha, _, _) in item["references"].items():
        path = fixed.get(pid, runs.GOLD / (pid + ".atf"))
        ctx.check(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"{pid} reference changed")


def check_outputs(ctx, code, item):
    configs = []
    for cmd in item["plan"]:
        _, model, src, dst = cmd["argv"]
        cfg = ondisk.RunConfig.read(ctx.run_dir(dst) / "config.json").as_dict()
        ctx.check(cfg["model"] == model and cfg["source_run"] == src and cfg["set_code"] == code, f"{dst} wrong source")
        ctx.check(cfg["decoding"] == "greedy" and cfg["lm"] is None and cfg["env"] == cmd["env"], f"{dst} decoder")
        configs.append([cfg[k] for k in ("pipeline", "crop_route", "faces_manifest_sha1", "detr_inputs", "device")])
        ctx.check(runs.preds(dst).keys() == item["references"].keys(), f"{dst} incomplete reads")
    ctx.check(configs[0] == configs[1], f"{code} input mismatch")


def read_paths(code, arm, seed):
    model = f"mp-face-472{arm}{seed}"
    return f"data/models/{model}", f"{code}.{model}.greedy", f"data/derived/logp_cache_i472/{code}-{model}"


def planned_sets(raw, seed):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("original validation plan changed")
    sets = json.loads(raw)["sets"]
    for code, item in sets.items():
        for arm, cmd in zip("ab", item["plan"], strict=True):
            argv, env = cmd["argv"], cmd["env"]
            if (argv[1], argv[3], env["LOGP_CACHE"]) != read_paths(code, arm, 79):
                raise ValueError(f"unexpected original read paths for {code}, arm {arm}")
            argv[1], argv[3], env["LOGP_CACHE"] = read_paths(code, arm, seed)
    return sets


def prepare(ctx, seed):
    raw = ctx.path(f"{ROOT}/plan.json").read_bytes()
    sets = planned_sets(raw, seed)
    frozen = steps.frozen()
    for code, item in sets.items():
        ids = set(item["references"])
        cmd = item["plan"][0]
        found = {f.name for f in (ctx.run_dir(cmd["argv"][2]) / "tablets").iterdir()}
        ctx.check(ids == set(frozen[code]) == found, f"{code} roster changed")
        check_inputs(ctx, code, item)
        ctx.run(cmd["argv"], env={**CPU, **cmd["env"], "INPUTS_ONLY": "1"})
    if ctx.preflight_only:
        raise profilejob.Preflight
    return sets


def export_pair(ctx, sets, seed):
    if ctx.live:
        pair = json.loads(ctx.path(f"data/derived/i472_pair_s{seed}/result.json").read_bytes())
        ctx.check(set(pair) == {"a", "b"}, "missing final pair")
    for arm in "ab":
        args = [*EXPORT, arm]
        if seed != 79:
            args.extend(["--seed", str(seed)])
        ctx.run(args, env=CPU, writes=f"data/models/mp-face-472{arm}{seed}")
    if ctx.live:
        for item in sets.values():
            for cmd in item["plan"]:
                err = evalsets.lineage_problem(
                    ctx.path(cmd["argv"][1]), item["references"], every_frozen=True, unknown_ok=False
                )
                if err is not None:
                    ctx.stop(err)


def screen(p, ctx, _src, _done, *, seed=79):
    sets = prepare(ctx, seed)
    export_pair(ctx, sets, seed)
    gpufree.check(ctx)
    for item in sets.values():
        for cmd in item["plan"]:
            ctx.run(cmd["argv"], env={**cmd["env"], "RESUME": "1"}, writes=cmd["argv"][-1])
    if ctx.live:
        for code, item in sets.items():
            check_outputs(ctx, code, item)
    return p.decide({"plan": PIN, "seed": seed, "tablets": 898} if ctx.live else {})


def decide(result):
    verdict = "READ - NEEDS ANALYSIS" if result else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-472: {verdict}", **result}


def paired(seed):
    tag = "" if seed == 79 else f"_s{seed}"
    return profilejob.Profile(
        card="I-472",
        title=f"Original validation, seed {seed}",
        question="Can both final readers complete greedy reads of all original validation sets?",
        rule="Require both reads on all 898 tablets. No selection or adoption.",
        source_job=None,
        source_model="mp-face-30",
        arms=tuple(profilejob.Arm(f"_i472_original{tag}_{a}", ()) for a in "ab"),
        steps=1,
        warmup=0,
        loss_window=1,
        decide=decide,
        screen=partial(screen, seed=seed),
    )


PROFILE = paired(79)
