"""I-713 B-only four-epoch feasibility. Source recipe W, actual parent 46e3.

I-472 seed 79, cap 400, same initialization, optimizer, grids and targets.
Verify all four draws then profile only the new epochs, independently.
Each starts with eight warmups and 96 timed steps followed by the union
of padded grid, CTC, combined cost, batch, target length and object extremes.
No cache clearing inside a trial. Reject spill, invalid loss or gradients.
Review reservation against 10.5 GiB. No saved weights or automatic training.
"""

import json
from dataclasses import replace

from cuneiform.jobs import gpufree, profilejob
from jobs.specs import i472_profile as base


def screen(p, ctx, _src, _done, *, seed=79):
    args = ["scripts/studies/i713_profile.py", "logs", "data/models/mp-face-46e3"]
    if seed != 79:
        args.extend(["--seed", str(seed)])
    env = {"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1"}
    if ctx.preflight_only or ctx.mode == "rehearse":
        ctx.run(args, env={**env, "CUDA_VISIBLE_DEVICES": "-1"})
        if ctx.preflight_only:
            raise profilejob.Preflight
    gpufree.check(ctx)
    ctx.run([*args, "--live"], env=env, writes="disposable four-epoch B profile")
    if not ctx.live:
        return p.decide({})
    tag = "" if seed == 79 else f"_s{seed}"
    result = json.loads((ctx.root / f"logs/i713_profile{tag}_results.json").read_bytes())
    ctx.check(bool(result), "empty B profile")
    return p.decide(result)


def decide(result):
    verdict = "REHEARSED"
    if result:
        if set(result) != {"3", "4"}:
            raise ValueError("missing B profile")
        verdict = "PROFILE FOR REVIEW"
        for trial in result.values():
            if trial["steps"] != 104 + len(trial["extremes"]) or not trial["extremes"] or not trial["shared_peak"]:
                raise ValueError("incomplete B profile")
            if trial["reserved"] > 10.5 * 1024**3:
                verdict = "HOLD - RESERVATION"
    return {"verdict": verdict, "line": f"VERDICT I-713: {verdict}", "profiles": result}


PROFILE = replace(
    base.PROFILE,
    card="I-713",
    title="Four-epoch B training memory and cost",
    question="Do the two new seed 79 B schedules fit under normal caching?",
    rule="No invalid updates or spill. Hold above 10.5 GiB reserved. Review before training.",
    arms=tuple(profilejob.Arm(f"_i713_b79_{epoch}", ()) for epoch in (3, 4)),
    screen=screen,
    decide=decide,
)
