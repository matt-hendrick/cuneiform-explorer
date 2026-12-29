"""I-717. Bounded profile only. W-style fresh heads, guarded ten-period v7 training rows.

The full 24-epoch draw and initial CPU state are pinned. Rebuild epochs 1,
4 and 24 for the tightest margin, global peaks and final epoch. Rehearse a
short save/restore under the full schedule before 8 warmup and 48 timed
updates on each side of the stress cases. No scoring or automatic training.
"""

import json
import math
from dataclasses import replace

from cuneiform import gpumem
from cuneiform.jobs import gpufree, profilejob
from jobs.specs import i472_profile as base


def screen(p, ctx, _src, _done):
    args = ["scripts/studies/i717_profile.py", "logs", "data"]
    env = {"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if ctx.preflight_only or ctx.mode == "rehearse":
        ctx.run(args, env={**env, "CUDA_VISIBLE_DEVICES": "-1"})
        if ctx.preflight_only:
            raise profilejob.Preflight
    gpufree.check(ctx)
    ctx.run([*args, "--live"], env=env, writes="disposable I-717 joint profile")
    if not ctx.live:
        return p.decide({})
    result = json.loads((ctx.root / "logs/i717_profile_results.json").read_bytes())
    ctx.check(bool(result), "empty joint profile")
    return p.decide(result)


def check_timing(result):
    before, after = result["timed"][:48], result["timed"][48:]
    rows = before + result["extremes"] + after
    if [r["update"] for r in rows] != list(range(25, 135)) or any(not 0 < r["seconds"] < math.inf for r in rows):
        raise ValueError("stress timing order or duration")
    for field, part in (("before_s", before), ("after_s", after), ("mean_s", before + after)):
        if not math.isclose(result[field], sum(r["seconds"] for r in part) / len(part)):
            raise ValueError("incorrect timing summary")
    if not (result["release_frac"] == gpumem.RELEASE_FRAC and 0 < result["budget_gib"] < math.inf
            and 0 <= result["releases"] <= result["executed"]):
        raise ValueError("missing cache release evidence")


def decide(result):
    verdict = "REHEARSED"
    if result:
        extra = result["extremes"]
        timed = result["timed"]
        observed = result["restart"]["updates"]
        if [r[0] for r in observed] != [13, 14, 15, 16] or result["init"]["steps"] != 1156341:
            raise ValueError("restart or cycle drift")
        if not (len(extra) == len({(r["epoch"], r["step"]) for r in extra}) == 14
                and len(timed) == 96 and result["steps"] == 120 + len(extra)
                and result["executed"] == result["steps"] + 4 and 0 < result["mean_s"] < math.inf):
            raise ValueError("incomplete joint profile")
        if not (any((r["epoch"], r["step"], r["grid"], r["ctc"]) == (4, 31058, 75048, 59362968) for r in extra)
                and min(r["spare"] for r in extra) == 6 and {r["epoch"] for r in timed} == {1, 4, 24}):
            raise ValueError("missing joint extrema")
        if not (0 <= result["shared_gib"] <= gpumem.WARN_SHARED_GB and 0 < result["allocated"] <= result["reserved"]):
            raise ValueError("missing memory evidence or spill")
        check_timing(result)
        verdict = "PROFILE FOR REVIEW" if result["reserved"] <= 10.5 * 1024**3 else "HOLD - RESERVATION"
    return {"verdict": verdict, "line": f"VERDICT I-717: {verdict}", "profile": result}


PROFILE = replace(
    base.PROFILE,
    card="I-717",
    title="Fresh ten-period training cost, memory and checkpoint replay",
    question="Does the selected joint schedule fit with exact short restart and no spill?",
    rule="Hold above 10.5 GiB reserved. Review before training. No model selection.",
    arms=tuple(profilejob.Arm(f"_i717_joint79_{arm}", ()) for arm in ("continued", "resumed")),
    steps=138,
    screen=screen,
    decide=decide,
)
