"""I-713. B-only schedule challenge from 46e3. Retain separate epoch checkpoints.

W is the architecture reference. Match the two-epoch pilot's parent, labels,
arm B inputs and first two draw plans. Change the complete OneCycle schedule,
preselect the fourth epoch and never select by internal diagnostics.
"""

import hashlib
import json
from dataclasses import replace

from cuneiform.jobs import gpufree, profilejob
from jobs.specs import i713_profile as base

PROBE_SHA = "21ac0ddcbd1de0bd1845c1bc7769f8d3e31fe3f0bd2a9da7b31630472be6eb61"
COUNTS = (40085, 40115, 40194, 40114)


def check_profile(raw):
    if hashlib.sha256(raw).hexdigest() != PROBE_SHA:
        raise ValueError("unreviewed profile")
    verdict = json.loads(raw)
    reviewed = base.decide(verdict["profiles"])["verdict"]
    if verdict["verdict"] != reviewed or reviewed != "PROFILE FOR REVIEW":
        raise ValueError("profile held")


def screen(p, ctx, _src, _done):
    check_profile((ctx.root / "logs/i713_profile.verdict.json").read_bytes())
    return run_training(p, ctx)


def run_training(p, ctx, seed=79):
    args = ["scripts/studies/i713_train.py", "logs", "data"]
    if seed != 79:
        args.extend(["--seed", str(seed)])
    env = {"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1"}
    if ctx.preflight_only or ctx.mode == "rehearse":
        ctx.run(args, env={**env, "CUDA_VISIBLE_DEVICES": "-1"})
        if ctx.preflight_only:
            raise profilejob.Preflight
    gpufree.check(ctx)
    ctx.run([*args, "--live"], env=env, writes="separate I-713 B training checkpoints on D")
    if not ctx.live:
        return p.decide([])
    tag = "" if seed == 79 else f"_s{seed}"
    epochs = json.loads((ctx.root / f"logs/i713_train{tag}_results.json").read_bytes())
    ctx.check(bool(epochs), "missing training report")
    return p.decide(epochs)


def decide(epochs, counts=COUNTS):
    if epochs and tuple(row["training"]["updates"] for row in epochs) != counts:
        raise ValueError("wrong four-epoch counts")
    verdict = "TRAINED - NEEDS VALIDATION" if epochs else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-713: {verdict}", "epochs": epochs}


PROFILE = replace(
    base.PROFILE,
    title="Four-epoch B schedule from the guarded 46e3 parent",
    question="Can the B candidate complete four scheduled epochs?",
    rule="Final checkpoint only. Validate against saved B79 separately.",
    # The control is the saved I-472 seed-79 B run. Only the new arm trains here.
    arms=(profilejob.Arm("_i713_b79_e2_saved", ()), profilejob.Arm("_i713_b79_e4", ())),
    steps=sum(COUNTS),
    warmup=0,
    loss_window=COUNTS[-1],
    screen=screen,
    decide=decide,
)
