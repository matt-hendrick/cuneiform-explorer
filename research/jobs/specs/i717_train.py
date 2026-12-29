"""I-717. Fresh ten-period schedule. Final epoch only, separate validation."""

import hashlib
import json
from dataclasses import replace

from cuneiform.jobs import gpufree, profilejob
from jobs.specs import i717_profile as base

PROBE_SHA = "d8cdeb34591f1e1da2247d362c40678d5eb9ba43e44eebc84238b9dd1a210d76"  # Fill only after reviewing the live I-717 restart and memory profile.
COUNTS = (48124, 48169, 48126, 48223, 48164, 48209, 48162, 48127, 48147, 48226, 48191, 48211,
          48116, 48206, 48172, 48218, 48209, 48209, 48260, 48124, 48170, 48088, 48154, 48286)


def check_profile(raw):
    if hashlib.sha256(raw).hexdigest() != PROBE_SHA:
        raise ValueError("unreviewed profile")
    verdict = json.loads(raw)
    reviewed = base.decide(verdict["profile"])["verdict"]
    if verdict["verdict"] != reviewed or reviewed != "PROFILE FOR REVIEW":
        raise ValueError("profile held")


def screen(p, ctx, _src, _done):
    check_profile((ctx.root / "logs/i717_profile.verdict.json").read_bytes())
    args = ["scripts/studies/i717_train.py", "logs", "data"]
    env = {"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if ctx.preflight_only or ctx.mode == "rehearse":
        ctx.run(args, env={**env, "CUDA_VISIBLE_DEVICES": "-1"})
        if ctx.preflight_only:
            raise profilejob.Preflight
    gpufree.check(ctx)
    ctx.run([*args, "--live"], env=env, writes="separate I-717 joint training checkpoints on D")
    if not ctx.live:
        return p.decide([])
    epochs = json.loads((ctx.root / "logs/i717_train_results.json").read_bytes())
    ctx.check(bool(epochs), "missing training report")
    return p.decide(epochs)


def decide(epochs):
    if epochs and tuple(row["training"]["updates"] for row in epochs) != COUNTS:
        raise ValueError("wrong joint epoch counts")
    verdict = "TRAINED - NEEDS VALIDATION" if epochs else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-717: {verdict}", "epochs": epochs}


PROFILE = replace(
    base.PROFILE,
    title="Fresh ten-period reader with full original exposure",
    question="Can a fresh joint model complete the frozen 24 epochs?",
    rule="External validation of epoch 24 against the saved readers. No automatic switch.",
    arms=(profilejob.Arm("_i717_saved_readers", ()), profilejob.Arm("_i717_joint79", ())),
    steps=sum(COUNTS),
    warmup=0,
    loss_window=COUNTS[-1],
    screen=screen,
    decide=decide,
)
