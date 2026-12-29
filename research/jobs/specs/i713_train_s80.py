"""I-713. Confirm the schedule comparison from the same 46e3 start as B80.

Require the reviewed repeat profile on every invocation, including restart.
Train only B for four epochs with virtual A padding and the full new cycle.
Keep only epoch four for later matched validation. No automatic export.
"""

import hashlib
import json
from dataclasses import replace

from cuneiform.jobs import profilejob
from jobs.specs import i713_profile_s80 as design, i713_train as base

PROBE_SHA: str = ""  # Pin the exact reviewed i713_profile_s80.verdict.json after the GPU rehearsal.


def check_profile(logs):
    if len(PROBE_SHA) != 64:
        raise ValueError("unreviewed B80 profile")
    raw = (logs / "i713_profile_s80.verdict.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROBE_SHA:
        raise ValueError("changed B80 profile")
    record = json.loads(raw)
    code = record["code_state"]
    if (record["job"] != "i713_profile_s80" or record["card"] != "I-713"
            or record["spec"] != "jobs/specs/i713_profile_s80.py"
            or code["dirty"] is not False or record["commit"] != code["commit"]
            or record["verdict"] != "PROFILE FOR REVIEW"
            or design.decide(record["profiles"])["verdict"] != record["verdict"]):
        raise ValueError("held or foreign B80 profile")


def screen(p, ctx, _src, _done):
    check_profile(ctx.root / "logs")
    return base.run_training(p, ctx, design.SEED)


def decide(epochs):
    return dict(base.decide(epochs, design.COUNTS), seed=design.SEED,
                control=design.CONTROL_SHA256, profile_sha256=PROBE_SHA)


PROFILE = replace(
    base.PROFILE,
    title="Seed 80 four-epoch B schedule from 46e3",
    question="Can B80 complete four epochs with the matched pilot draws?",
    rule="Final checkpoint only. Validate against saved B80 separately.",
    arms=(profilejob.Arm("_i713_b80_e2_saved", ()), profilejob.Arm("_i713_b80_e4", ())),
    steps=sum(design.COUNTS),
    loss_window=design.COUNTS[-1],
    screen=screen,
    decide=decide,
)
