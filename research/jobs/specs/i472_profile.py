"""I-472. Measure whether the staged paired schedule fits the training GPU.

Use the current S trainer's BF16, AdamW, clipping and augmentation with the
F-0402 parent and fixed 1357-class head. The recipe for W supplies the
architecture baseline. Replace its data with the pinned guarded candidate
training split, no evaluation, selection, model writes or pilot. Test 400 and
exploratory 512 with identical head even where a rebuilt vocabulary would grow.
Expect the largest grids and CTC tables to occur in different steps. Use fresh
optimizer state for each arm and epoch, eight warmup steps then 96 uniformly
sampled steps and the union of extremes plus the F-0405 controls. These are
short disposable trials starting at the low end of the continuation schedule.
Time compute and transfers with preloaded inputs, excluding CPU loader time.
Stop on bad data, nonfinite or zero loss, failed updates or OOM. Review peak
allocation and reservation, spill and timings before any training decision.
"""

import json

from cuneiform.jobs import gpufree, profilejob


def screen(p, ctx, _src, _done, *, repeats=False):
    args = ["scripts/studies/i472_profile.py", "logs", "data/models/mp-face-46e3"]
    if repeats:
        args.append("--repeats")
    env = {"GOLD_PARSE": "v7", "OMP_NUM_THREADS": "1"}
    if ctx.preflight_only or ctx.mode == "rehearse":
        ctx.run(args, env={**env, "CUDA_VISIBLE_DEVICES": "-1"})
    if ctx.preflight_only:
        raise profilejob.Preflight
    gpufree.check(ctx)
    ctx.run([*args, "--live"], env=env, writes="disposable GPU cost probe")
    result = {}
    if ctx.live:
        name = "i472_repeat_profile_results.json" if repeats else "i472_profile_results.json"
        result = json.loads((ctx.root / "logs" / name).read_bytes())
        labels = ("s80", "s81") if repeats else ("400", "512")
        expected = {f"{label}-{epoch}-{side}" for label in labels for epoch in (1, 2) for side in (0, 1)}
        ctx.check(set(result) == expected, "missing profile arm")
    return p.decide(result)


def decide(result):
    verdict = "PROFILE FOR REVIEW" if result else "REHEARSED"
    return {"verdict": verdict, "line": f"VERDICT I-472: {verdict}", "profiles": result}


PROFILE = profilejob.Profile(
    card="I-472",
    title="Paired training cost and peak memory",
    question="Do the original and expanded schedules fit at 400 and 512?",
    rule="No skipped or invalid updates. Resource review only. No pilot.",
    source_job=None,
    source_model="mp-face-30",
    arms=tuple(profilejob.Arm(f"_i472_{cap}_{arm}", ()) for cap in (400, 512) for arm in ("a", "b")),
    steps=104,
    warmup=8,
    loss_window=96,
    decide=decide,
    screen=screen,
)
