"""I-472. Paired validation-only reads on the five added periods after mixed selection.

Keep the actual period, frozen roster except the sealed LB overlap and v7 + converter v2 references.
Borrow only the declared neighbour edge surfaces. No automatic adoption.
"""

import json
from functools import partial

from cuneiform import edges, evalsets, ondisk, periods
from cuneiform.jobs import gpufree, profilejob
from cuneiform.reader import paired_seeds as seeds
from jobs.specs import i472_detr as detector
from jobs.specs import i472_original as original


def command(period, arm, seed=79):
    code = seeds.LB_SAMPLE if period == "lb" else f"{period}-val"
    model, run, cache = original.read_paths(code, arm, seed)
    name = f"d6_{period}_val"
    faces = f"data/ext/detr_in/{name}"
    boxes = f"data/ext/detr_out/{name}"
    base = boxes if period in detector.MIXED else boxes + "_trf"
    env = dict(
        FACES_DIR=faces,
        EDGES_DIR=edges.edges_dir(faces),
        DETR_DIR=base + "_up2",
        NSCALE="detr",
        DETR_K="1.0",
        LOGP_CACHE=cache,
    )
    if period == "oa":
        env.update(ENVELOPE_DIR=faces + "_envelope", ENVELOPE_DETR_DIR=boxes + "_envelope_trf")
    return dict(argv=["scripts/studies/i472_read.py", model, "_" + code, run], env=env)


def stage_lb(folder, ids):
    """Separate ID-only source for the paired reads. Never edit the frozen source."""
    sample = seeds.lb_sample(ids)
    folder.mkdir(parents=True, exist_ok=True)
    for pid in sample:
        (folder / pid).mkdir(exist_ok=True)
    if {p.name for p in folder.iterdir()} != set(sample):
        raise ValueError("unexpected tablet in LB pilot source")
    return sample


def prepare(ctx, seed):
    detector.frozen(ctx.root)
    sets = {}
    for period in detector.DIRECT + detector.MIXED:
        code = f"{period}-val"
        ids = json.loads(ctx.path(f"benchmark/sets/{period}_sets_v1.json").read_bytes())["val"]
        plan = [command(period, a, seed) for a in "ab"]
        src = ctx.run_dir("_" + code) / "tablets"
        ctx.check({f.name for f in src.iterdir()} == set(ids), f"{code} roster drift")
        if period == "lb":
            ids = stage_lb(ctx.run_dir("_" + seeds.LB_SAMPLE) / "tablets", ids)
        sets[code] = dict(plan=plan, references=dict.fromkeys(ids))
        cmd = plan[0]
        ctx.run(cmd["argv"], env={**original.CPU, **cmd["env"], "INPUTS_ONLY": "1"})
    if ctx.live or ctx.preflight_only:
        for item in sets.values():
            for cmd in item["plan"]:
                if not ctx.live and not ctx.path(cmd["argv"][1]).exists():
                    ctx.stop(f"{cmd['argv'][1]} missing (trained by a line above)")
                    continue
                err = evalsets.lineage_problem(
                    ctx.path(cmd["argv"][1]), item["references"], every_frozen=True, unknown_ok=False
                )
                if err is not None:
                    ctx.stop(err)
    if ctx.preflight_only:
        raise profilejob.Preflight
    return sets


def check_edges(ctx, code, item):
    records = []
    period = code.removesuffix("-val")
    for cmd in item["plan"]:
        cfg = ondisk.RunConfig.read(ctx.run_dir(cmd["argv"][-1]) / "config.json").as_dict()
        row = cfg["edges"]
        ctx.check(
            row["period"] == period
            and row["i472_neighbour"] == periods.get(period).group
            and row["measured"] is False
            and row["version"] == "v2",
            f"{code} edge settings changed",
        )
        records.append((row, cfg.get("envelope")))
    ctx.check(records[0] == records[1], f"{code} unequal edges or envelopes")


def screen(p, ctx, _src, _done, *, seed=79):
    sets = prepare(ctx, seed)
    gpufree.check(ctx)
    for code, item in sets.items():
        for cmd in item["plan"]:
            ctx.run(cmd["argv"], env={**cmd["env"], "RESUME": "1"}, writes=cmd["argv"][-1])
        if ctx.live:
            original.check_outputs(ctx, code, item)
            check_edges(ctx, code, item)
    return p.decide({"inputs": detector.PIN, "seed": seed, "tablets": 674, "excluded": [seeds.LB_HELD_OUT]} if ctx.live else {})


def paired(seed):
    tag = "" if seed == 79 else f"_s{seed}"
    return profilejob.Profile(
        card="I-472",
        title=f"New-period validation, seed {seed}",
        question="Can both matched readers complete the 674 eligible validation tablets?",
        rule="Paired greedy reads with identical visual inputs. Report new-period coverage independently.",
        source_job=None,
        source_model="mp-face-30",
        arms=tuple(profilejob.Arm(f"_i472_new_periods{tag}_{a}", ()) for a in "ab"),
        steps=1,
        warmup=0,
        loss_window=1,
        decide=original.decide,
        screen=partial(screen, seed=seed),
    )


PROFILE = paired(79)
