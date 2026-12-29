"""A training-step profile (IDEAS I-451): PROFILE = Profile(...) in a spec file, run as a job (python -m cuneiform.jobs
SPEC --job NAME). One training command, taken from the job log that trained it (trunkstage.logged: the xtrace line
of SOURCE_JOB for data/models/SOURCE_MODEL), or, with SOURCE_JOB None, from the model's own meta.json "recipe" (the
train_face command and env it recorded), with the spec's COMMON changes (each with its reason: what today's code needs
of an old command, the same in every arm), run once per arm with the arm's stated settings for its first STEPS steps
(train_face.py PROFILE_STEPS, cuneiform.runlimits: nothing saved), each into its own fresh working folder
data/models/<arm> (never the source model's). Beside them, on the CPU, each arm's memory replay over the command's
whole schedule (batch_memory.py: steps an epoch, padding, predicted peak). Each arm is summarised over its steps after
WARMUP (the replays finish first, so no profile shares the CPU with them; wall seconds a step, faces a second, the epoch's projected training time, padded-cell share, peak GPU memory,
the training loss) and the spec's rule decides. An arm whose folder holds its profile.json is done (a restarted job
keeps it); a folder holding a model's files (face.pt, state.pt, meta.json) stops. I-454 supplies a paired screen after
these checks, with one pinned three-epoch replay and conditional training on the measured profile."""
from __future__ import annotations

import json
import runpy
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .. import ondisk as OD
from . import flowend as FE
from . import gpufree as GF
from . import steps as S
from . import trunkstage as TS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .context import Ctx
    from .trunk import Change

MODEL_FILES = ("face.pt", "state.pt", "meta.json")    # a folder holding any of them is a model's: never profiled into
BATCH_MEMORY = "scripts/recog/batch_memory.py"


class Preflight(Exception):
    """The preflight reached the first GPU step."""


@dataclass(frozen=True)
class Arm:
    name: str                       # its working folder data/models/<name> (a name starting with _)
    changes: tuple[Change, ...]     # its settings against the source command (Change.value "" removes the variable)


@dataclass(frozen=True)
class Profile:
    card: str
    title: str
    question: str
    rule: str                       # the decision rule as stated before the run (where: the spec's docstring)
    source_job: str | None          # the job whose log holds the command profiled (None: the model's meta.json recipe)
    source_model: str               # the model it trained (its folder is never written)
    arms: tuple[Arm, ...]           # the first is the control
    steps: int                      # PROFILE_STEPS
    warmup: int                     # steps left out of every summary (worker start, cudnn's first shapes)
    loss_window: int                # the last steps whose mean loss the summary gives
    decide: Callable[[dict[str, dict[str, Any]]], dict[str, Any]]   # summaries by arm -> verdict, line, detail
    extra_env: dict[str, str] = field(default_factory=dict)   # job-level exports (cuneiform.jobs.__main__)
    common: tuple[Change, ...] = ()  # changes against the source command in every arm (before each arm's own)
    screen: Callable[[Profile, Ctx, dict[str, Any], dict[str, bool]], dict[str, Any]] | None = None


def validate(p: Profile) -> list[str]:
    """What makes the spec unrunnable (empty: none)."""
    out = [] if len(p.arms) >= 2 else ["arms: a control and at least one arm"]
    names = [a.name for a in p.arms]
    if len(set(names)) != len(names):
        out.append(f"arms: a name twice ({names})")
    out += [f"arm {n}: its folder name must start with _ (a working folder, not a model)" for n in names
            if not n.startswith("_")]
    if p.source_model in names:
        out.append(f"arm {p.source_model}: the source model's folder is never written")
    if not 0 <= p.warmup < p.steps or not 0 < p.loss_window <= p.steps - p.warmup:
        out.append(f"steps {p.steps}, warmup {p.warmup}, loss_window {p.loss_window}: 0 <= warmup < steps and "
                   "0 < loss_window <= steps - warmup")
    out += [f"arm {a.name}: {c.var} without its reason" for a in p.arms for c in a.changes if not c.reason]
    out += [f"common: {c.var} without its reason" for c in p.common if not c.reason]
    common = {c.var for c in p.common}
    out += [f"arm {a.name}: {c.var} is a common change too (an arm changes what the others keep)" for a in p.arms
            for c in a.changes if c.var in common]
    return out


def load(path: Path | str) -> Profile | None:
    p = runpy.run_path(str(path)).get("PROFILE")
    if not isinstance(p, Profile):
        return None
    bad = validate(p)
    if bad:
        raise ValueError(f"{path}: PROFILE: " + "; ".join(bad))
    return p


def command(src: dict[str, Any], arm: Arm, steps: int | None,
            common: tuple[Change, ...] = ()) -> tuple[list[str], dict[str, str], list[str]]:
    """(argv, env, unset) of ARM: the source command into data/models/<arm>, the COMMON changes and then the arm's
    applied, PROFILE_STEPS set (STEPS None: the replay's env, without it). A change of a variable the source lacks adds
    it."""
    argv = [str(x) for x in src["argv"]]
    argv[2] = f"data/models/{arm.name}"
    env = {str(k): str(v) for k, v in src["env"].items()}
    for c in (*common, *arm.changes):
        if c.value == "":
            env.pop(c.var, None)
        else:
            env[c.var] = c.value
    if steps is not None:
        env["PROFILE_STEPS"] = str(steps)
    return argv, env, [str(x) for x in src.get("unset") or ()]


def summarize(rec: dict[str, Any], warmup: int, loss_window: int) -> dict[str, Any]:
    """One arm's profile.json over its steps after WARMUP: wall s a step, faces a second, the epoch's projected
    training seconds (s a step x the run's batch count for its epoch), padded share of the batches' cells, the mean
    loss of the last LOSS_WINDOW steps (skipped steps left out) and of each 100-step block, the wall s a step of each
    100-step block (a warm-up still fading after WARMUP shows there), the GPU peaks."""
    st = rec["steps"][warmup:]
    s = sum(x["s"] for x in st)
    losses = [x["loss"] for x in st if x["loss"] is not None]
    last = [x["loss"] for x in st[-loss_window:] if x["loss"] is not None]
    blocks = [rec["steps"][i:i + 100] for i in range(0, len(rec["steps"]), 100)]
    return {"steps_timed": len(st), "s_per_step": s / len(st), "s_per_step_median": statistics.median(x["s"] for x in st),
            "steps_per_s": len(st) / s, "faces_per_s": sum(x["faces"] for x in st) / s,
            "faces_per_step": sum(x["faces"] for x in st) / len(st), "nb": rec["nb"],
            "epoch_s": s / len(st) * rec["nb"],
            "padded_share": 1 - sum(x["real"] for x in st) / sum(x["padded"] for x in st),
            "skipped": len(st) - len(losses), "loss_last": statistics.fmean(last) if last else None,
            "s_blocks": [round(statistics.fmean(x["s"] for x in b), 4) for b in blocks],
            "loss_blocks": [round(statistics.fmean(v), 4) if (v := [x["loss"] for x in b if x["loss"] is not None])
                            else None for b in blocks],
            "max_allocated_gb": rec["max_allocated_gb"], "max_reserved_gb": rec["max_reserved_gb"],
            "batch_shape": rec.get("batch_shape"), "max_cells": rec.get("max_cells")}


def replay_summary(rec: dict[str, Any]) -> dict[str, Any]:
    """An arm's batch_memory.py --json: its predicted peak over the schedule and the steps of its epochs."""
    spe = rec["padding"]["steps_per_epoch"]
    return {"peak_gb": max(e["gb"] for e in rec["epochs"]), "peak_epoch": max(rec["epochs"], key=lambda e: e["gb"])["epoch"],
            "steps_per_epoch_mean": statistics.fmean(spe), "steps_per_epoch_range": [min(spe), max(spe)],
            "padded_ratio_mean": rec["padding"]["ratio_mean"], "epochs": len(rec["epochs"])}


def from_recipe(meta: dict[str, Any], model: str) -> tuple[dict[str, Any] | None, str]:
    """(the train_face command MODEL's meta.json "recipe" records, as trunkstage.settings(), or None; where, or why
    not). The recipe holds no unset variables: the job's environment clears every recipe and job variable
    (context.CLEARED), so only those the command sets reach it."""
    r = meta.get("recipe") or {}
    argv = [str(x) for x in r.get("argv") or ()]
    if r.get("script") != "train_face.py" or argv[1:2] != [f"data/models/{model}"] or not isinstance(r.get("env"), dict):
        return None, (f"data/models/{model}/meta.json's recipe is not a train_face command into data/models/{model} "
                      f"(script {r.get('script')!r}, argv {argv[:4]})")
    return ({"argv": [S.TRAIN_FACE, *argv], "env": {str(k): str(v) for k, v in r["env"].items()}, "unset": []},
            f"data/models/{model}/meta.json's recipe (commit {r.get('commit')})")


def source(ctx: Ctx, p: Profile) -> dict[str, Any] | None:
    """The source command (trunkstage.logged over the source job's log, or the model's meta.json recipe), or None
    (stopped)."""
    if p.source_job is None:
        f = ctx.models() / p.source_model / "meta.json"
        got, where = (from_recipe(OD.ModelMeta.read(f).as_dict(), p.source_model) if f.is_file()
                      else (None, f"data/models/{p.source_model}/meta.json missing"))
    else:
        got, where = TS.previous_settings(ctx, p.source_job, None, p.source_model)
    if got is None:
        ctx.stop(f"the command to profile: {where}")
        return None
    ctx.say(f"the command profiled: {p.source_model}'s, from {where}")
    return got


def check_arm(ctx: Ctx, arm: Arm, src: dict[str, Any]) -> bool:
    """ARM's folder holds no model; its changes are differences from the source; True when its profile is done."""
    d = ctx.models() / arm.name
    held = [f for f in MODEL_FILES if (d / f).exists()]
    ctx.check(not held, f"arm {arm.name}: data/models/{arm.name} holds {held}: a model's folder, never profiled into")
    for c in arm.changes:
        ctx.check(src["env"].get(c.var, "") != c.value, f"arm {arm.name}: {c.var}={c.value or '(unset)'} is the source "
                  "command's own setting: no change")
        ctx.say(f"  arm {arm.name}: {c.var}={c.value or '(removed)'}: {c.reason}")
    return (d / "profile.json").is_file()


def replay_json(ctx: Ctx, arm: str) -> Path:
    return ctx.root / "logs" / f"{ctx.job}-{arm}-memory.json"


def start_replays(ctx: Ctx, p: Profile, src: dict[str, Any]) -> dict[str, Any]:
    """Each arm's memory replay started (run mode; a replay already written is kept), side by side; the job waits for
    them before the first profile, so no arm's timed steps share the CPU with a replay."""
    ctx.head("the memory replays (CPU, side by side, before the profiles)")
    procs = {}
    for a in p.arms:
        argv, env, _unset = command(src, a, None, p.common)     # the job's env clears the unset variables (context.CLEARED)
        out = replay_json(ctx, a.name)
        if out.is_file():
            ctx.say(f"{a.name}: logs/{out.name} exists (kept)")
            continue
        procs[a.name] = ctx.spawn([BATCH_MEMORY, argv[1], "data/models/_replay", argv[3], "-", "--json",
                                   out.relative_to(ctx.root).as_posix()],
                                  ctx.root / "logs" / f"{ctx.job}-{a.name}-memory.log", env=env, what=f"replay {a.name}")
    return procs


def profiles(ctx: Ctx, p: Profile, src: dict[str, Any], done: dict[str, bool]) -> dict[str, int | None]:
    """Each arm's profile run (one already written is kept): its exit code (None: not run, a rehearsal)."""
    ctx.head("the profiles (GPU)")
    GF.check(ctx)
    rcs: dict[str, int | None] = {}
    for a in p.arms:
        if done[a.name] and ctx.live:
            ctx.say(f"{a.name}: data/models/{a.name}/profile.json exists (kept)")
            rcs[a.name] = 0
            continue
        argv, env, unset = command(src, a, p.steps, p.common)
        rcs[a.name], _ = ctx.run(argv, env, tuple(unset), writes=f"the profile of {a.name}", check=False,
                                 log=ctx.root / "logs" / f"train_{a.name}.log", what=f"profile {a.name}")
    return rcs


def summaries(ctx: Ctx, p: Profile, src: dict[str, Any], rcs: dict[str, int | None]) -> dict[str, dict[str, Any]]:
    """Each arm's exit code, profile summary (None without its profile.json) and replay summary, printed; a profile whose
    recorded batching (batch_shape, max_cells) is not its arm's stops (rule 4: an arm that silently ran another's)."""
    summ: dict[str, dict[str, Any]] = {}
    for a in p.arms:
        f = ctx.models() / a.name / "profile.json"
        prof = summarize(json.loads(f.read_text(encoding="utf-8")), p.warmup, p.loss_window) if f.is_file() else None
        if prof is not None:
            env = command(src, a, None, p.common)[1]
            want, got = (env.get("BATCH_SHAPE"), env.get("MAX_CELLS")), (prof["batch_shape"], prof["max_cells"])
            ctx.check(want == (got[0], None if got[1] is None else str(got[1])),
                      f"arm {a.name}: profile.json records batching {got}, the arm sets {want}")
        summ[a.name] = {"exit": rcs[a.name], "profile": prof,
                        "replay": replay_summary(json.loads(replay_json(ctx, a.name).read_text(encoding="utf-8")))}
        shown = ("no profile.json" if prof is None else
                 ", ".join(f"{k} {round(v, 4) if isinstance(v, float) else v}" for k, v in prof.items()
                           if k not in ("loss_blocks", "s_blocks")))
        ctx.say(f"{a.name}: exit {rcs[a.name]}; {shown}; replay {summ[a.name]['replay']}")
    return summ


def run(p: Profile, ctx: Ctx, path: str) -> dict[str, Any] | None:
    ctx.head(f"{p.card}: {p.title}")
    ctx.say(f"question: {p.question}")
    ctx.say(f"rule (stated before the run): {p.rule}")
    src = source(ctx, p)
    if src is None:
        return None
    for d in src["argv"][1].split(","):
        ctx.check((ctx.path(d) / "index.jsonl").is_file(), f"{d}/index.jsonl missing")
    for c in p.common:
        ctx.check(src["env"].get(c.var, "") != c.value, f"common: {c.var}={c.value or '(unset)'} is the source "
                  "command's own setting: no change")
        ctx.say(f"  every arm: {c.var}={c.value or '(removed)'}: {c.reason}")
    done = {a.name: check_arm(ctx, a, src) for a in p.arms}
    if ctx.stops:
        return None
    if p.screen is not None:
        return FE.finish(ctx, p.card, path, p.screen(p, ctx, src, done))
    procs = start_replays(ctx, p, src)
    if ctx.preflight_only:
        raise Preflight
    for name, proc in procs.items():      # finished before any profile: no arm's steps share the CPU with them
        rc = proc.wait() if proc is not None else 0
        ctx.check(rc == 0, f"replay {name} exited {rc} (logs/{ctx.job}-{name}-memory.log)")
    rcs = profiles(ctx, p, src, done)
    if not ctx.live:
        return {"verdict": "REHEARSED", "line": f"VERDICT {p.card}: (not run: {ctx.mode})"}
    summ = summaries(ctx, p, src, rcs)
    return FE.finish(ctx, p.card, path, {**p.decide(summ), "arms": summ, "rule": p.rule})


def main_run(p: Profile, ctx: Ctx, path: str) -> int:
    try:
        return FE.main_run(lambda: run(p, ctx, path), ctx)
    except Preflight:
        return FE.preflight_report(ctx)
