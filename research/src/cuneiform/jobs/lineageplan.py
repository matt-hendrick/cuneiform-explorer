"""The trunk flow's lineage-plan check and its named exceptions (IDEAS I-392, I-442; src/cuneiform/jobs/trunk.py,
Model.lineage_plan).

A model whose spec sets lineage_plan trains on its Like's rows with an EXCLUDE_PIDS file; before it trains, the lineage
plan over its data dirs (scripts/studies/lineage_plan.py: every tablet, twin, near-copy in any list version up to the
newest, evalsets.NEWEST_NEAR_COPIES, and other record of every tablet of the sets the plan version covers,
lineage_plans.sets) must exclude nothing that file lacks. The plan version is the newest (lineage_plans.LATEST:
v2, every frozen set, vals included) unless the job's named exception names another. The one way past it is a named
exception in benchmark/guards/lineage_plan_accepted_v1.json (ACCEPTED): an entry for one (job, model) that trains with
one EXCLUDE_PIDS file under one plan version, naming a list of ids it may train without, who decided it and why. Every
accepted id is printed with that reason in a WARNING; any other missing id stops, and a job or model the record does
not name has no exception (owner 2026-12-02: the J-like stages of I-081 and I-085 and the I-403 / I-406 probes keep
J's pre-v4 list and J's plan, v1, so their comparison with J stays like for like; every new model, e.g. I-404's, uses
the newest plan). The record travels with the code (steps.LIB_ROOT), as the recipe does.

A LATER STAGE of a run split at its gates (IDEAS I-404, lead 2026-12-03; trunk.After) is judged under the versions its
first stage recorded (JUDGED, a lineage_plans.Guard: the plan, the near-copy lists, the museum twins), not today's: the
continuing model's EXCLUDE_PIDS cannot change mid-run (train_face's resume compares its lineage), so a list recorded
since would otherwise stop it. Under JUDGED the rule above holds (a model new in the stage, e.g. a fine-tune, stops on a
missing id). Anything today's newest Guard adds beyond EXCLUDE_PIDS, and for the CONTINUING model anything its first
stage's check did not see, is REPORTED APART: printed as a WARNING, returned per model (the job writes it into its
verdict and its reads leave out the set tablets the trained models' lineage holds copies of), never stopped on and
never passed over in silence."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from cuneiform.paths import job_key as JK, repo_files as BF
from .. import lineage_plans as LPV
from . import steps as S

PLAN_SCRIPT = "scripts/studies/lineage_plan.py"

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from .context import Ctx
    from .trunk import Model

ACCEPTED = "lineage_plan_accepted_v1.json"     # benchmark/guards/ (v0: I-392's, before the entries named their plan)
FIELDS = ("job", "model", "exclude_pids", "plan", "list", "decided", "why")


def same_list(mode: str, named: str, env: str) -> bool:
    """ENV's EXCLUDE_PIDS is the exception's NAMED file: the same name, or (MODE rehearse, against a checkout that
    lacks a branch's new list: trunkchecks.exclude_file) the absolute path of the code's own copy of it."""
    from pathlib import Path
    if env == named:
        return True
    return mode == "rehearse" and Path(env) == BF.resolve(S.LIB_ROOT / named, S.LIB_ROOT)


def accepted(job: str, model: str, root: Path | None = None) -> tuple[dict, frozenset[str]] | None:
    """The named exception for JOB's MODEL: (its entry, the ids of the list it names), or None when the record names
    no such (job, model). An entry names its job as it ran; a job named otherwise since (a dated name before I-525, its
    spec's stem after) matches through job_key.job_id when no entry names it as it is (IDEAS I-618). A missing
    record, a malformed entry, an unknown plan version, an unknown or empty list or two entries for one (job, model)
    stop (ValueError; rule 4)."""
    f = BF.benchmark_path(ACCEPTED, root or S.LIB_ROOT, must_exist=False)
    if not f.is_file():
        raise ValueError(f"{f} missing: the named exceptions to the lineage-plan check (IDEAS I-392)")
    d = json.loads(f.read_text(encoding="utf-8"))
    lists, hits = d.get("lists"), []
    if not isinstance(lists, dict) or not isinstance(d.get("accepted"), list):
        raise ValueError(f"{f}: no 'lists' object or no 'accepted' list")
    for e in d["accepted"]:
        missing = [k for k in FIELDS if not e.get(k)]
        if missing:
            raise ValueError(f"{f}: an entry ({e.get('job')}, {e.get('model')}) lacks {', '.join(missing)}")
        if e["plan"] not in LPV.VERSIONS:
            raise ValueError(f"{f}: entry ({e['job']}, {e['model']}) names lineage plan {e['plan']!r}, not one of "
                             f"{list(LPV.VERSIONS)}")
        if e["list"] not in lists or not lists[e["list"]].get("ids"):
            raise ValueError(f"{f}: entry ({e['job']}, {e['model']}) names list {e['list']!r}, which it has no ids for")
        if (e["job"], e["model"]) == (job, model):
            hits.append(e)
    if not hits:
        key = JK.job_id(job, root or S.LIB_ROOT)
        hits = [e for e in d["accepted"] if e["model"] == model and JK.job_id(e["job"], root or S.LIB_ROOT) == key]
    if len(hits) > 1:
        raise ValueError(f"{f}: {len(hits)} entries for ({job}, {model})")
    return (hits[0], frozenset(lists[hits[0]["list"]]["ids"])) if hits else None


def plan_version(acc: tuple[dict, frozenset[str]] | None) -> str:
    """The lineage plan version a model is judged under: its named exception's, else the newest (lineage_plans.LATEST)."""
    return acc[0]["plan"] if acc is not None else LPV.LATEST


def _script(ctx: Ctx) -> str:
    """lineage_plan.py of this code (a rehearsal against another checkout runs the library's, as epoch_gate.py)."""
    return PLAN_SCRIPT if ctx.root == S.LIB_ROOT or ctx.mode == "plan" else (S.LIB_ROOT / PLAN_SCRIPT).as_posix()


def _plan(ctx: Ctx, data: list[str], env: dict, g: LPV.Guard, out: str) -> set[str] | None:
    """lineage_plan.py over DATA under G, its exclusions written to OUT: the ids (None when not run or it failed). ENV
    is the model's training env: the plan replays its val split under it (IDEAS I-447)."""
    rc, _ = ctx.run([_script(ctx), ",".join(data), "--plan", g.plan, "--near-copies", g.near_copies,
                     "--museum-twins", g.museum_twins, "--exclude-out", out], env,
                    log=ctx.path(out[:-4] + ".log") if out.endswith(".txt") else None, check=False,
                    what="lineage_plan")
    if rc is None:
        return None
    if rc:
        ctx.stop(f"lineage_plan.py failed: {out[:-4]}.log")
        return None
    return set(ctx.path(out).read_text(encoding="utf-8").split())


def check(ctx: Ctx, models: Iterable[Any], plans: dict, out_of: Callable[[str], str],
          later: tuple[LPV.Guard, frozenset[str]] | None = None) -> dict[str, list[str]]:
    """Each of MODELS with a lineage_plan and a plan in PLANS (its data dirs and env): the lineage plan of its version
    (plan_version; LATER, a later stage's: (JUDGED, the CONTINUING models), under JUDGED's lists), written where
    OUT_OF puts the spec's file,
    against its EXCLUDE_PIDS and the named exception for (ctx.job, model). Returns {model: the ids REPORTED APART}
    (the module docstring: today's newest Guard's additions, and a CONTINUING model's ids its first stage's check did
    not see)."""
    apart: dict[str, list[str]] = {}
    judged, continuing = later if later is not None else (None, frozenset())
    for m in models:
        if not m.lineage_plan or m.name not in plans:
            continue
        p = plans[m.name]
        try:
            acc = accepted(ctx.job, m.name)
        except ValueError as e:
            ctx.head(f"{m.name}: the lineage plan over its dirs")
            ctx.stop(str(e))
            continue
        now = LPV.newest(plan_version(acc))       # today's: the plan of the exception, else the newest
        g = now if judged is None else LPV.Guard(acc[0]["plan"] if acc else judged.plan, judged.near_copies,
                                                 judged.museum_twins)
        ctx.head(f"{m.name}: lineage plan {g.plan} over its dirs" + (" (its named exception's)" if acc else "")
                 + (f" (judged under its first stage's {g.words()})" if judged is not None else ""))
        if acc is not None and not same_list(ctx.mode, acc[0]["exclude_pids"], p.env["EXCLUDE_PIDS"]):
            ctx.stop(f"{m.name}: {ACCEPTED} accepts list {acc[0]['list']!r} for EXCLUDE_PIDS {acc[0]['exclude_pids']}, "
                     f"but it trains with {p.env['EXCLUDE_PIDS']}: the exception is not for this list")
            continue
        out = out_of(m.lineage_plan.format(job=ctx.job))
        new = _plan(ctx, p.data, p.env, g, out)
        today = None
        if judged is not None and now != g:      # today's lists too: what they add is reported apart
            today = _plan(ctx, p.data, p.env, now, out.removesuffix(".txt") + "-newest.txt")
        if new is None:
            continue
        old = set(ctx.path(p.env["EXCLUDE_PIDS"]).read_text(encoding="utf-8").split())
        own = acc[1] if acc else frozenset()
        cont = judged is not None and m.name in continuing
        if cont:
            ctx.say(f"{m.name} continues its first stage's run, judged there under {g.words()}; its data and "
                    "EXCLUDE_PIDS are that run's (train_face's resume and the stage's settings check)")
        else:          # a model of the first stage, or new in this one: the rule holds (under the judged versions)
            _judge(ctx, m, (p.env["EXCLUDE_PIDS"], old), new, acc)
        if judged is None:
            continue
        missing, newer = set(new - old - own), set((today or set()) - old - own)
        late = (missing | newer) if cont else newer - missing     # a new model's MISSING stopped above
        if late:
            apart[m.name] = sorted(late)
            ctx.say(f"WARNING lineage plan, REPORTED APART (lead 2026-12-03: not stopped on, not passed over): "
                    f"{len(late)} tablet(s) of {m.name}'s dirs that today's {now.words()} flags beyond "
                    f"{p.env['EXCLUDE_PIDS']} and its first stage's check under {g.words()} did not: "
                    f"{' '.join(sorted(late))}; listed in the verdict, the reads leave out the set tablets they copy")
        else:
            ctx.say(f"{m.name}: nothing reported apart (today's {now.words()} adds no id beyond "
                    f"{p.env['EXCLUDE_PIDS']})")
    return apart


def _judge(ctx: Ctx, m: Model, was: tuple[str, set[str]], new: set[str], acc: tuple[dict, frozenset[str]] | None) -> None:
    """The exclusions NEW of the plan version ACC sets (plan_version) against the EXCLUDE_PIDS file and its ids (WAS)
    and the named exception ACC: stop or say."""
    version = plan_version(acc)
    ex, old = was
    left, ok = new - old - (acc[1] if acc else frozenset()), sorted((new - old) & (acc[1] if acc else frozenset()))
    named = f"the named exception {acc[0]['list']!r} of {ACCEPTED}" if acc else ""
    if not ctx.check(not left, f"{m.name}: {len(left)} tablets lineage plan {version} excludes are not in its "
                     f"EXCLUDE_PIDS ({sorted(left)[:8]})" + (f" nor in {named}" if acc else "")
                     + f": decide before it trains (it must train on {m.like.model}'s rows)"):
        return
    if acc and ok:
        ctx.say(f"WARNING lineage plan {version}: {len(new)} exclusions today; {len(ok)} are not in {ex} ({len(old)}) "
                f"and train, by {named} ({acc[0]['decided']}): {acc[0]['why']}: {' '.join(ok)}")
    else:
        ctx.say(f"lineage plan {version}: {len(new)} exclusions today, all in {ex} ({len(old)})"
                + (f" ({named} is not needed today)" if acc else ""))
