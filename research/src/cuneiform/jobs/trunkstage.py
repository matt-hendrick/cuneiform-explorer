"""A later stage of a trunk run split at its gates (IDEAS I-081, I-404; src/cuneiform/jobs/trunk.py, Trunk.after): what
it must find unchanged since the stage before it, and the lineage-plan versions it is judged under.

SETTINGS (I-404 pre-flight review, 2026-12-03). train_face's resume of state.pt checks some settings (PERIODS, BLANK_INIT,
KEEP, the data dirs, the init, EXCLUDE_PIDS ...) but not others (EXCLUDE_FACES, MAX_CELLS, LR_SCALE, TRAIN_SEED, the
epochs of the schedule ...), so a spec or recipe edit between stages could change the run unnoticed. Every trunk verdict
records each trained model's training command and env ("settings": settings()); a later stage compares the continuing
model's with the previous stage's record and stops on any difference the spec does not declare (After.changes: a
Change per setting, with its reason, e.g. a MAX_CELLS step for memory; a declared change with no difference stops too:
a stale declaration). STOP_AFTER, which only moves where a stage stops, is not compared. A previous verdict written
before this record (I-404's stage 1, started 2026-12-03 at 2ec29139ca) is compared with the training command its job
log holds (logged(): the xtrace line `+ env ... train_face.py DATA data/models/MODEL ...` the job printed), said so.

LINEAGE (lead 2026-12-03). A later stage is judged under the lineage-plan versions its first stage recorded
(cuneiform.lineage_plans.Guard: plan, near-copy lists, museum twins), carried in each verdict ("lineage_plan":
{"judged_under", "how", "newest", "apart", "guard_apart", "read_apart"}); what today's lists add is REPORTED APART
(cuneiform.jobs.lineageplan). A first stage's verdict written before the record: After.first_guard states the versions
in force at its start commit with the reason, checked against the plan file that stage wrote (its version)."""
from __future__ import annotations

import contextlib
import json
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cuneiform.paths import repo_files as AR
from .. import evalsets as E
from .. import lineage_plans as LPV
from .. import ondisk as OD
from . import steps as S

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping
    from pathlib import Path
    from typing import Any

    from .context import Ctx
    from .trunk import After, Model, ReadSet, Trunk, _Plan, _State

NOT_COMPARED = ("STOP_AFTER",)      # moves where a stage stops, nothing else (train_face: the same schedule)


@dataclass(frozen=True)
class FirstGuard:
    """The lineage-plan versions a first stage was judged under, stated in the spec where its verdict predates the
    record (After.first_guard): the Guard and why it is that one (e.g. the versions in force at its start commit)."""
    guard: LPV.Guard
    why: str


# ---- the spec's terms, the previous verdict, this stage's record -----------------------------------------------------
def after_terms(a: After | None) -> list[str]:
    """trunk.validate's checks of After's I-404 fields: each declared change names a setting and its reason."""
    if a is None:
        return []
    bad = [f"after.changes: {c.var!r} needs a setting's name and its reason (STOP_AFTER is not one)"
           for c in a.changes if not c.var.strip() or not c.reason.strip() or c.var in NOT_COMPARED]
    if a.first_guard is not None and not a.first_guard.why.strip():
        bad.append("after.first_guard: why the first stage was judged under those versions")
    return bad


def read_verdict(ctx: Ctx, a: After | None) -> dict[str, Any] | None:
    """The previous stage's verdict (where the archive keeps it), or None: missing or unreadable (trunk.previous_stage
    has already stopped on either in a run)."""
    if a is None:
        return None
    f = ctx.path(f"logs/{a.job}.verdict.json")
    try:
        return OD.JobVerdict.read(f).as_dict() if f.is_file() else None
    except OD.RecordError:
        return None


def verdict_record(st: _State) -> dict[str, Any]:
    """What a trunk verdict carries for the next stage: each trained model's settings and the lineage-plan record."""
    j = st.judged
    return {"settings": st.settings,
            "lineage_plan": {"judged_under": j[0].as_dict() if j else None, "how": j[1] if j else None,
                             "newest": LPV.newest().as_dict(), "apart": st.lineage_apart,
                             "guard_apart": st.guard_apart, "read_apart": st.read_apart}}


# ---- settings --------------------------------------------------------------------------------------------------------
def settings(argv: list[str], env: Mapping[str, object], unset: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """A model's training settings as a verdict records them: train_face's argv (script DATA OUT EPOCHS - [INIT]), its
    env (the recipe's training env and the job's variables) and the variables unset."""
    return {"argv": [str(x) for x in argv], "env": {k: str(v) for k, v in env.items() if k not in NOT_COMPARED},
            "unset": sorted(unset)}


def flat(s: dict[str, Any]) -> dict[str, str]:
    """SETTINGS as one {name: value} map: data, out, epochs, init (the command's parts; Change's "data" / "epochs"),
    unset, and each env variable by its name."""
    a = [*(s.get("argv") or []), "", "", "", "", "", ""]
    out: dict[str, str] = {"script": a[0], "data": a[1], "out": a[2], "epochs": a[3], "init": a[5],
                           "unset": ",".join(sorted(s.get("unset") or ()))}
    out.update({k: v for k, v in (s.get("env") or {}).items() if k not in NOT_COMPARED})
    return out


def _xtrace(ln: str) -> dict[str, Any] | None:
    """One xtrace line `+ env [-u V ...] [K=V ...] uv run python SCRIPT ARGS` as settings(), or None."""
    toks = shlex.split(ln[2:])
    env, unset, i = {}, [], 1 if toks[:1] == ["env"] else len(toks)
    while i < len(toks) and (toks[i] == "-u" or "=" in toks[i]):
        if toks[i] == "-u":
            unset.append(toks[i + 1])
            i += 2
            continue
        k, v = toks[i].split("=", 1)
        env[k] = v
        i += 1
    rest = toks if i == len(toks) else toks[i:]
    return settings(rest[rest.index(S.TRAIN_FACE):], env, unset) if S.TRAIN_FACE in rest else None


def logged(text: str, model: str) -> dict[str, Any] | None:
    """The last train_face command for data/models/MODEL in a job log's xtrace lines (`+ env [-u V ...] [K=V ...] uv run
    python scripts/recog/train_face.py DATA data/models/MODEL EPOCHS - [INIT]`) as settings(), or None."""
    hits = [_xtrace(ln) for ln in text.splitlines()
            if ln.startswith("+ ") and S.TRAIN_FACE in ln and f" data/models/{model} " in f"{ln} "]
    hits = [h for h in hits if h is not None and h["argv"][2:3] == [f"data/models/{model}"]]
    return hits[-1] if hits else None


def previous_settings(ctx: Ctx, job: str, verdict: dict[str, Any] | None,
                      model: str) -> tuple[dict[str, Any] | None, str]:
    """(the settings MODEL trained with in JOB, where they come from): the verdict's record, else the job log's
    command (a verdict written before the record), else (None, why)."""
    rec = ((verdict or {}).get("settings") or {}).get(model)
    if rec:
        return rec, f"logs/{job}.verdict.json"
    log = AR.log_file(f"{job}.log", ctx.root)
    if not log.is_file():
        return None, f"logs/{job}.log missing"
    got = logged(log.read_text(encoding="utf-8", errors="replace"), model)
    if got is None:
        return None, f"logs/{job}.log holds no train_face command for data/models/{model}"
    return got, (f"logs/{job}.log's train_face command (the verdict predates the record)" if verdict is not None
                 else f"logs/{job}.log's train_face command (no verdict yet)")


def compare(ctx: Ctx, a: After, was: tuple[dict[str, Any], str], now: dict[str, Any]) -> None:
    """NOW (this stage's settings of a.model) against WAS (the previous stage's, and where they come from): every
    difference declared in a.changes (Change: var, value, reason), every declaration a difference; anything else
    stops."""
    old, new = flat(was[0]), flat(now)
    dec = {c.var: c for c in a.changes}
    diff = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
    ok = {k for k in diff if k in dec and dec[k].value == new.get(k, "")}
    bad = [f"{k} {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(diff - ok)]
    bad += [f"{k}: declared as changed to {dec[k].value!r}, but {a.job} trained it with {old.get(k)!r} too (a stale "
            "declaration)" for k in sorted(set(dec) - diff)]
    for k in sorted(ok):
        ctx.say(f"  declared change since {a.job}: {k} {old.get(k)!r} -> {new.get(k)!r}: {dec[k].reason}")
    if bad:
        ctx.stop(f"{a.model}'s training settings differ from {a.job}'s ({was[1]}) where the spec declares no change: "
                 f"{'; '.join(bad)} (train_face's resume does not check them all: declare a change with its reason "
                 "in After.changes, or restore the setting)")
        return
    ctx.say(f"ok: {a.model}'s training settings are {a.job}'s ({was[1]})"
            + (f", but the {len(ok)} declared change(s)" if ok else "") + "; STOP_AFTER apart")


def stage_checks(ctx: Ctx, tj: Trunk, st: _State, train_argv: Callable[[Model, _Plan], list[str]]) -> None:
    """Each planned model's training settings recorded (the verdict carries them); a later stage (Trunk.after): the
    continuing model's settings against the previous stage's record (an undeclared difference stops), and the
    lineage-plan versions it is judged under (st.judged)."""
    for m in tj.models:
        if m.name in st.plans:
            p = st.plans[m.name]
            st.settings[m.name] = settings(train_argv(m, p), {**st.train_env, **p.env}, st.train_unset)
    a = tj.after
    if a is None:
        st.judged = (LPV.newest(), "today's (the first stage)")
        return
    ctx.head(f"the previous stage's settings and lineage-plan versions ({a.job})")
    if ctx.mode == "plan":
        ctx.say(f"(plan: a run compares {a.model}'s training settings with {a.job}'s record and takes the lineage-plan "
                "versions that stage was judged under)")
        return
    m = next((x for x in tj.models if x.name == a.model), None)
    if a.model in st.settings:
        was, src = previous_settings(ctx, a.job, st.prev, a.model)
        if was is not None:
            compare(ctx, a, (was, src), st.settings[a.model])
        else:
            (ctx.standin if ctx.mode == "rehearse" and st.prev is None else ctx.stop)(
                f"{a.model}'s training settings in {a.job}: {src}")
    st.judged = judged(ctx, a, st.prev, m.lineage_plan if m is not None else None)
    if st.judged:
        ctx.say(f"lineage plan: judged under {st.judged[0].words()}: {st.judged[1]}; today's {LPV.newest().words()}")


# ---- lineage-plan versions -------------------------------------------------------------------------------------------
def first_plan_file(ctx: Ctx, job: str, pattern: str | None) -> dict[str, Any] | None:
    """The plan file (PATTERN, "{job}") JOB wrote for its model, as JSON (its .json beside the id list), or None."""
    if not pattern:
        return None
    f = ctx.path(pattern.format(job=job) + ".json")
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _stated(ctx: Ctx, after: After, plan_pattern: str | None) -> tuple[LPV.Guard, str] | None:
    """After.first_guard, checked against the plan file the first stage wrote where it records the versions."""
    fg = after.first_guard
    if fg is None:
        return None
    g = fg.guard.check()
    pf = first_plan_file(ctx, after.job, plan_pattern) or {}
    off = {k: pf[k] for k in ("plan", "near_copies", "museum_twins") if k in pf and getattr(g, k) != pf[k]}
    if off:
        ctx.stop(f"After.first_guard says {after.job} was judged under {g.words()}, but its plan file records {off}: "
                 "correct the spec")
        return None
    return g, f"stated in the spec ({fg.why})"


def judged(ctx: Ctx, after: After, verdict: dict[str, Any] | None,
           plan_pattern: str | None) -> tuple[LPV.Guard, str] | None:
    """(the Guard a later stage is judged under, how it was found): the previous verdict's record; else After.
    first_guard (its reason; checked against the plan file the first stage wrote); a rehearsal before the previous
    stage ran: today's, as a stand-in. Anything else stops (None)."""
    lp = (verdict or {}).get("lineage_plan") or {}
    if lp.get("judged_under"):
        try:
            g = LPV.guard_of(lp["judged_under"])
        except ValueError as e:
            ctx.stop(f"logs/{after.job}.verdict.json: {e}")
            return None
        return g, f"{lp.get('how') or 'recorded by ' + after.job} (carried in logs/{after.job}.verdict.json)"
    if after.first_guard is not None:
        return _stated(ctx, after, plan_pattern)
    if verdict is None and ctx.mode == "rehearse":
        ctx.standin(f"the lineage-plan versions {after.job} was judged under: today's ({LPV.newest().words()}) "
                    "stand in until its verdict records them")
        return LPV.newest(), "today's, a rehearsal's stand-in"
    ctx.stop(f"logs/{after.job}.verdict.json records no lineage-plan version and the spec states none "
             "(After.first_guard): a later stage is judged under its first stage's (lead 2026-12-03)")
    return None


def held(g: LPV.Guard | None) -> contextlib.AbstractContextManager[None]:
    """LPV.held(G), or nothing for None."""
    return LPV.held(g) if g is not None else contextlib.nullcontext()


def guard_problems(models_dir: Path, tablets_of: dict[str, Collection[str]],
                   accepted: tuple[str, ...]) -> dict[str, str]:
    """{set code: why} the lineage guard refuses the model at MODELS_DIR on each guarded frozen set but the accepted,
    under the lists in force (wrap in held() for another version)."""
    out = {}
    held_out = set(E.CATALOGUE.sealed())   # never read by a lineage that trained on it (cuneiform.sealedsets.guard
    #                                        refuses the read); a trunk of that time is not judged on it (forward only)
    for code, ids in tablets_of.items():
        if code in E.LINEAGE_GUARDED and code not in accepted and code not in held_out:
            why = E.lineage_problem(models_dir, ids, unknown_ok=False)
            if why:
                out[code] = why
    return out


def guard(ctx: Ctx, tj: Trunk, st: _State | None, name: str, m: str) -> None:
    """trunk.guard: the lineage guard on NAME (its files: M, a rehearsal's stand-in) under the versions its first stage
    was judged under (st.judged; today's for a first stage): a refusal stops; what today's lists alone refuse is
    REPORTED APART (st.guard_apart, the verdict; lead 2026-12-03)."""
    if ctx.mode == "plan":
        return
    sets: dict[str, Collection[str]] = {c: E.guarded_ids(c, ids) for c, _r, ids, _s in E.frozen_sets()}
    g = st.judged[0] if st is not None and st.judged and tj.after else None
    with held(g):
        bad = guard_problems(ctx.models() / m, sets, tj.accepted)
    if g is None and m == name and tj.inherited_inventory is not None:
        # This audit is confined to post-training inventory. Actual reads always use the ordinary lineage checks.
        if tj.inherited_inventory(tj, ctx.models() / m, sets, bad):
            ctx.say(f"{m}: inherited inventory only, still ineligible to read: " + "; ".join(bad))
            return
        if not bad:
            ctx.stop(f"{m}: expected inherited exposure changed")
            return
    late = {} if g is None or g == LPV.newest(g.plan) else {
        c: w for c, w in guard_problems(ctx.models() / m, sets, tj.accepted).items() if c not in bad}
    flag = ctx.standin if m != name else ctx.stop
    if bad:
        flag(f"{m} is not clean for a guarded set: " + "; ".join(f"{c}: {w}" for c, w in bad.items()))
    else:
        ctx.say(f"{m}: clean for every guarded frozen set but {' '.join(tj.accepted) or 'none'}"
                + (f" (under {g.words()})" if g is not None else ""))
    if late:
        (ctx.standin if m != name else ctx.say)(
            f"WARNING {m}: REPORTED APART (lead 2026-12-03): today's lists ({LPV.newest().words()}) alone refuse it on "
            + "; ".join(f"{c}: {w}" for c, w in late.items()) + " (in the verdict; not stopped on)")
    if late and m == name and st is not None:
        st.guard_apart[name] = late


# ---- the reads -------------------------------------------------------------------------------------------------------
def lineage_ids(h: dict[str, Any], ids: set[str], kinds: tuple[str, ...]) -> set[str]:
    """The tablets of IDS a lineage_hits result H names under KINDS, and those it holds another record of."""
    hit = {t for k in kinds for v in h.get(k, {}).values() for t in set(v) & ids}
    so = {i.split(":", 1)[-1] for v in h.get("same_object", {}).values() for i in v}
    return hit | {t for t in ids if _other_record(t, so)}


def _other_record(t: str, so: set[str]) -> bool:
    """Whether SO (same-object ids of a lineage) holds another record of tablet T (a CDLI link or a museum key)."""
    x = E.same_object_ids({t}, so)
    return bool(x["cdli_link"] or x["museum"])


def arm_lineage(ctx: Ctx, trained: set[str], st: _State, s: ReadSet, ids: set[str]) -> set[str]:
    """ReadSet.arm_lineage (I-404): the tablets of S that each model TRAINED in this job holds copies of in its lineage
    (trained on, a twin, a near-copy or another record: today's lists), left out of both sides like the control's;
    printed and kept for the verdict (st.read_apart). Under the plan its first stage was judged by, a new model of
    record holds none: what is found is what lists recorded since add (lineageplan's ids reported apart)."""
    out: set[str] = set()
    for m in (x for x in s.models if x in trained):
        if ctx.mode != "run":
            ctx.standin(f"{s.code}: the tablets {m}'s lineage holds copies of are computed after it trains (its "
                        "stand-in's lineage is not its own)")
            continue
        got = lineage_ids(E.lineage_hits(ctx.models() / m, ids), ids, ("direct", "twins", "near"))
        st.read_apart.setdefault(s.tag, {})[m] = sorted(got)
        ctx.say(f"{s.code}: {m}'s lineage holds copies of {len(got)} of its tablets" + (
            f", REPORTED APART (left out of both sides): {' '.join(sorted(got))}" if got else ""))
        out |= got
    return out
