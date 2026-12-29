"""Models a job reads that an earlier job still trains (IDEAS I-404's test step): the test reads of the wholesale trunk's
fine-tunes are written and rehearsed before val has chosen them, so the flows name such a model as PENDING with a
finished stand-in (its files in a rehearsal) and, for the test-read flow, its predicted lineage (the strict guard and
the ancestors before it exists). A run stops until the model is trained. Also here, the parts of the test-read flow
that I-404 added (testread.py holds its flow): the near-copies a row names, the source run made from a frozen set, the
edge set cut beside view-selected crops, the spec's own checks; the trunk flow's pending models; the first-read flow's trunk stage as its val stage and its seed pair.

  cuneiform-pending source CODE SOURCE   make runs/SOURCE from the frozen set CODE (testread.Prep
      from_frozen), in the checkout the command runs in (CUNEIFORM_DATA its data/)"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import ConfigError, StaleArtifactError
from cuneiform.paths import data_root as DR
from .. import evalsets as E
from . import steps as S

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .context import Ctx
    from .firstread import FirstRead
    from .testread import Prep, Row, TestRead
    from .trunk import Trunk


@dataclass(frozen=True)
class Pending:
    """A test-read arm not trained when the spec is written: a rehearsal or a plan checks STANDIN's files in its place
    and LINEAGE() (evalsets.model_lineage's form: the arm's data dirs, EXCLUDE_PIDS, held-out split by "held_out_like",
    its init's lineage) for the strict guard and the ancestors; a run reads the arm's own record and needs
    its face.pt SHA-1 pinned (TestRead.sha1) and its report-apart lists frozen."""
    model: str
    standin: str
    why: str                                  # which job trains it and when the spec is completed
    lineage: Callable[[], dict[str, Any]] | None = None


# ---- the test-read flow's pending arms -------------------------------------------------------------------------------
def pending_of(tr: TestRead) -> dict[str, Pending]:
    return {p.model: p for p in getattr(tr, "pending", ())}      # (a test's minimal TestRead holds none)


def waiting(ctx: Ctx, tr: TestRead, model: str) -> Pending | None:
    """The Pending of MODEL when it is not trained yet (a finished model is itself, pending or not)."""
    p = pending_of(tr).get(model)
    return None if p is None or S.model_state(ctx, model) == 0 else p


def present(ctx: Ctx, tr: TestRead, model: str) -> str:
    """MODEL, or in a rehearsal or a plan its stand-in while it is not trained (a run stops on it: check_inputs)."""
    p = waiting(ctx, tr, model)
    return p.standin if p is not None and ctx.mode != "run" else model


def pending_note(tr: TestRead) -> str:
    """The header's words on the pending arms ('' when none)."""
    return "".join(f"; pending arm {p.model} ({p.why}), stand-in before it is trained: {p.standin}"
                   for p in getattr(tr, "pending", ()))


def diff_now(ctx: Ctx, tr: TestRead, control: str, arm: str) -> bool:
    """reg.py diff CONTROL ARM runs now: not for a pending arm before it is trained (its stand-in differs from it by
    design; listed as a stand-in)."""
    if present(ctx, tr, arm) == arm:
        return True
    ctx.standin(f"reg.py diff {control} {arm}: runs once {arm} is trained (its stand-in {present(ctx, tr, arm)} "
                "differs from it by design)")
    return False


def untrained(tr: TestRead, models_dir: Path) -> set[str]:
    """The pending arms not trained yet (no finished model under MODELS_DIR)."""
    return {p.model for p in getattr(tr, "pending", ()) if S.model_done_mod().status(models_dir / p.model)[0] != 0}


def terms(tr: TestRead) -> list[str]:
    """What is wrong with the spec's pending arms, named near-copies and named control reads (testread.validate)."""
    bad: list[str] = []
    arms = {r.arm for r in tr.rows}
    for p in tr.pending:
        if p.model not in arms or p.standin == p.model or not p.why:
            bad.append(f"pending {p.model}: an arm of a row, with a stand-in of another name and a reason")
        if p.standin in {r.control for r in tr.rows if r.arm == p.model}:
            bad.append(f"pending {p.model}: its stand-in {p.standin} is the row's control (the pair would be one model)")
    for r in tr.rows:
        bad += [f"{r.code}: named near-copy ({t}, {o}) without a reason or of itself" for t, o, why in r.named
                if not (t and o and why) or t == o]
    return bad


def inputs_arm(ctx: Ctx, tr: TestRead, m: str) -> bool:
    """check_inputs for MODEL M of a row: False (skip its checks) when M is pending and not trained in a run (a stop);
    a rehearsal or a plan lists the stand-in; a trained pending arm must have its face.pt SHA-1 pinned."""
    p = waiting(ctx, tr, m)
    if p is not None and ctx.mode == "run":
        ctx.stop(f"{m} is not trained ({p.why}): queue this job after it, then pin its face.pt SHA-1 here")
        return False
    if p is not None:
        ctx.standin(f"{m} is not trained yet ({p.why}): {p.standin} stands in for its files and the reads; its "
                    "predicted lineage for the guards")
    elif m in pending_of(tr):
        ctx.check(f"data/models/{m}/face.pt" in tr.sha1, f"{m}: its face.pt SHA-1 is not pinned in the spec (the "
                  "pre-registration names the model chosen on val by its SHA-1)")
    return True


def check_spec(ctx: Ctx, checks: Iterable[tuple[str, Callable[[Ctx], str | None]]]) -> None:
    """The spec's own checks (TestRead.checks), before any read: each returns None or why the job stops."""
    checks = tuple(checks)
    if checks:
        ctx.head("the spec's own checks")
    for what, fn in checks:
        why = fn(ctx)
        if ctx.check(why is None, f"{what}: {why}"):
            ctx.say(f"ok: {what}")


def arm_lineage(ctx: Ctx, tr: TestRead, arm: str) -> tuple[dict[str, Any] | None, str]:
    """(the lineage the strict guard reads, how): None for a trained arm (its own record, read by the guard); a pending
    arm's predicted lineage before it is trained (a rehearsal or a plan); a pending arm without one stops."""
    p = waiting(ctx, tr, arm)
    if p is None or ctx.mode == "run":
        return None, "record"
    if p.lineage is None:
        ctx.stop(f"{arm}: not trained and no predicted lineage: the strict guard cannot be checked before the run")
        return None, "record"
    return p.lineage(), "predicted lineage (not trained yet: the run checks its record)"


def exposure(ctx: Ctx, tr: TestRead, arm: str) -> tuple[dict[str, Any], dict[str, Any] | None, str]:
    """(evalsets.lineage_exposure of ARM, the lineage it walked when predicted, how): its record, or before it is
    trained its predicted lineage (arm_lineage)."""
    lin, how = arm_lineage(ctx, tr, arm)
    ex = E.lineage_exposure(ctx.models() / arm) if lin is None else E.lineage_exposure(ctx.models() / arm, lin)
    return ex, lin, how


def lineage_dirs(lin: dict[str, Any]) -> dict[str, set[str]]:
    """{"<model>:<dir>": every tablet of each data dir of a lineage (model_lineage's form), held out or trained, the
    ancestors' too; a dir that is gone is left out (lineage_exposure reports it as unknown)."""
    out: dict[str, set[str]] = {}

    def walk(x: dict[str, Any]) -> None:
        for d in x.get("data") or []:
            if isinstance(d, dict) and d.get("dir") not in (None, "unknown"):
                p = E.repo_path(d["dir"])
                if E.index_file(p) is not None:
                    out[f"{x.get('model', '?')}:{d['dir']}"] = set(E.dir_pids(p)[0])
        for a in x.get("ancestors") or []:
            walk(a)
    walk(lin)
    return out


def check_named(ctx: Ctx, r: Row, h: dict[str, Any], lin: dict[str, Any] | None) -> None:
    """Each named (tablet, near-copy) of row R: OTHER a near-copy of TABLET (the guard's lists), and in a data dir of
    the arm's lineage, trained (then the strict guard's hit, accepted by name) or held out (its val split); else
    stale."""
    if not r.named:
        return
    near = E.lineage_near_copies()
    dirs = lineage_dirs(lin if lin is not None else E.model_lineage(ctx.models() / r.arm))
    hits = {i for v in (h.get("near") or {}).values() for i in v}
    for t, o, why in r.named:
        ok_near = o in near.get(t, set())
        where = sorted(k for k, ids in dirs.items() if o in ids)
        if ctx.check(bool(ok_near and where), f"{r.code}: the spec names {o} as a near-copy of {t} in {r.arm}'s "
                     "lineage, but " + ("no data dir of the lineage holds it" if ok_near else "the near-copy lists do "
                                        "not link them") + ": a stale name (re-check the row)"):
            ctx.say(f"{r.arm} on {r.code}: named near-copy {o} of {t} in {', '.join(where)}, "
                    + ("TRAINED: the strict guard's hit, accepted by name" if o in hits else
                       "held out of its training (its val split)") + f"; {t} reported apart on both sides: {why}")


def extra_inputs(ctx: Ctx, code: str, p: Prep, step: str) -> None:
    """testread.prepare_sets' I-404 steps for set CODE's Prep P: STEP "source", its source run from the frozen set
    (Prep.from_frozen); STEP "edges", the edge set beside view-selected crops (Prep.edges_beside); each when missing."""
    if step == "source" and p.from_frozen and not ctx.run_dir(p.source).is_dir():
        ctx.run(["-m", "cuneiform.jobs.pending", "source", code, p.source],
                writes=f"runs/{p.source} (an empty folder per tablet of {code})", what=f"source run {code}")
    if step != "edges" or not p.edges_beside:
        return
    ed = S.edges_env(code, p.faces_dir)
    if ed and (ctx.path(ed["EDGES_DIR"]) / "edges.json").is_file():
        ctx.say(f"{ed['EDGES_DIR']}: the edge set beside {p.faces_dir} exists")
    elif ed:
        photos, quality = p.edges_beside
        ctx.run(["scripts/studies/edge_strips_beside.py", "build", str(p.faces_dir), ed["EDGES_DIR"]],
                {"PHOTOS": photos, "QUALITY": quality},
                writes=f"{ed['EDGES_DIR']} (the edge strips beside the view-selected crops)",
                what=f"edge_strips_beside {code}")


def make_source(code: str, source: str, runs: Path) -> int:
    """runs/SOURCE/tablets/<pid>/ for every tablet of the frozen set CODE (an empty folder each: the read's tablet
    list); an existing source run must hold exactly the set (else it stops: another list would be read as this set).
    Returns the folders made."""
    from cuneiform.paths import repo_files as AR
    ids = sorted(S.frozen()[code])
    d = AR.run_dir(source, runs=runs)
    t = d / "tablets"
    if d.exists():
        have = {x.name for x in t.iterdir() if x.is_dir()} if t.is_dir() else set()
        if have != set(ids):
            raise StaleArtifactError(reason=f"does not hold exactly {code}'s {len(ids)} tablets", path=str(d), exists=True,
                                     text=f"{d} exists and does not hold exactly {code}'s {len(ids)} tablets: remove "
                                          "it by hand or choose another name")
        return 0
    for p in ids:
        (t / p).mkdir(parents=True)
    return len(ids)


# ---- the trunk flow's pending models ---------------------------------------------------------------------------------
def trunk_standin(ctx: Ctx, tj: Trunk, name: str) -> str | None:
    """A pending model's stand-in in a rehearsal while it is not finished (a plan names the model as the run will)."""
    pend = {m: s for m, s, _w in tj.pending}
    return pend[name] if ctx.mode == "rehearse" and name in pend and S.model_state(ctx, name) != 0 else None


def lineage_models(ctx: Ctx, tj: Trunk, names: Iterable[str], model: Callable[[str], str]) -> list[str]:
    """The models whose lineage the same-object checks read (IDEAS I-474), of NAMES: MODEL(name) each (a rehearsal: a
    pending model's stand-in). A plan leaves a pending model not finished yet to the run, named (it has no meta.json to
    tell yet); a run reads every one (the pending checks stop a run on an unfinished one)."""
    pend, out = {m for m, _s, _w in tj.pending}, []
    for n in names:
        if ctx.mode == "plan" and n in pend and S.model_state(ctx, n) != 0:
            ctx.standin(f"{n} is not finished yet: the run checks the same-object records its lineage holds (I-474)")
        else:
            out.append(model(n))
    return out


def trunk_skipped(ctx: Ctx, tj: Trunk, model: Callable[[str], str]) -> set[str]:
    """The pending models not finished yet, each listed (a rehearsal: MODEL(name), its stand-in, is checked in its
    place); a plan leaves their checks to the run (returned: not checked now), a run checks them (a stop)."""
    out = set()
    for m, _s, why in tj.pending:
        if ctx.mode != "run" and S.model_state(ctx, m) != 0:
            ctx.standin(f"{m} is not finished yet ({why}): " + (f"{model(m)} stands in for its files"
                                                                 if ctx.mode == "rehearse" else
                                                                 "the plan names it as the run will"))
            if ctx.mode == "plan":
                out.add(m)
    return out


def trunk_terms(tj: Trunk, names: Iterable[str]) -> list[str]:
    """What is wrong with a trunk spec's pending models (trunk.validate)."""
    readers = {c.model for c in tj.controls.values()} | {x for s in tj.sets for x in s.models}
    return [f"pending {m}: a model the job reads and does not train, a stand-in of another name, a reason"
            for m, sd, why in tj.pending if m in set(names) or m not in readers or sd == m or not why.strip()]


def trunk_note(tj: Trunk) -> str:
    """The header's words on the pending models ('' when none)."""
    return "".join(f"; pending {m} ({why}), stand-in before it is finished: {sd}" for m, sd, why in tj.pending)


# ---- the first-read flow: a trunk stage as its val stage, one reader -------------------------------------------------
def trunk_stage(ctx: Ctx, fr: FirstRead, f: Path, v: dict[str, Any],
                stage_reads: Callable[[Ctx, FirstRead, list[str]], None]) -> dict[str, Any]:
    """A trunk stage's verdict V (file F) as the first read's val stage (ValStage kind "trunk", IDEAS I-404): its card
    and spec, its period's state (verdicts.periods.<period>.<stage.state_key>) mapped to the reader, the val difference
    (.d), the stated spread; rule-6 flags stop unless the spec names their explanation. STAGE_READS: firstread's
    check_stage_reads."""
    import hashlib
    choices = dict(fr.stage.choices)
    det = ((v.get("verdicts") or {}).get("periods") or {}).get(fr.period) or {}
    from cuneiform.paths import job_key as JK
    ctx.check(v.get("card") == fr.card and v.get("spec") == fr.stage.spec
              and JK.job_id(str(v.get("job")), ctx.root) == JK.job_id(fr.stage.job, ctx.root),
              f"{f.name}: card {v.get('card')}, spec {v.get('spec')}, job {v.get('job')}: not {fr.card}'s val stage "
              f"{fr.stage.spec}")
    flags = v.get("rule6_flags")
    if flags and fr.stage.held_explained:
        ctx.say(f"{f.name}: {flags} rule-6 flag(s), explained ({fr.stage.held_explained})")
    else:
        ctx.check(flags == 0, f"{f.name}: {flags} rule-6 flag(s): the val stage's verdict is held until they are "
                  "explained (ValStage.held_explained names where), so the test set is not touched")
    state = det.get(fr.stage.state_key)
    ctx.check(state in choices, f"{f.name}: verdicts.periods.{fr.period}.{fr.stage.state_key} {state!r}, not one the spec "
              f"names ({', '.join(choices)})")
    ctx.check(isinstance(det.get("d"), (int, float)), f"{f.name}: verdicts.periods.{fr.period}.d missing")
    stage_reads(ctx, fr, v.get("runs") or [])
    chosen = choices.get(state)
    ctx.say(f"{fr.period} {state} ({v.get('verdict')}): the headline's reader {chosen}; sigma {fr.stage.sigma} (stated "
            f"by the stage, not measured: one training run); val difference {det.get('d')}")
    return {"file": f"logs/{f.name}", "sha1": hashlib.sha1(f.read_bytes()).hexdigest(), "verdict": state, "chosen": chosen, "sigma": fr.stage.sigma,
            "sigma_measured": None, "val_gain": det.get("d"), "val_half": None, "line": v.get("line"),
            "standin": False}


STAGE_READ_KEYS = ("FACES_DIR", "DETR_DIR", "LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "NSCALE", "DETR_K")


def stage_read_env(ctx: Ctx, fr: FirstRead, run: str, got: dict[str, Any], want: dict[str, Any]) -> None:
    """firstread.check_stage_reads: the val stage's read RUN's env (GOT) holds the test reads' values (WANT) for
    STAGE_READ_KEYS; an LM_PATH that differs is said, not stopped, only where the spec states why
    (fr.stage.lm_differs)."""
    code, lm_differs = fr.val.code, fr.stage.lm_differs
    for k in STAGE_READ_KEYS:
        if k == "LM_PATH" and lm_differs and got.get(k) != want.get(k):
            ctx.say(f"{run}: LM_PATH {got.get(k)!r}, the test reads use {want.get(k)!r} on {code}: stated ({lm_differs})")
            continue
        ctx.check(got.get(k) == want.get(k), f"{run}: {k} {got.get(k)!r}, the test reads use {want.get(k)!r} on {code}")


def first_read_terms(fr: Any) -> list[str]:
    """What is wrong with a first read's readers and val stage kind (firstread.validate)."""
    n, one = len(fr.readers), bool(fr.one_seed.strip())
    bad = [] if (n == 2 and len(set(fr.readers)) == 2) or (n == 1 and one) else [
        f"readers {fr.readers}: the other route's two seeds, seed 0 first (or one, with one_seed's reason)"]
    bad += ["one_seed: stated for one reader only"] if one and n != 1 else []
    bad += [f"stage.kind {fr.stage.kind!r}: choice or trunk"] if fr.stage.kind not in ("choice", "trunk") else []
    if fr.stage.kind == "trunk" and fr.stage.state_key not in ("FW_vs_record", "W_vs_record"):
        bad.append(f"stage.state_key {fr.stage.state_key!r}: a trunk stage's FW_vs_record or W_vs_record")
    if fr.stage.kind == "trunk" and not (fr.stage.sigma and fr.stage.sigma >= fr.sigma_floor):
        bad.append(f"stage.sigma {fr.stage.sigma}: a trunk stage's stated spread, at least the floor")
    return bad


def seed_pair(ctx: Ctx, fr: FirstRead, out: dict[str, Any], reads: tuple[dict[str, str], Path, bool],
              gap: Callable[[], float]) -> None:
    """The first read's two seeds on the test set without the list (SIGMA_SEED=0) and their gap (rule 6), or, with one
    reader (FirstRead.one_seed), none. READS: (model -> the run used, the frozen list's file, whether stand-ins are
    read); GAP() computes the seeds' F1 difference without the list."""
    t, (used, af, standin) = fr.test, reads
    if len(fr.readers) != 2:
        out["seed_gap"] = None
        ctx.say(f"one reader ({fr.one_seed}): no seed pair, no seed gap")
        return
    ctx.say(f"== the two seeds on {t.code}, without the list (SIGMA_SEED=0)")
    ctx.run(["scripts/metrics/paired_ci.py", used[fr.readers[0]], used[fr.readers[1]]],
            {"SIGMA_SEED": "0", "EXCLUDE": str(af)}, what="paired_ci seeds")
    g = gap()
    out["seed_gap"] = round(g, 4)
    if abs(g) > fr.rule6_seed_gap_test and not standin:
        out["flags"].append(f"{t.code}: the seeds differ by {g:+.4f} (> {fr.rule6_seed_gap_test})")


def main(argv: list[str] | None = None) -> int:
    """cuneiform-pending source CODE SOURCE (the module docstring)."""
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 3 or a[0] != "source":
        raise ConfigError(reason="usage: cuneiform-pending source CODE SOURCE")
    root = Path.cwd().resolve()
    if DR.data_dir().resolve() != DR.data_of(root).resolve():
        raise ConfigError(reason=f"the data root is {DR.data_dir()} (CUNEIFORM_DATA), not {DR.data_of(root)}",
                          setting="CUNEIFORM_DATA")
    if a[1] not in S.frozen():
        raise ConfigError(subject=a[1], reason="not a frozen set", setting="CODE")
    from cuneiform.paths import repo_files as AR
    n = make_source(a[1], a[2], AR.runs_root(root))
    print(f"runs/{a[2]}: {n} tablet folders made" if n else f"runs/{a[2]}: holds {a[1]} already")
    return 0


if __name__ == "__main__":
    sys.exit(main())
