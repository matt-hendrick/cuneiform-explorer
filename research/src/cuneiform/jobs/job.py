"""The standard comparison job (IDEAS I-285): BASE continued by a control arm and a treatment arm, both read alike on
the spec's sets with BASE as the reference, compared per seed, judged by the spec's rule.

Order (each step: cuneiform.jobs.steps):
  1. the recipe (expectations, model of record, LM file, gold parse and revision), the preconditions and required
     verdicts, the power check (I-354: the smallest effect the rule's tier can detect on each set, against the spec's
     target; an underpowered gate stops unless the spec accepts it with its reason), BASE (finished, SER, vocabulary, lineage), the training data (training exclusions), the planned
     models (a FAILED one stops), reg.py diff's allow lists predicted from the commands this job will issue; with
     Spec.pseudo (I-355) the arm's pseudo-labelled face set is built first (cuneiform.jobs.pseudo: the teacher's
     backlog read on the GPU, the labels on the CPU), and with Train.match_steps the control's epochs are counted
     (steps.match_steps) before the allow lists
  2. CPU: the memory replay of the arm's batches (batch_memory.py), the sparse faces re-detected where missing
  3. BASE read on every set (the reference); per seed: the control trained and read, the arm trained and read;
     arm - control (reg.py diff, paired_ci per set, error_breakdown), control - BASE and arm - BASE (reg.py diff
     with the stage's allow list, paired_ci)
  4. the seed gate (seed_gate.py) on the primary set; the second seed when the spec has one and the gate asks
     (with two or more seeds trained always: each role's seed pair and the spread measured between them,
     steps.measured_sigma, which widens the seed-matched mean when larger than the set's sigma)
  5. the swap check over every read (face_swap_check.py reads), the F1 table, the verdict (rule.evaluate) printed
     as one line `VERDICT <card>: ...` and written to logs/<job>.verdict.json
  6. words for every read of the job (add_words.py with each set's period's word model of record, on the CPU;
     checked in step 1: a period with no word model stops there, IDEAS I-306); then JOB_DONE (the runner's marker)"""
from __future__ import annotations

import dataclasses
import subprocess
import time
from typing import TYPE_CHECKING

from .. import ondisk as OD
from . import allow as AL
from . import pseudo as PSE
from . import steps as S
from .context import Ctx, Stop
from .rule import Pair, Verdict, evaluate, subset_key
from .. import ondisk_files as ODF

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from .spec import Arm, Spec
    from .trainrows import EnvOf
    from ..power import Power

JOB_EXPORTS = {"PYTHONIOENCODING": "utf-8"}


def env_factory(spec: Spec, rc: S.Recipe) -> EnvOf:
    """env_of(arm, seed) -> (env, unset): the recipe's train env, then BLANK_INIT, TRAIN_SEED, LR_SCALE, then the
    job's deviations and the arm's (in that order: a later one wins, and every one was stated with its reason)."""
    tenv, tunset = rc.env_args("train")

    def env_of(arm: Arm, seed: int) -> tuple[dict[str, str], tuple[str, ...]]:
        env, unset = dict(tenv), list(tunset)
        env.update({"BLANK_INIT": spec.train.blank_init, "TRAIN_SEED": str(seed), "LR_SCALE": spec.train.lr_scale})
        for d in (*spec.train.deviations, *arm.deviations):
            if d.value is None:
                env.pop(d.var, None)
                if d.var not in unset:
                    unset.append(d.var)
            else:
                env[d.var] = d.value
                if d.var in unset:
                    unset.remove(d.var)
        return env, tuple(unset)
    return env_of


def header(ctx: Ctx, spec: Spec, path: str) -> None:
    ctx.say(f"job {ctx.job} ({ctx.mode}): {spec.card}, {spec.question}")
    ctx.say(f"spec {path}; checkout {ctx.root}; base {spec.base}; seeds {list(spec.train.seeds)}"
            + (f" (+{spec.train.second_seed} if the gate says {'/'.join(spec.rule.second_seed_on)})"
               if spec.train.second_seed is not None else " (no second seed in this job)"))
    ctx.say(f"prediction (stated before the run): {spec.prediction}")
    rl = spec.rule
    ctx.say(f"tier {rl.tier} (I-354), target {rl.target:+.4f}" + (f", non-inferiority margin {rl.delta}" if rl.delta
                                                                  else "")
            + (f", declared subset {rl.subset}" if rl.subset else "")
            + (f"; low power accepted: {rl.low_power}" if rl.low_power else ""))
    ctx.say(f"rule ({rl.kind}): primary {rl.primary}, check {rl.check}, EQUIV {rl.equiv}, harm mean {rl.harm_mean}, "
            f"record on {rl.seeds_for_record} seed(s) vs {rl.record_vs}, rule 6 at |d| > {rl.rule6_delta} or "
            f"wrong-tablet within {rl.rule6_wrong_tablet}, max kept SER {rl.max_kept_ser}")
    for d in spec.train.deviations:
        ctx.say(f"deviation (both arms): {d.var}={d.value if d.value is not None else '(unset)'}: {d.reason}")
    if spec.train.match_steps:
        ctx.say("the control trains the arm's optimiser steps (Train.match_steps): its epochs are counted by the job")
    if spec.pseudo is not None:
        ctx.say(f"pseudo-labels built by the job: {spec.pseudo.faces} (teacher {spec.pseudo.teacher}, threshold "
                f"{spec.pseudo.threshold})")
    for a in spec.arms:
        for d in a.deviations:
            ctx.say(f"deviation ({a.role}): {d.var}={d.value if d.value is not None else '(unset)'}: {d.reason}")


def zero_flags(ctx: Ctx, ctl_run: str, arm_run: str) -> list[str]:
    """Arm tablets at F1 0 that the control reads above 0 (rule 6)."""
    def pt(run: str) -> dict[str, Any]:
        return ODF.RunSummary.read(ctx.run_dir(run) / "summary.json").as_dict()["sign"]["per_tablet"]
    a, c = pt(arm_run), pt(ctl_run)
    new = sorted(p for p, v in a.items() if v.get("f1", 0) == 0 and c.get(p, {}).get("f1", 0) > 0)
    return [f"{arm_run}: {len(new)} tablet(s) at F1 0 that {ctl_run} reads above 0: {' '.join(new[:8])}"] if new else []


def run(spec: Spec, ctx: Ctx, spec_path: str = "") -> Verdict | None:
    header(ctx, spec, spec_path)
    rc = S.Recipe(ctx, spec)
    S.check_recipe(ctx, spec, rc)
    S.check_requirements(ctx, spec)
    power = S.power_check(ctx, spec)
    env_of = env_factory(spec, rc)
    allow = _preflight(ctx, spec, rc, env_of)
    jr = _Run(ctx, spec, rc, env_of, allow)
    first = spec.train.seeds[0]
    pairs = [jr.one_seed(s) for s in spec.train.seeds]
    ctx.head("the seed gate")
    p = spec.rule.primary
    gate = S.seed_gate(ctx, spec, jr.runs[(pairs[0][0], p)], jr.runs[(pairs[0][1], p)])
    ctx.say(f"seed gate on {p}, seed {first}: {gate}")
    jr.second_seed(gate, pairs)
    spread = jr.spread(pairs)
    runs, codes, question, record, flags, sub = jr.runs, jr.codes, jr.question, jr.record, jr.flags, jr.sub
    order = ([spec.base] if spec.read_base else []) + [m for pr in pairs for m in pr]
    every = list(dict.fromkeys(runs[(m, c)] for m in order for c in codes))
    read_sets = dict.fromkeys((spec.run_name(c, m), c) for m in order for c in codes)   # the job's own runs

    def words_all() -> None:
        ctx.head("words for every read (IDEAS I-306)")
        for r, c in read_sets:
            S.words(ctx, r, c)

    if spec.swap_check:
        ctx.head("the swap check over every read")
        ctx.run(["scripts/studies/face_swap_check.py", "reads", *every], what="face_swap_check")
    if ctx.mode == "plan":
        words_all()
        return None

    for r in runs.values():
        wt = S._WRONG.get((str(ctx.root), r))
        if wt and wt[1] >= wt[0] - spec.rule.rule6_wrong_tablet:
            flags.append(f"{r}: wrong-tablet F1 {wt[1]:.3f} within {spec.rule.rule6_wrong_tablet} of its own "
                         f"{wt[0]:.3f}")
    ctx.head("summary")
    for c in codes:
        ctx.say(f"{c}: " + "  ".join(f"{m} {_f1(ctx, runs[(m, c)]):.4f}" for m in order))
    if any(x is None for c in codes for x in question[c] + record[c]) or (sub and None in question[sub]):
        ctx.stop("a comparison gave no numbers: no verdict")
        return None
    mp = None
    if spec.rule.mean_interval:
        ctx.head(f"the seed-matched mean on {p} (Rule.mean_interval)")
        mp = S.mean_pair(ctx, spec, p, [runs[(c, p)] for c, _a in pairs], [runs[(a, p)] for _c, a in pairs],
                         spread, only=spec.rule.subset if sub else None)
        if mp is None:
            ctx.stop("the seed-matched mean gave no numbers: no verdict")
            return None
    own_noise(ctx, spec, question, power)
    v = evaluate(spec.rule, question, record if spec.read_base else None, sorted(set(flags)), mp)
    if ctx.mode == "rehearse":
        ctx.say(f"REHEARSAL (stand-ins: this tests the pipeline, it is no result): {v.line(spec.card)}")
        try:                          # the verdict file's shape, checked here, not after a real run's result
            OD.LibraryVerdict.dumps(verdict_record(ctx, spec, spec_path, v, question, record, pairs, every, mp,
                                                   spread, power))
        except OD.RecordError as e:
            ctx.stop(f"the verdict file could not be written: {e}")
        words_all()
        return v
    ctx.say(v.line(spec.card))
    write_verdict(ctx, spec, spec_path, v, question, record, pairs, every, mp, spread, power)
    words_all()                       # after the verdict: words never hold up or change a result
    return v


def _preflight(ctx: Ctx, spec: Spec, rc: S.Recipe, env_of: EnvOf) -> dict[str, Any]:
    """run's checks before any training: the base, the pseudo-labels, the data, the words, the models to train, the
    predicted reg.py diffs (returned: the allow lists), the memory, the detector and read inputs."""
    ctx.head(f"the base: {spec.base}")
    S.check_model(ctx, spec, spec.base)
    if spec.lineage_report:
        ctx.run(["scripts/studies/lineage_report.py", spec.base, "--why"], what="lineage_report")
    if spec.pseudo is not None:                   # I-355: the arm's pseudo-labels, built before any data check
        PSE.build(ctx, spec.pseudo, rc, lambda m: m == spec.base or S.check_model(ctx, spec, m))
    S.check_data(ctx, spec, env_of)
    if spec.train.match_steps:                    # I-355: the control's epochs, once both arms' data exist
        S.match_steps(ctx, spec, env_of)
    S.check_words(ctx, [r.code for r in spec.reads])
    ctx.head("the models this job trains")
    for a in spec.arms:
        for s in spec.seeds_all():
            st = S.model_state(ctx, a.models[s])
            ctx.say(f"{a.role} seed {s}: {a.models[s]}: " + {0: "finished (resumed, not retrained)",
                                                             1: "to train", 2: "FAILED"}[st])
            if st == 2:
                ctx.stop(S.model_done_mod().status(ctx.models() / a.models[s])[1])
    allow = S.predict_diffs(ctx, spec, rc, env_of)
    S.memory_preflight(ctx, spec, env_of)
    S.detr_inputs(ctx, spec, rc)
    S.read_input_checks(ctx, spec, rc)
    return allow


class _Run:
    """run's state from the first read on: the runs read per (model, set), the question's and the record's pairs per
    set (and the declared subset's), the rule-6 flags; the base read first when the spec says so."""

    def __init__(self, ctx: Ctx, spec: Spec, rc: S.Recipe, env_of: EnvOf, allow: dict[str, Any]) -> None:
        self.ctx, self.spec, self.rc, self.env_of, self.allow = ctx, spec, rc, env_of, allow
        self.runs: dict[tuple[str, str], str] = {}
        self.codes = [r.code for r in spec.reads]
        if spec.read_base:
            for c in self.codes:
                self.runs[(spec.base, c)] = S.read(ctx, spec, rc, spec.base, c)
        self.question: dict[str, list[Any]] = {c: [] for c in self.codes}
        self.sub = subset_key(spec.rule) if spec.rule.tier == "explore" and spec.rule.subset else None
        if self.sub:
            self.question[self.sub] = []
        self.record: dict[str, list[Any]] = {c: [] for c in self.codes}
        self.flags: list[str] = []
        self.standin = ctx.mode == "rehearse"

    def model_for_diff(self, m: str) -> str:
        return self.spec.base if self.standin else m

    def one_seed(self, seed: int) -> tuple[str, str]:
        ctx, spec, rc, runs, codes = self.ctx, self.spec, self.rc, self.runs, self.codes
        ctl = S.train(ctx, spec, "control", seed, self.env_of, rc)
        for c in codes:
            runs[(ctl, c)] = S.read(ctx, spec, rc, ctl, c)
        arm = S.train(ctx, spec, "arm", seed, self.env_of, rc)
        for c in codes:
            runs[(arm, c)] = S.read(ctx, spec, rc, arm, c)
        ctx.head(f"seed {seed}: arm - control (the question)" + (" [stand-ins]" if self.standin else ""))
        S.reg_diff(ctx, self.model_for_diff(ctl), self.model_for_diff(arm), AL.question_allow(spec))
        for c in codes:
            self.question[c].append(S.pair(ctx, spec, c, runs[(ctl, c)], runs[(arm, c)], seed, "arm - control"))
        if self.sub:
            p = spec.rule.primary
            self.question[self.sub].append(S.pair(ctx, spec, p, runs[(ctl, p)], runs[(arm, p)], seed,
                                                  "arm - control", only=spec.rule.subset))
        if spec.error_breakdown:
            p = spec.rule.primary
            ctx.run(["-m", "cuneiform.error_breakdown", ",".join(f"{d}/index.jsonl" for d in spec.control.data),
                     runs[(ctl, p)], runs[(arm, p)]], what="error_breakdown")
        if spec.read_base:
            self._against_base(seed, ctl, arm)
        if ctx.mode == "run":
            for c in codes:
                self.flags.extend(zero_flags(ctx, runs[(ctl, c)], runs[(arm, c)]))
        return ctl, arm

    def _against_base(self, seed: int, ctl: str, arm: str) -> None:
        """The seed's control and arm each against the base: the stage alone, and the record decision."""
        ctx, spec, runs = self.ctx, self.spec, self.runs
        for m, lab, into in ((ctl, "control - BASE (the stage alone)", None),
                             (arm, "arm - BASE (the record decision)", self.record)):
            ctx.head(f"seed {seed}: {lab}")
            S.reg_diff(ctx, spec.base, self.model_for_diff(m), self.allow.get(m, {}))
            for c in self.codes:
                pr = S.pair(ctx, spec, c, runs[(spec.base, c)], runs[(m, c)], seed, lab)
                if into is not None:
                    into[c].append(pr)

    def second_seed(self, gate: str | None, pairs: list[tuple[str, str]]) -> None:
        """The second seed when the seed gate asks for it (its pair appended to PAIRS), and the arm's spread."""
        ctx, spec, runs = self.ctx, self.spec, self.runs
        if spec.train.second_seed is not None and gate in spec.rule.second_seed_on:
            s2 = spec.train.second_seed
            pairs.append(self.one_seed(s2))
            ctx.head("the arm's spread between seeds")
            S.reg_diff(ctx, self.model_for_diff(pairs[0][1]), self.model_for_diff(pairs[-1][1]), AL.spread_allow())
            for c in self.codes:
                S.pair(ctx, spec, c, runs[(pairs[0][1], c)], runs[(pairs[-1][1], c)], None, "arm seed spread")
        else:
            ctx.say("second seed: " + ("none in this job (the spec); " if spec.train.second_seed is None else
                                       f"the gate says {gate}, not {'/'.join(spec.rule.second_seed_on)}; ")
                    + "the record does not move on one seed" * (spec.rule.seeds_for_record > len(pairs)))

    def spread(self, pairs: list[tuple[str, str]]) -> float | None:
        """Every role trained on two or more seeds: their spread, measured (None otherwise)."""
        ctx, spec, runs = self.ctx, self.spec, self.runs
        if len(spec.train.seeds) < 2:
            return None
        p = spec.rule.primary
        ctx.head("the spread between training runs (each role's seeds; measured by this job)")
        for i, role in enumerate(("control", "arm")):
            ms = [pr[i] for pr in pairs]
            S.reg_diff(ctx, self.model_for_diff(ms[0]), self.model_for_diff(ms[1]), AL.spread_allow())
            for c in self.codes:
                S.pair(ctx, spec, c, runs[(ms[0], c)], runs[(ms[1], c)], None, f"{role} seed spread")
        spread = S.measured_sigma(ctx, p, [[runs[(pr[i], p)] for pr in pairs] for i in (0, 1)])
        if spread is not None:
            ctx.say(f"measured spread between training runs on {p}: sigma {spread:.4f} (the set's: "
                    f"{spec.read_set(p).sigma})")
        return spread


def own_noise(ctx: Ctx, spec: Spec, question: dict[str, list[Pair]], power: list[Power]) -> None:
    """After the comparisons (I-354): each primary pair's own tablet SE (from its widened half-width less the training
    spread) beside the reference pair's that the power check used, and the detectable effect it implies. The power
    check's reference is a null pair; a change whose effect is uneven across tablets is noisier, so this line says how
    far the check was from the comparison it judged."""
    from .. import power as PW
    rl = spec.rule
    ref = next((x for x in power if x.set == rl.primary), None)
    key = subset_key(rl) if rl.tier == "explore" and rl.subset else rl.primary
    for p in question.get(key) or []:
        se = max(0.0, (p.half / PW.Z_ALPHA) ** 2 - 2 * p.sigma ** 2) ** .5
        seeds = rl.seeds_for_record if rl.tier == "adopt-headline" else len(spec.train.seeds)
        det = PW.detectable(rl.tier, se, p.sigma, seeds=seeds, delta=rl.delta)
        ctx.say(f"power from the comparison's own noise (seed {p.seed}, {key}): tablet SE {se:.4f}"
                + (f" (the power check's reference: {ref.se:.4f})" if ref else "")
                + f"; {rl.tier} detects {det:+.4f} on {seeds} seed(s) against the target {rl.target:+.4f}")


def _f1(ctx: Ctx, run: str) -> float:
    return ODF.RunSummary.read(ctx.run_dir(run) / "summary.json").as_dict()["sign"]["f1"]


def verdict_record(ctx: Ctx, spec: Spec, spec_path: str, v: Verdict, question: dict[str, list[Pair]],
                   record: dict[str, list[Pair]], pairs: list[tuple[str, str]], every: list[str],
                   mean: Pair | None = None, spread: float | None = None,
                   power: list[Power] | None = None) -> dict[str, Any]:
    """The verdict file's content (cuneiform.ondisk.LibraryVerdict: numpy scalars written as plain values, the
    pairs' shape checked; a numpy bool stopped I-321's verdict file after its result, 2026-12-01)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.root, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"card": spec.card, "job": ctx.job, "spec": spec_path, "verdict": v.verdict, "provisional": v.provisional,
            "line": v.line(spec.card), "reasons": v.reasons, "rule6_flags": v.flags,
            "rule": {k: getattr(spec.rule, k) for k in spec.rule.__dataclass_fields__},
            "question": {c: [p.as_dict() for p in ps] for c, ps in question.items()},
            "record": {c: [p.as_dict() for p in ps] for c, ps in record.items()},
            **({"mean": mean.as_dict()} if mean is not None else {}),
            **({"measured_sigma": {"set": spec.rule.primary, "sigma": spread}} if spread is not None else {}),
            "tier": spec.rule.tier,
            "power": [{**dataclasses.asdict(x), "ok": x.ok} for x in (power or [])],
            "models": [list(p) for p in pairs], "base": spec.base, "runs": every, "commit": commit,
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}


def write_verdict(ctx: Ctx, spec: Spec, spec_path: str, v: Verdict, question: dict[str, list[Pair]],
                  record: dict[str, list[Pair]], pairs: list[tuple[str, str]], every: list[str],
                  mean: Pair | None = None, spread: float | None = None, power: list[Power] | None = None) -> Path:
    f = ctx.path(f"logs/{ctx.job}.verdict.json")
    out = verdict_record(ctx, spec, spec_path, v, question, record, pairs, every, mean, spread, power)
    f.parent.mkdir(parents=True, exist_ok=True)
    OD.LibraryVerdict.write(f, out)
    ctx.say(f"verdict written:{f.relative_to(ctx.root).as_posix()}")
    return f


def rehearse_report(ctx: Ctx) -> int:
    ctx.head("rehearsal report")
    ctx.say(f"{len(ctx.stops)} check(s) would stop the job" + (":" if ctx.stops else ""))
    for s in ctx.stops:
        ctx.say(f"  STOP {s}")
    ctx.say(f"{len(ctx.standins)} difference(s) of the stand-ins (not counted)")
    ran = sum(c.ran for c in ctx.cmds)
    ctx.say(f"{len(ctx.cmds)} commands: {ran} run on stand-ins, {len(ctx.cmds) - ran} left to the job (they write)")
    ctx.say("REHEARSAL PASSED" if not ctx.stops else "REHEARSAL: the job would stop")
    return int(bool(ctx.stops))


def main_run(spec: Spec, ctx: Ctx, spec_path: str) -> int:
    try:
        v = run(spec, ctx, spec_path)
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    if ctx.mode == "rehearse":
        return rehearse_report(ctx)
    if ctx.mode == "plan":
        for c in ctx.cmds:
            ctx.say(f"PLAN {c.key()}")
        return 0
    if v is None:
        return 1
    ctx.say("JOB_DONE")
    return 0
