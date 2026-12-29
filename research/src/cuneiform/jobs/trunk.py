"""The trunk flow (IDEAS I-285; I-079, I-081): a job that trains a chain of models (a multi-period trunk and the
per-period fine-tunes from it, or any models that repeat a recorded command with stated changes), reads every period's
val sets with each model and the period's control, and judges the result per period by the spec's own rule.

A spec file defines TRUNK = Trunk(...) (or PARAMS = {...} and trunk_for(**params) -> Trunk, for a job with parameters
the lead writes in before queueing: I-079's fine-tune seeds). It runs as a job, as every library job
(python -m cuneiform.jobs SPEC --job NAME). It replaces the bash jobs written on 9d6b42b6f3:scripts/dev/pairjob.sh
(trunk v2, I-081's encoder trunk, the fine-tune seeds): every step of theirs is here once, as code.

What the spec states (nothing has a default that stands in for a choice; a missing field stops at validate):
  models      in training order; each a Model: its name, init, the recorded model it repeats (Like: that model's
              train_face command and job variables, each checked against the values the spec was written for), the
              changes to that record with their reasons, and optionally the epoch gate (Gate, scripts/recog/
              epoch_gate.py), the memory replay (Replay, batch_memory.py), the lineage plan over its dirs, its val
              split checked equal to another model's before and after training, its training curve printed beside
              another's, and the reg.py diff allow lists against other models after training
  sets        the read sets (tag, frozen set code, period, sigma, delta, the models read after the period's control)
  controls    per period, the control read first (the recipe's MODEL, or another with its reason)
  compare     the comparisons in order: CI (paired_ci.py, printed), RecordCI (paired_ci.py from an earlier read of the
              set, e.g. its read of record, to this job's reads; printed) and Pairs (widened_pairs.py: the numbers the
              rule uses, from its JSON, never from printed lines)
  read_diffs  reg.py diff A B --allow LIST of models the job reads but does not train, before any read
  made        models the job makes, not trains, first (IDEAS I-428; trunkgates.FromGate): average_checkpoints.py from a
              run stopped at its gate (its verdict's checkpoint; k=1 the gate's epoch alone), checked against the verdict
              and a stated model's lineage; outside a run its stand-in stands for it
  averaged    models the job makes as the mean of a FINISHED run's last kept epochs (IDEAS I-462; trunkavg.FromRun):
              average_checkpoints.py SOURCE NAME K, checked against SOURCE's kept epochs, lineage and val split, and
              for running statistics (none in a ConvNeXt model); a pending source's stand-in stands for it meanwhile
A reads-only job (IDEAS I-363, I-380) trains nothing: models=(), no training periods; it reads its sets with the
controls and the sets' models and compares the reads. A test set is read to report, never to choose (IDEAS I-505).
  decide      the decision rule: a function of the pairs' outcomes (Outcomes) returning a Decision; tests call it on
              made-up outcomes, so every branch of a rule is checked before the job runs. Outcomes.reads() gives a rule
              that measures the reads itself the runs used, their wrong-tablet controls and the tablets left out
              (trunkprep.Reads; I-554's line-end excess)
  prepare     commands run at the first GPU step, before any training, each when its one output file is missing
              (trunkprep.Prepare; I-554: the forced alignment its arm trains on)
  rule6       the rule-6 thresholds; prediction and rule (the text stated before the run)
  after       (a job split at its gates, I-081) the previous stage: its job, the verdict it must hold and the model
              whose checkpoint this job resumes

A job split at its gates: a model's Gate with on_pass "end" ends the job on a pass too (CONTINUE-RECOMMENDED, the
checkpoint's epoch and SHA-256 in the verdict file); such a job has no reads, comparisons or decide. The next stage is
its own job and spec (after=After(...)): it refuses to start unless the previous verdict file says so and the model's
state.pt is the checkpoint it recorded; it trains the model on from there (train_face resumes state.pt on the full
run's LR schedule; STOP_AFTER only moves where it stops).

What a run does, in order (each check stops the job: rule 4):
  0. the previous stage (after): its verdict file and the checkpoint it recorded
  1. the recipe: one training env for the stated periods (and the tokens it must hold), each set's read env (its
     model of record = the control unless the spec says why not, the values the spec expects, the LM file, gold
     parse; the sparse re-detection is behaviour since I-338, gated by face_infer); the scorer's gold parse; the spec's own checks and files
  2. every model the job uses but does not train is finished; each model to train: finished (resumed), to train, or
     FAILED (stops); each Like record as the spec expects; the data dirs and EXCLUDE_PIDS files exist
  3. CPU: the lineage plan over a model's dirs (the newest version, or its named exception's: cuneiform.jobs.
     lineageplan; it must exclude nothing the model's EXCLUDE_PIDS lacks); the
     val split predicted (train_face's own rows and split_for, via batch_memory.training_rows) equal to another
     model's; the memory replay under its limit (and, when stated, the same batches as a logged run)
  4. the read inputs (cuneiform-set-inputs over the shared inputs spec: built when missing, then each
     set checked by face_infer's INPUTS_ONLY gates) BEFORE any training
  5. GPU, the prepare commands (each when its file is missing); per model in order: the gate (train to the gate epoch with STOP_AFTER, then epoch_gate.py; STOP ends the job
     with its verdict, and so does a CONTINUE of a gate with on_pass "end"), the training (resumed by train_face; a
     FAILED run stops), its record checked (the job's env exactly, init, dirs, epochs, kept SER), its val split, its curve, the lineage guard on every guarded frozen set but
     the accepted ones, reg.py diff with each stated allow list
  6. GPU, per set: the control, then each model, every read with the set's recipe env, the model swapped, its inputs
     from setinputs and RESUME=1; scored; the wrong-tablet control beside it (two at a time on the CPU); the control's
     recipe.py check; every read of the set made exactly as the control's
  7. the re-reads compared with an earlier job's reads of the same models (like with like only); the comparisons in
     the spec's order; rule 6 per set; the decision; `VERDICT <title>: ...` and logs/<job>.verdict.json; the words of
     every read (add_words.py with the period's word model of record, checked before any read; I-306, I-396); JOB_DONE

Modes (python -m cuneiform.jobs SPEC --job NAME ...):
  --preflight  the checks that need no GPU (steps 1-4, the inputs checked in rehearsal), nothing written outside a
               temporary directory; ends at the first GPU step with the list of checks that would stop the job
  --rehearse   the preflight, then every post-training step on stand-ins: a model to train by the model its Like
               names (or its init), a read by the set's read of record; the gate on its control; nothing written into
               runs/, data/models/ or logs/; the decision computed on the stand-ins (it tests the pipeline, it is no
               result). --quick skips the wrong-tablet controls and the memory replay
  --plan       the commands the job would issue, in order (scripts/jobs/plan_diff.py compares them with a bash job's)
  --set VAR=VALUE  (rehearse, plan and preflight only) a parameter of a PARAMS spec given another value for this
               rehearsal; a run takes the values written in the spec"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING


from .. import atf as A
from .. import evalsets as E
from cuneiform.settings import feature_flags as FF
from .. import hostmem as HM
from .. import ondisk as OD
from .. import ondisk_data as ODD
from .. import ondisk_files as ODF
from .. import recipe as RP
from . import catchup as CU
from . import flowend as FE
from . import lineageplan as LP
from . import pending as PD
from . import setinputs as SI
from . import goldparse as GP
from . import steps as S
from . import trunkchecks as TC
from . import trunkavg as TA
from . import trunkgates as TG
from . import trunkprep as TP
from . import trunkstage as TS
from . import trunkstrata as TSR
from . import trunkterms as TT
from .trunkgates import _chain, _gate_numbers  # noqa: F401   (kept apart from this module: its size)
from .context import Ctx, Stop
from .env_tokens import split_env
from .job import rehearse_report
from . import spec as SP

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from typing import Any

    from .. import lineage_plans as LPV

ANY = "*"                       # Like.env: the variable must be recorded; any value is repeated as recorded
TRAIN_FACE = S.TRAIN_FACE
FACE_INFER = S.FACE_INFER
MISMATCH = ("-m", "cuneiform.wrong_tablet")


# ---- the spec --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rec:
    """A Like.env value: the same variable as recorded by MODEL (I-079's fine-tunes hold J's EXCLUDE_PIDS)."""
    model: str


@dataclass(frozen=True)
class Like:
    """The recorded model a new one repeats: its train_face command (data dirs, epochs) and job variables, with the
    values the spec was written for. Variables the recipe's training env sets (KEEP) and retired flags at their adopted
    value (featureflags) are not repeated: the training env of today's recipe sets them."""
    model: str
    env: dict[str, str | Rec]   # {VAR: value | ANY | Rec(model)}: what its record must hold
    epochs: int | None          # its recorded epochs (None: any, repeated as recorded)
    init: str                   # its recorded face_init (a model name)
    only: bool                  # True: a recorded job variable the spec does not list stops (nothing unseen repeats)


@dataclass(frozen=True)
class Change:
    """One difference from the Like record, with its reason: an env variable, or "data" / "epochs" (the command)."""
    var: str
    value: str
    reason: str


@dataclass(frozen=True)
class Gate:
    """An early stop rule (python -m cuneiform.epoch_gate, stated before the run): train to epoch AT with STOP_AFTER,
    compare the per-period val SER over EPOCHS with CONTROL's logged curve; CONTINUE when at least NEED periods are
    ahead by more than Z sd; STOP ends the job (its verdict, JOB_DONE, the model's state.pt kept). ON_PASS says what a
    CONTINUE does: "train" goes on to the full training in the same job; "end" ends the job with the verdict
    CONTINUE-RECOMMENDED (a job split at its gates, I-081: the lead reviews the numbers and queues the next stage,
    which resumes the state.pt this job recorded; Trunk.after)."""
    at: int
    control: str
    epochs: tuple[int, ...]
    need: int
    z: float
    tries: int                  # train_face attempts to reach the gate (a killed run resumes from state.pt)
    json: str                   # its --json, "{job}" replaced
    on_pass: str                # "train" | "end" (ON_PASS above); every gate of a chain the same
    middle: int | None = None   # a STOP with at least this many periods ahead goes on to THEN (a middle outcome)
    then: Gate | None = None    # the next gate (a later epoch), stated with this one
    margin: float | None = None  # I-403: a fixed SER margin in place of z sd (z then 0): epoch_gate.py --margin
    control_unfinished: bool = False   # I-403: CONTROL may be a run stopped at a gate (its state.pt), holding at
    #                                    least the compared and reported epochs (epoch_gate.py --control-unfinished)
    report: tuple[int, ...] = ()       # epochs whose curves epoch_gate prints and records beside the rule (--report)
    words: tuple[str, ...] | None = None   # (pass, stop): the verdict's words when the gate decides something other than
    #                                        continuing training (I-403: which encoder size); on_pass "end" only (two
    #                                        words: trunkgates checks the length a spec wrote)
    behind_max: int | None = None      # I-404: a STOP also when more than this many periods are behind (epoch_gate.py
    #                                    --behind-max; with it NEED may be 0: a non-inferiority rule)
    also: Gate | None = None           # I-404: a second rule at the same epoch against its own control; the gate says
    #                                    CONTINUE only when both do (the middle outcome reads this gate's own count)
    periods: tuple[str, ...] = ()      # I-404: the periods the rule compares (epoch_gate.py --periods; () its default,
    #                                    Ur III, OB, MB and NB): e.g. NA alone against an NA model's curve


ON_PASS = TT.ON_PASS
CONTINUE_RECOMMENDED = TG.CONTINUE_RECOMMENDED   # the verdict of a gate that ends the job on a pass


@dataclass(frozen=True)
class After:
    """The previous stage of a job split at its gates (I-081): this job starts only when logs/<JOB>.verdict.json
    exists and its verdict is VERDICT, and MODEL's checkpoint is the one that verdict recorded (state.pt's epoch and
    SHA-256), or this job's own continuation of it (a killed run of this job, logs/<this job>.resumed-from.json)."""
    job: str                    # the previous stage's job name
    verdict: str                # the verdict it must hold (CONTINUE_RECOMMENDED)
    model: str                  # the model whose state.pt it left at its gate; this job trains it on from there
    changes: tuple[Change, ...] = ()   # I-404: settings of MODEL changed since the previous stage, each with its reason
    #                                    (trunkstage: any other difference from the previous stage's record stops)
    first_guard: TS.FirstGuard | None = None   # I-404: the lineage-plan versions the first stage was judged under,
    #                                    stated where the previous verdict predates their record (trunkstage.judged)


@dataclass(frozen=True)
class Replay:
    """The memory replay before training (batch_memory.py on the CPU, the model's command and env)."""
    json: str                   # its --json, "{job}" replaced
    peak_gb: float              # the job stops above this predicted peak
    same_batches_as: str | None = None   # every epoch's largest batch must be this model's logged one (its batches)
    upto_gate: bool = False     # I-403: the limit applies to the epochs the job trains (to its last gate's epoch; a
    #                             job that ends at its gate), every epoch's prediction still printed


@dataclass(frozen=True)
class Model:
    """One model the job trains (train_face.py DATA data/models/NAME EPOCHS - data/models/INIT)."""
    name: str
    init: str                   # face_init: a model trained earlier in the job or an existing one; "" fresh heads
    #                             (I-404: train_face with no face init, the vocabulary from the training rows)
    like: Like
    changes: tuple[Change, ...] = ()
    gate: Gate | None = None
    replay: Replay | None = None
    lineage_plan: str | None = None    # --exclude-out file ("{job}"): the lineage plan over its dirs must exclude
    #                                    nothing its EXCLUDE_PIDS file lacks (its rows are its Like's)
    split_as: str | None = None        # its val split = this model's: predicted before training, checked after
    split_scope: str = "all"           # all | periods | data (I-404): what of split_as's split it must equal (SCOPES)
    curve_vs: str | None = None        # after training, its per-period val SER per epoch printed beside this model's
    diffs: tuple[tuple[str, str], ...] = ()   # (other model, allow list): reg.py diff OTHER NAME --allow LIST
    tries: int = 5                     # train_face attempts (pairjob's pj_train: 5)


@dataclass(frozen=True)
class Control:
    model: str
    why: str                    # "" when it is the recipe's MODEL of its period; else why the control is another


@dataclass(frozen=True)
class ReadSet:
    tag: str                    # the job's name for the set (run names, the inputs spec's tag)
    code: str                   # the frozen set
    period: str
    sigma: float                # the training-run spread (paired_ci SIGMA_SEED, widened_pairs --sigma)
    delta: float                # the equivalence band (EQUIV, --equiv)
    models: tuple[str, ...]     # read after the period's control, in order
    ctl_trained: bool = False   # the tablets the control's lineage trained on, chose on or holds are listed
    #                             (Pairs / CI exclude="ctl_trained" leave them out when the list is not empty)
    standin: str | None = None  # the rehearsal's stand-in for the set's reads, named: an earlier read of the set
    #                             (default: its read of record, or that of the set it is a forward version of)
    repro_tag: str | None = None  # the tag the earlier job's reads of this set were named by (default: TAG); e.g. its
    #                               read of the base set a forward version is cut from (I-396: navalfs for na-valv2)
    name: str | None = None     # the set's run names, "{model}" in it (default <run_prefix><tag>-<model>): a gold
    #                             version's reads are named <code>.{model}.<decode> (I-367, I-398; trunkchecks.run_name)
    apart: tuple[str, ...] = ()  # I-404: report-apart lists of the control's tablets added to ctl_trained (files)
    arm_lineage: bool = False   # I-404: the tablets of the set that a model trained in this job holds copies of in its
    #                             lineage (today's lists: a later stage's ids reported apart) join ctl_trained too
    early: str = ""             # I-448: why the control's read is made at the first GPU step, before any training
    #                             (inputs no read has used yet: a failure shows before the GPU hours; trunkstrata)
    record_not_compared: str = ""   # I-448: why rule 6 does not compare the control's read with the set's read of
    #                                 record (it was made by another model, e.g. mb-kassite-val's by mb-face-05: there
    #                                 is nothing to reproduce); empty: compared, as every set until then


@dataclass(frozen=True)
class CI:
    """paired_ci.py CONTROL ARM... on TAG (printed; the rule never reads it)."""
    tag: str
    control: str
    arms: tuple[str, ...]
    title: str
    exclude: str | None = None  # "ctl_trained" or a file of tablet ids
    spread: bool = False        # SIGMA_SEED=0 and no EQUIV: tablet sampling only (two seeds of one model)


@dataclass(frozen=True)
class RecordCI:
    """paired_ci.py RECORD ARM-RUNS on TAG (printed; the rule never reads it): an earlier read of the set (a run, e.g.
    its read of record) against this job's reads of the ARMS (models read on TAG), so the change since that read is
    shown with its tablet interval. SIGMA is the training-run spread when the record read another model (0: the same
    model, read-time changes only); DETR_WHY, when not empty, is why the two sides may read other detector boxes
    (paired_ci's ALLOW_DETR_DIFF=1, its guard otherwise stops)."""
    tag: str
    record: str
    arms: tuple[str, ...]
    title: str
    sigma: float
    detr_why: str = ""
    exclude: str | None = None  # a file of tablet ids left out on both sides


@dataclass(frozen=True)
class Pairs:
    """widened_pairs.py over (control, arm) model pairs on TAG: the numbers the rule uses (logs/<job>-LABEL.json)."""
    label: str
    tag: str
    pairs: tuple[tuple[str, str], ...]
    exclude: str | None = None  # "ctl_trained" (when its list is not empty) or a file of tablet ids
    only: tuple[str, str] | None = None   # I-448: a stratum, (label, value): only the set's tablets whose set label
    #                                       (evalsets.SET_LABELS) LABEL is VALUE, e.g. ("source", "ebl"); the others
    #                                       join EXCLUDE's (logs/<job>-<label>-exclude.txt)


@dataclass(frozen=True)
class Rule6:
    """The rule-6 checks (a flag holds the verdict): pairjob's pj_rule6 and pj_repro."""
    delta: float                # |arm F1 - control F1| above this
    wrong_tablet: float         # a read's wrong-tablet F1 more than this above the control's
    zero_ctl: float             # a tablet at F1 0 that the control reads above this
    record: float               # the control's read more than this from the set's read of record
    repro: float                # a re-read more than this from the earlier job's read of the same model
    max_ser: float              # a trained model's kept (or a period's final) val SER at or above this stops


@dataclass(frozen=True)
class Check:
    """A check of the spec's own (e.g. pinned weights): FN(ctx) returns the problem, or None."""
    why: str
    fn: Callable[[Ctx], str | None]


@dataclass
class Decision:
    verdict: str                # the job's verdict in a few words
    line: str                   # the VERDICT line after "VERDICT <title>: "
    detail: dict[str, Any]      # per period: what the rule said and its numbers (the verdict file)
    flags: int = 0              # rule-6 flags the rule itself raised


@dataclass(frozen=True)
class Trunk:
    card: str
    title: str                  # the VERDICT line's name ("I-081 cnxt trunk")
    question: str
    prediction: str             # stated before the run
    rule: str                   # the decision rules as stated (where: the spec's docstring)
    tier: str                   # its gate tier (I-354, cuneiform.power.TIERS): explore, adopt-cheap, adopt-headline;
    #                             decide() implements it (power.outcome gives each tier's outcome for a pair)
    run_prefix: str             # run names <prefix><tag>-<model> (a set's own name apart: ReadSet.name)
    gold_parse: str
    train_periods: tuple[str, ...]      # their `recipe.py env P train` must be one env (every model trains on it)
    train_holds: tuple[str, ...]        # tokens that env must hold
    read_expect: dict[str, str]         # `recipe.py env P read --set CODE` values every set must have
    read_expect_skip: tuple[str, ...]   # periods read_expect does not apply to
    controls: dict[str, Control]        # {period: Control}
    inputs: str                         # the setinputs spec (jobs/specs/val_read_inputs.py)
    models: tuple[Model, ...]
    sets: tuple[ReadSet, ...]
    compare: tuple[Any, ...]            # CI, RecordCI and Pairs, in order
    decide: Callable[[Outcomes], Decision] | None   # (Outcomes) -> Decision; None when the job ends at a gate (the
    #                                                 gate decides)
    accepted: tuple[str, ...]           # guarded frozen sets a trained model's lineage may touch (stated)
    rule6: Rule6
    control_check: bool                 # recipe.py check of each control read (XX lines stop)
    repro_prefix: str | None            # the earlier job's run prefix its reads of the same models are compared with
    requires: tuple[str, ...] = ()      # files that must exist
    checks: tuple[Check, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    after: After | None = None          # the previous stage this job continues (None: the job starts from nothing)
    read_diffs: tuple[tuple[str, str, str], ...] = ()   # (a, b, allow): reg.py diff A B --allow ALLOW before any read
    #                                                     (models the job reads but does not train; a reads-only job)
    made: tuple[TG.FromGate, ...] = ()  # models made (not trained) from a gate's checkpoint first (I-428; trunkgates)
    averaged: tuple[TA.FromRun, ...] = ()   # models made as the mean of a finished run's last kept epochs (I-462;
    #                                         trunkavg), after the gates' models, before any check reads them
    prepare: tuple[TP.Prepare, ...] = ()   # commands run at the first GPU step, before any training (I-554)
    inherited_inventory: Callable[[Trunk, Path, dict[str, Collection[str]], dict[str, str]], bool] | None = None
    #   exact, owner-approved historical hits on sets outside the reads
    pending: tuple[tuple[str, str, str], ...] = ()   # (model, stand-in, why): models a reads-only job reads that an
    #   earlier job still trains (I-404's test step; cuneiform.jobs.pending): a rehearsal checks the stand-in's files in
    #   their place, a plan names them as the run will, a run stops until they are finished


def ends_at_gate(tj: Trunk) -> bool:
    """The job ends at a gate whatever it says (its gates end the job on a pass): no training to the end, no reads."""
    return any(m.gate and m.gate.on_pass == "end" for m in tj.models)


def validate(tj: Trunk) -> list[str]:
    names = [m.name for m in tj.models]
    bad = TT.head_terms(tj, names) + TT.model_terms(tj, names) + TT.set_terms(tj, names) + TT.compare_terms(
        tj, CI, RecordCI, Pairs) + TT.end_terms(tj, names)
    a = tj.after
    return bad + TS.after_terms(a) + TC.check_names(tj) + TSR.pair_terms(tj) + TG.made_terms(tj) + TA.terms(tj) + TP.terms(tj) + PD.trunk_terms(
        tj, names) + [
        e for m in tj.models for e in TG.terms(m.name, _chain(m.gate), m.replay) + TG.split_terms(m)]


def load(path: Path | str, sets: dict[str, Any] | None = None) -> Trunk | None:
    """TRUNK from a spec file (or trunk_for(**PARAMS) with SETS replacing written values); None when the file defines
    neither. An invalid spec, an unknown --set name, or --set on a spec without PARAMS stops (ValueError)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such spec file")
    mod = SP.exec_file(p, f"jobspec_{p.stem}")
    tj, make, params = getattr(mod, "TRUNK", None), getattr(mod, "trunk_for", None), getattr(mod, "PARAMS", None)
    if tj is None and make is None:
        if sets:
            raise ValueError(f"{p}: --set is for a trunk spec with PARAMS")
        return None
    if make is not None:
        if tj is not None or not isinstance(params, dict):
            raise ValueError(f"{p}: a trunk spec with parameters defines PARAMS and trunk_for(**params), and no TRUNK")
        unknown = sorted(set(sets or {}) - set(params))
        if unknown:
            raise ValueError(f"{p}: --set {', '.join(unknown)}: not a parameter ({', '.join(params)})")
        tj = make(**{**params, **(sets or {})})
    elif sets:
        raise ValueError(f"{p}: --set: this trunk spec has no parameters")
    if not isinstance(tj, Trunk):
        raise ValueError(f"{p}: TRUNK is not a Trunk(...)")
    bad = validate(tj)
    if bad:
        raise ValueError(f"{p}: invalid trunk spec:\n  " + "\n  ".join(bad))
    return tj


# ---- outcomes: what the rule reads -----------------------------------------------------------------------------------
class Outcomes:
    """The comparisons' numbers as the rule reads them: each Pairs label's widened_pairs.py JSON (pairs and the
    direction rule), and each read's pooled sign F1; reads: the job's reads (trunkprep.Reads; None in made-up
    outcomes), for a rule that measures them."""

    def __init__(self, pairs: dict[str, dict[str, Any]], f1: dict[tuple[str, str], float], flags: int = 0,
                 meta: dict[str, dict[str, Any]] | None = None, reads: TP.Reads | None = None) -> None:
        self.pairs, self._f1, self.flags, self._meta, self.reads = pairs, f1, flags, meta or {}, reads

    def meta(self, model: str) -> dict[str, Any]:
        """A trained model's meta.json (its per-period val SER by epoch: "period_ser")."""
        return self._meta[model]

    def pair(self, label: str, i: int = 0) -> dict[str, Any]:
        if label not in self.pairs:
            raise KeyError(f"no pairs labelled {label!r} (the spec's compare: {', '.join(self.pairs)})")
        return self.pairs[label]["pairs"][i]

    def state(self, label: str, i: int = 0) -> str:
        """above | below (the widened interval clears 0) | equivalent (within the band) | undecided."""
        p = self.pair(label, i)
        return "above" if p["clears"] == "above" else "below" if p["clears"] == "below" else \
            "equivalent" if p["equivalent"] else "undecided"

    def d(self, label: str, i: int = 0) -> float:
        return float(self.pair(label, i)["d"])

    def direction(self, label: str) -> dict[str, Any]:
        return self.pairs[label]["direction"]

    def f1(self, tag: str, model: str) -> float:
        return self._f1[(tag, model)]


# ---- the run ---------------------------------------------------------------------------------------------------------
class _Preflight(Exception):
    """The preflight reached the first GPU step."""


@dataclass
class _Plan:
    data: list[str]
    epochs: int
    env: dict[str, str]         # the job's variables (the Like record's, then the changes)


@dataclass
class _State:
    train_env: dict[str, str] = field(default_factory=dict)
    train_unset: tuple[str, ...] = ()
    read_env: dict[str, tuple[dict[str, str], tuple[str, ...]]] = field(default_factory=dict)  # tag -> (env, unset)
    src: dict[str, str] = field(default_factory=dict)  # tag -> the read's source run
    inputs: dict[str, dict[str, str]] = field(default_factory=dict)  # tag -> {VAR: value} (setinputs)
    plans: dict[str, _Plan] = field(default_factory=dict)  # model -> _Plan
    runs: dict[tuple[str, str], str] = field(default_factory=dict)  # (tag, model) -> the run whose numbers are used
    mm: list[tuple[str, Any]] = field(default_factory=list)  # (run, proc) background wrong-tablet controls
    wrong: dict[str, tuple[float, float]] = field(default_factory=dict)  # run -> (matched F1, mismatched F1)
    ctl_trained: dict[str, str | None] = field(default_factory=dict)  # tag -> file (None: empty list)
    pair_json: dict[str, str] = field(default_factory=dict)  # label -> its JSON path
    gate: list[dict[str, Any]] = field(default_factory=list)  # each gate's epoch_gate.py JSON, in order
    tmp: Path | None = None
    flags: list[str] = field(default_factory=list)
    prev: dict[str, Any] | None = None  # the previous stage's verdict (Trunk.after), as read
    # model -> its training settings (trunkstage.settings)
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    judged: tuple[LPV.Guard, str] | None = None  # (lineage_plans.Guard, how): what a later stage is judged under
    # model -> training ids reported apart (lineageplan.check)
    lineage_apart: dict[str, list[str]] = field(default_factory=dict)
    # model -> {set code: why}: today's guard alone refuses
    guard_apart: dict[str, dict[str, str]] = field(default_factory=dict)
    # tag -> {model: set tablets its lineage copies (arm_lineage)}
    read_apart: dict[str, dict[str, list[str]]] = field(default_factory=dict)


def _trained(tj: Trunk) -> set[str]:
    return {m.name for m in tj.models}


def standin(tj: Trunk, name: str) -> str:
    """The rehearsal's stand-in for a model the job trains: the model its Like repeats."""
    return next(x for x in tj.models if x.name == name).like.model


def _model(ctx: Ctx, tj: Trunk, name: str) -> str:
    """The model whose files a check reads: NAME, or its stand-in when rehearsing a model the job trains or makes from
    a gate (Trunk.made: made first in a run; a plan names it as the run will) or a pending model not finished yet
    (Trunk.pending)."""
    return PD.trunk_standin(ctx, tj, name) or (ctx.mode == "rehearse" and TG.made_standin(tj, name)) or \
        TA.standin(ctx, tj, name) or (
        standin(tj, name) if ctx.mode == "rehearse" and name in _trained(tj) else name)


def _meta(ctx: Ctx, name: str) -> dict[str, Any] | None:
    m = OD.ModelMeta.read_if(ctx.models() / name / "meta.json")
    return m.as_dict() if m is not None else None


def _tmp(st: _State) -> Path:
    st.tmp = st.tmp or Path(tempfile.mkdtemp(prefix="trunk_"))
    return st.tmp


def _out(ctx: Ctx, st: _State, rel: str) -> str:
    """Where a step writes REL: itself in a run (and a plan), a file in the temporary directory in a rehearsal."""
    return rel if ctx.mode != "rehearse" else (_tmp(st) / Path(rel).name).as_posix()


run_name = TC.run_name    # <run_prefix><tag>-<model>, or the set's own name (ReadSet.name)


def _env_tokens(line: str) -> tuple[dict[str, str], tuple[str, ...]]:
    """A RECIPE_*_ENV value as `env` reads it: {VAR: value} and the -u VARs."""
    import shlex
    env, unset = split_env(shlex.split(line))
    return env, tuple(unset)


def check_recipe(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """One training env for every model (the stated periods' must agree, and hold the stated tokens); each set's read
    env, its control the recipe's MODEL (or the spec says why not), the values the spec expects, the LM file and the
    gold parse (the sparse re-detection is behaviour since I-338: face_infer stops on plain boxes)."""
    import shlex
    ctx.head("the recipe: one training env, the read env per set")
    rec = ctx.recipe()
    line = None
    for p in tj.train_periods:
        try:
            lines = RP.env_lines(rec, p, "train")
        except KeyError as e:
            ctx.stop(f"recipe.py env {p} train: {e}")
            continue
        v = next(ln for ln in lines if ln.startswith("RECIPE_TRAIN_ENV=")).split("=", 1)[1]
        v = shlex.split(v)[0] if v else ""
        if line is not None and v != line:
            ctx.stop(f"the training recipe differs between periods ({p}): rewrite the job")
        line = v if line is None else line
    line = line or ""
    for k in tj.train_holds:
        ctx.check(f" {k} " in f" {line} ", f"the training recipe no longer holds {k}: rewrite the job")
    st.train_env, st.train_unset = _env_tokens(line)
    ctx.say(f"training env (every model): {line}")
    for s in tj.sets:
        try:
            vals = CU.env_values(rec, s.period, s.code)
        except KeyError as e:
            ctx.stop(f"{s.code}: {e}")
            continue
        c = tj.controls[s.period]
        if vals.get("RECIPE_MODEL") != f"data/models/{c.model}" and not c.why:
            ctx.stop(f"{s.code}: the model of record is {vals.get('RECIPE_MODEL') or 'unset'}, not the control "
                     f"{c.model}: rewrite the job's controls (or state why the control is another)")
        if s.period not in tj.read_expect_skip:
            for k, want in tj.read_expect.items():
                ctx.check(vals.get(k) == want, f"{s.code}: {k} {vals.get(k)}, the spec was written for {want}")
        ctx.check(vals.get("RECIPE_GOLD_PARSE") in (tj.gold_parse, A.GOLD_PARSE),
                  f"{s.code}: GOLD_PARSE {vals.get('RECIPE_GOLD_PARSE')}")
        lm = vals.get("LM_PATH")
        ctx.check(bool(lm) and ctx.path(lm).is_file(), f"{s.code}: LM {lm} missing") and (
            s.ctl_trained or TC.apart_unlisted(ctx, s.code, [ctx.models() / m for m in PD.lineage_models(
                ctx, tj, (c.model,), lambda n: _model(ctx, tj, n))], str(ctx.path(str(lm)))))
        st.read_env[s.tag] = _env_tokens(vals.get("RECIPE_READ_ENV", ""))
        ctx.say(f"{s.tag} ({s.code}): read env {vals.get('RECIPE_READ_ENV')}; control {c.model}"
                + (f" (not the recipe's MODEL {vals.get('RECIPE_MODEL')}: {c.why})" if c.why else ""))
    GP.holds(ctx, tj.gold_parse, list(dict.fromkeys(s.code for s in tj.sets)), "the job")   # I-400
    for f in tj.requires:
        ctx.check(ctx.path(f).exists(), f"{f} missing")
    for c in tj.checks:
        why = c.fn(ctx)
        ctx.check(why is None, f"{c.why}: {why}")
        if why is None:
            ctx.say(f"ok: {c.why}")


def _record(ctx: Ctx, m: Model, train_keys: set[str]) -> _Plan | None:
    """M's command from its Like record and its changes; the record checked against Like's expectations."""
    lk = m.like
    meta = _meta(ctx, lk.model)
    if meta is None:
        ctx.stop(f"{lk.model} (the record {m.name} repeats) is not finished")
        return None
    rc = meta.get("recipe") or {}
    argv, env = rc.get("argv") or [], dict(rc.get("env") or {})
    if rc.get("script") != "train_face.py" or len(argv) != 5 or argv[3] != "-":
        ctx.stop(f"{lk.model}: recorded command {argv} is not train_face DATA OUT EPOCHS - INIT")
        return None
    bad = []
    if lk.epochs is not None and argv[2] != str(lk.epochs):
        bad.append(f"epochs {argv[2]}, not {lk.epochs}")
    init = f"data/models/{lk.init}"
    if argv[4] != init or (meta.get("lineage") or {}).get("face_init") != init:
        bad.append(f"init {argv[4]} (lineage {(meta.get('lineage') or {}).get('face_init')}), not {init}")
    for k, want in lk.env.items():
        got = env.get(k)
        if isinstance(want, Rec):
            ref = ((_meta(ctx, want.model) or {}).get("recipe") or {}).get("env") or {}
            ok = got is not None and got == ref.get(k)
            shown = f"{want.model}'s {ref.get(k)}"
        else:
            ok = got is not None if want == ANY else got == want
            shown = want
        if not ok:
            bad.append(f"{k}={got}, not {shown}")
    retired = {f: FF.accepted(f) for b in FF.BEHAVIOURS.values() for f in b.retired_flags()}
    bad.extend(f"{k}={env[k]}: trained with a retired flag off (a legacy record)" for k in set(env) & set(retired)
               if env[k] not in retired[k])
    if lk.only:
        other = sorted(set(env) - set(lk.env) - set(retired))
        if other:
            bad.append(f"trained with more settings than the job repeats: {other}")
    if bad:
        ctx.stop(f"{lk.model}'s record is not the one {m.name} was written to repeat: {'; '.join(bad)}")
        return None
    job = {k: v for k, v in env.items() if k not in train_keys and k not in retired}
    data, epochs = argv[0].split(","), int(argv[2])
    for c in m.changes:
        if c.var == "data":
            data = c.value.split(",")
        elif c.var == "epochs":
            epochs = int(c.value)
        else:
            job[c.var] = c.value
    return _Plan(data, epochs, job)


def check_models(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """Every model used but not trained here is finished; each model to train is new, finished (resumed) or FAILED
    (stops); each command resolved from its record; its data dirs and EXCLUDE_PIDS file exist."""
    ctx.head("the models: used, and to train")
    trained = _trained(tj)
    used = {m.init for m in tj.models if m.init} | {m.like.model for m in tj.models}
    used |= {c.model for c in tj.controls.values()}
    used |= {x for s in tj.sets for x in s.models} | {g.control for m in tj.models for g in TG.rules(m.gate)
                                                      if not g.control_unfinished}   # I-403: checked below
    used |= {o for m in tj.models for o, _ in m.diffs} | {m.split_as for m in tj.models if m.split_as}
    used |= {m.curve_vs for m in tj.models if m.curve_vs}
    for name in sorted(used - trained - TG.unmade(ctx, tj) - TA.unmade(ctx, tj) - PD.trunk_skipped(ctx, tj, lambda n: _model(ctx, tj, n))):
        st_, msg = S.model_done_mod().status(ctx.models() / _model(ctx, tj, name))
        ctx.check(st_ == 0, f"{name} not finished: {msg}")
    TG.unfinished_controls(ctx, [TG.rules(m.gate) for m in tj.models], trained, state_ep)
    for m in tj.models:
        s = S.model_state(ctx, m.name)
        ctx.say(f"{m.name}: " + {0: "exists: finished (kept, not retrained)", 1: "to train", 2: "FAILED"}[s]
                + (" (state.pt: a run resumes it)" if s == 1 and (ctx.models() / m.name / "state.pt").is_file() else ""))
        if s == 2:
            ctx.stop(S.model_done_mod().status(ctx.models() / m.name)[1])
    keys = set(st.train_env) | set(st.train_unset)
    for m in tj.models:
        p = _record(ctx, m, keys)
        if p is None:
            continue
        st.plans[m.name] = p
        for d in p.data:
            ctx.check((ctx.path(d) / "index.jsonl").is_file(), f"{m.name}: {d}/index.jsonl missing")
        TC.exclude_file(ctx, m.name, p.env)      # its EXCLUDE_PIDS file exists (a branch's new list: a stand-in)
        # the curve_vs line is the registry's comparison of kind curve_vs (cuneiform.registry.model_state.CURVE_VS: keep its form)
        ctx.say(f"{m.name}: from {m.init}, {p.epochs} epochs on {','.join(p.data)}; "
                + " ".join(f"{k}={v}" for k, v in p.env.items())
                + (f"\n{m.name}: compared with {m.curve_vs} (curve_vs: its val SER per epoch is printed beside "
                   f"{m.curve_vs}'s after training)" if m.curve_vs else ""))
        for c in m.changes:
            ctx.say(f"  change against {m.like.model}: {c.var}={c.value}: {c.reason}")


def preflight_inputs(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """The read inputs: each set's source run and input env from the shared inputs spec (cuneiform.jobs.setinputs);
    a rehearsal runs its checks now (nothing built), as pairjob's pj_inputs did."""
    if not tj.sets:
        return
    ctx.head(f"the read inputs ({tj.inputs})")
    try:
        ins = {x.tag: x for x in SI.load(S.LIB_ROOT / tj.inputs)}
    except ValueError as e:
        ctx.stop(str(e))
        return
    for s in tj.sets:
        x = ins.get(s.tag)
        if x is None or x.code != s.code:
            ctx.stop(f"{tj.inputs} reads {x.code if x else 'nothing'} as {s.tag}, the job {s.code}")
            continue
        try:
            row = SI.lines(ctx, (x,))[0].split("\t")
        except (KeyError, ValueError) as e:
            ctx.stop(f"{s.tag}: {e}")
            continue
        st.src[s.tag] = row[2]
        st.inputs[s.tag] = dict(t.split("=", 1) for t in row[3].split()) if row[3] else {}
        ctx.say(f"{s.tag}: source {row[2]}; inputs {row[3]}")
    if ctx.mode == "rehearse":
        rc, _ = ctx.run(_setinputs_argv(ctx, tj, _out(ctx, st, f"logs/{ctx.job}-inputs.tsv")) + ["--rehearse"],
                        check=False, what="setinputs --rehearse")
        if rc:
            ctx.stop(f"the read inputs ({tj.inputs}) would stop the job (above)")


def _setinputs_argv(ctx: Ctx, tj: Trunk, out: str) -> list[str]:
    spec = tj.inputs if ctx.root == S.LIB_ROOT else (S.LIB_ROOT / tj.inputs).as_posix()
    return ["-m", "cuneiform.jobs.setinputs", spec, "--job", ctx.job, "--env-out", out, "--sets",
            ",".join(s.tag for s in tj.sets)]


def lineage_plans(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """Each model with a lineage_plan against its EXCLUDE_PIDS, with the named exceptions (cuneiform.jobs.lineageplan);
    a later stage under the versions its first stage was judged under, today's additions reported apart (I-404)."""
    g = st.judged[0] if st.judged else None
    cont = frozenset({tj.after.model} if tj.after else ())
    st.lineage_apart = LP.check(ctx, tj.models, st.plans, lambda rel: _out(ctx, st, rel),
                                later=(g, cont) if g is not None and tj.after else None)


# the library's own package first (sys.argv[4] is its batch_memory.py): from a worktree rehearsing against --checkout,
# the checkout's package lacks what the library's batch_memory imports (cuneiform.paths.code_state, 2026-12-02)
SPLIT_CODE = """import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[4]).resolve().parents[2] / "src"))
from cuneiform import ondisk as OD
dirs, env, ref, bm, scope = sys.argv[1].split(","), json.loads(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
sp = importlib.util.spec_from_file_location("batch_memory", bm)
B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
d = B.training_rows([Path(x) for x in dirs], env)
vp = set(d["val_pids"])     # the val split (meta.json val_pids), never "va": under VAL_FROM that is the selection set
meta = OD.ModelMeta.read(f"data/models/{ref}/meta.json")
want = set(meta.val_pids or sys.exit(f"{ref}: no val_pids"))
if scope == "periods":      # I-404: the periods the reference holds, their val tablets and faces exactly
    per = meta.as_dict().get("periods") or sys.exit(f"{ref}: no periods (not a PERIODS model)")
    val = [r for r in d["val"] if r.get("period") in per]
    print(f"{len(vp) - len({r['pid'] for r in val})} val tablets of the periods {ref} lacks (not compared)")
    vp = {r["pid"] for r in val}
    for p, x in per.items():    # meta.json "val_faces": the faces chosen on ("va": the selection set's under VAL_FROM)
        n = sum(r.get("period") == p for r in d["va"])
        if n != x["val_faces"]:
            sys.exit(f"period {p}: {n} faces to choose on predicted, {ref}'s {x['val_faces']}: not its val faces")
elif scope == "data":       # I-404: a fine-tune on part of its reference's data: the reference's split of that part
    have = d["pids"]        # every tablet of the data: one EXCLUDE_FACES or TRAIN_FRAC drops is still compared
    print(f"{len(want - have)} of {ref}'s {len(want)} val tablets are not in this data (not compared)")
    want &= have
if vp != want:
    sys.exit(f"predicted split {len(vp)} tablets, {ref}'s {len(want)} ({len(vp ^ want)} differ)")
print(f"the predicted val split = {ref}'s ({len(want)} tablets{'' if scope == 'all' else ', ' + scope}; "
      f"{len(d['tr'])} training faces)")
"""


def splits(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """Each model's val split predicted (train_face's own rows and split_for, as batch_memory.training_rows takes
    them) equal to split_as's, so a comparison of their curves is like with like."""
    for m in tj.models:
        if not m.split_as or m.name not in st.plans:
            continue
        ref = _model(ctx, tj, m.split_as)
        if ctx.mode == "run" and m.split_as in _trained(tj) and S.model_state(ctx, m.split_as) != 0:
            ctx.say(f"{m.name}: its val split is checked after training ({m.split_as} trains first in this job)")
            continue
        if ctx.mode == "rehearse" and ref != m.split_as:
            ctx.standin(f"{m.name}'s split checked against {ref}'s (the stand-in for {m.split_as})")
        p = st.plans[m.name]
        ctx.head(f"{m.name}: its val split, predicted")
        # in the env the model trains with: its split flags, and SAME_OBJECT for frozen_ids (VAL_FROM; I-445)
        rc, _ = ctx.run(["-c", SPLIT_CODE, ",".join(p.data), json.dumps({**st.train_env, **p.env}), ref,
                         (S.LIB_ROOT / "scripts/recog/batch_memory.py").as_posix(), m.split_scope],
                        {**st.train_env, **p.env}, st.train_unset, capture=True, check=False, what=f"split {m.name}")
        if rc:              # against a stand-in's split (a model this job trains, I-404) the difference is the stand-in's
            (ctx.standin if ref != m.split_as else ctx.stop)(f"{m.name}: its val split would not be {ref}'s (above)")


def replays(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """batch_memory.py replays a model's batches on the CPU (its command and env): the predicted peak under the
    spec's limit, the predicted host memory under the machine's budget for a GPU job (cuneiform.hostmem); with
    same_batches_as, every epoch's largest batch that model's logged one (the same batches)."""
    for m in tj.models:
        if not m.replay or m.name not in st.plans:
            continue
        p = st.plans[m.name]
        ctx.head(f"{m.name}: memory replay")
        if ctx.mode == "rehearse" and not ctx.slow:
            ctx.say("memory replay: skipped (--quick)")
            continue
        js = _out(ctx, st, m.replay.json.format(job=ctx.job))
        rc, _ = ctx.run(["scripts/recog/batch_memory.py", ",".join(p.data), "data/models/_replay", str(p.epochs), "-",
                         *[f"data/models/{m.init if m.init not in _trained(tj) else _model(ctx, tj, m.init)}"
                           ][:bool(m.init)],
                         "--json", js], {**st.train_env, **p.env}, st.train_unset,
                        log=ctx.path(js[:-5] + ".log"), check=False, what="batch_memory")
        if rc is None:
            continue
        if rc or not ctx.path(js).is_file():
            ctx.stop(f"batch_memory.py failed on {m.name}'s batches: {js[:-5]}.log")
            continue
        j = json.loads(ctx.path(js).read_text(encoding="utf-8"))
        if m.replay.same_batches_as:
            g = (_meta(ctx, m.replay.same_batches_as) or {}).get("gpu_memory", {}).get("epochs") or {}
            for e in j["epochs"]:
                pb = (g.get(str(e["epoch"])) or {}).get("peak_batch") or {}
                if (pb.get("step"), pb.get("cells")) != (e["step"], e["cells"]):
                    ctx.stop(f"epoch {e['epoch']}: the replay's largest batch is step {e['step']} ({e['cells']} "
                             f"cells), {m.replay.same_batches_as}'s logged one step {pb.get('step')} "
                             f"({pb.get('cells')}): not its batches and jitter")
                    break
        top = TG.replay_peak(ctx, m, _chain(m.gate), TG.plan_drawn(ctx, m.name, j))  # I-403 / I-268
        ctx.say(f"{m.name} replay: {j.get('nb')} steps an epoch; predicted peak {top['gb']} GB (epoch {top['epoch']} "
                f"step {top['step']}); limit {m.replay.peak_gb} GB")
        ctx.check(top["gb"] <= m.replay.peak_gb, f"{m.name}: predicted peak {top['gb']} GB passes {m.replay.peak_gb}")
        hok, hline = HM.replay_check(j)           # the host-memory estimate (I-081 profile): refused above the budget
        ctx.say(f"{m.name} replay: {hline}")
        ctx.check(hok, f"{m.name}: {hline}")


def gpu_starts(ctx: Ctx, tj: Trunk, st: _State) -> None:
    """The first GPU step: the preflight ends here; a run builds the read inputs (setinputs: each only when missing,
    then every set checked by face_infer) and checks its env file against what the job computed."""
    if ctx.preflight_only:
        raise _Preflight()
    if not tj.sets:
        return
    ctx.head("the read inputs, built where missing and checked by face_infer (before any training)")
    if ctx.mode == "rehearse":
        ctx.say("(rehearsal: checked above with setinputs --rehearse)")
        TSR.early_reads(ctx, tj, st, run_name, FACE_INFER)
        return
    out = f"logs/{ctx.job}-inputs.tsv"
    rc, _ = ctx.run(_setinputs_argv(ctx, tj, out), check=False, what="setinputs")
    if rc is None:
        return
    if rc:
        ctx.stop(f"the read inputs ({tj.inputs}): exit {rc} (above)")
    for ln in ctx.path(out).read_text(encoding="utf-8").splitlines():
        tag, _code, src, env = (ln.split("\t") + [""])[:4]
        got = dict(t.split("=", 1) for t in env.split()) if env else {}
        ctx.check(src == st.src.get(tag) and got == st.inputs.get(tag),
                  f"{tag}: setinputs wrote source {src} inputs {env}, the job computed {st.src.get(tag)} "
                  f"{st.inputs.get(tag)}")
    TSR.early_reads(ctx, tj, st, run_name, FACE_INFER)


# ---- training --------------------------------------------------------------------------------------------------------
STATE_EP = """import sys
from pathlib import Path
from cuneiform import ondisk as OD
d = Path(sys.argv[1])
if (d / "meta.json").is_file():
    m = OD.ModelMeta.read(d / "meta.json")
    print(m.epochs() if m.epoch_ser is not None else sys.exit(f"{d}/meta.json: no epoch_ser"))
elif (d / "state.pt").is_file():
    import torch
    print(torch.load(d / "state.pt", map_location="cpu", weights_only=False)["ep"])
else:
    print(0)
"""


def state_ep(ctx: Ctx, name: str) -> int:
    """The epochs NAME holds: a finished model's count, a stopped run's state.pt epoch (in a child process: torch),
    else 0. In a plan, 0."""
    d = ctx.models() / name
    if ctx.mode == "plan":
        return 0
    meta = _meta(ctx, name)
    if meta is not None:
        return len(meta["epoch_ser"])
    if not (d / "state.pt").is_file():
        return 0
    rc, text = ctx.run(["-c", STATE_EP, f"data/models/{name}"], capture=True, check=False, what=f"state of {name}")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if rc or not lines or not lines[-1].strip().isdigit():
        ctx.stop(f"data/models/{name}/state.pt unreadable")
        return 0
    return int(lines[-1])


def _train_argv(m: Model, p: _Plan) -> list[str]:
    return [TRAIN_FACE, ",".join(p.data), f"data/models/{m.name}", str(p.epochs), "-",
            *[f"data/models/{m.init}"][:bool(m.init)]]          # no face init: fresh heads (I-404)


def gate(ctx: Ctx, st: _State, m: Model) -> tuple[str, Gate]:
    """M's gates in turn: CONTINUE at a gate goes on to the full training (on_pass "train") or ends the job
    (on_pass "end"); STOP with at least `middle` periods ahead goes on to the next gate (`then`); any other STOP ends
    the job. A plan or rehearsal goes through every gate of the chain (each branch's commands; a stand-in's answer is
    no result). Returns (CONTINUE | STOP, the deciding gate)."""
    g = m.gate
    assert g is not None, f"{m.name}: gate() is called for a model with a gate"
    while True:
        v = one_gate(ctx, st, m, g)
        if ctx.mode != "run" and g.then is not None:
            ctx.say(f"({ctx.mode}: the middle outcome's gate at epoch {g.then.at} too)")
            g = g.then
            continue
        if v == "CONTINUE":
            return v, g
        if g.then is not None and TG.middle(st.gate[-1], g):     # its own count; a second rule must have passed
            ctx.say(f"gate at epoch {g.at}: {st.gate[-1]['ahead']} period(s) ahead (>= {g.middle}, < {g.need}): on to "
                    f"the gate at epoch {g.then.at}")
            g = g.then
            continue
        return v, g


def one_gate(ctx: Ctx, st: _State, m: Model, g: Gate) -> str:
    """Train M to the gate epoch (STOP_AFTER; a killed run resumes from state.pt), then epoch_gate.py: CONTINUE or
    STOP. A rehearsal runs the gate on its control against itself (a stand-in: the rule is exercised, its answer is
    no result) and goes on."""
    p = st.plans[m.name]
    ctx.head(f"{m.name}: to the gate at epoch {g.at}")
    log = ctx.path(f"logs/train_{m.name}.log")
    env = {**st.train_env, **p.env, "STOP_AFTER": str(g.at)}
    for _ in range(g.tries):
        if state_ep(ctx, m.name) >= g.at:
            break
        TC.train_attempt(ctx, m.name, (_train_argv(m, p), env, st.train_unset), log,   # an out-of-memory stops
                         f"data/models/{m.name} (training to epoch {g.at}, GPU)")
        if ctx.mode != "run":
            break
    if ctx.mode == "run":
        if state_ep(ctx, m.name) < g.at:
            ctx.stop(f"{m.name} did not reach epoch {g.at} ({log.relative_to(ctx.root).as_posix()})")
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        for ln in [ln for ln in text.splitlines() if re.search(r"encoder |heads from|SHA-256", ln)][:5]:
            ctx.say(f"  {ln}")
        sps = [float(x) for x in re.findall(r" ([\d.]+) s/step", text)]
        if sps:
            ctx.say(f"measured {statistics.median(sps):.3f} s/step (median of {len(sps)} progress lines): the rest "
                    f"of {m.name}, {p.epochs - g.at} epochs, at that rate (printed; the rule alone decides)")
    return TG.run_rules(ctx, g, m, TG.GateIO(lambda rel: _out(ctx, st, rel), st.gate, state_ep))   # (and its also)


def checkpoint(ctx: Ctx, name: str) -> dict[str, Any] | None:
    """The checkpoint a gate leaves (data/models/NAME/state.pt): its epoch and SHA-256, which the next stage checks
    (Trunk.after). A run only; a missing state.pt stops."""
    f = ctx.models() / name / "state.pt"
    if not f.is_file():
        ctx.stop(f"data/models/{name}/state.pt missing: the gate left no checkpoint for the next stage to resume")
        return None
    return {"model": name, "file": f"data/models/{name}/state.pt", "epoch": state_ep(ctx, name), "sha256": TG.sha256(f)}


def end_at_gate(ctx: Ctx, tj: Trunk, path: str, st: _State, m: Model, g: Gate, v: str) -> Decision | None:
    """The job ends at gate G: STOP (behind the rule), or CONTINUE with on_pass "end" (CONTINUE-RECOMMENDED: the lead
    reviews it and queues the next stage). The verdict file records every gate's numbers and the checkpoint (state.pt's
    epoch and SHA-256) the next stage must resume."""
    js = g.json.format(job=ctx.job)
    r = st.gate[-1] if st.gate else None
    nums = (f"{r['ahead']} of {len(r['periods'])} periods ahead of {g.control} over epochs "
            f"{','.join(map(str, r['epochs']))} (need {g.need}): {_gate_numbers(r)}") if r else "(no gate numbers)"
    if ctx.mode == "rehearse" and r:
        v = r["verdict"]                    # the stand-in's own answer (one_gate goes on through the chain whatever)
    ck = checkpoint(ctx, m.name) if ctx.mode == "run" else None
    keep = f"data/models/{m.name}/state.pt kept" + (f" at epoch {ck['epoch']} (SHA-256 {ck['sha256'][:12]})"
                                                    if ck else "")
    short, line = TG.words(g, v, js, nums, keep)      # the gate's own words (I-403), or CONTINUE-RECOMMENDED / STOPPED
    d = Decision(short, line, {"gate": st.gate, "checkpoint": ck})
    if ctx.mode == "plan":
        return None
    if ctx.mode == "rehearse":
        ctx.say(f"REHEARSAL (stand-ins: this tests the pipeline, it is no result): VERDICT {tj.title}: {line}")
        return d
    ctx.say(f"VERDICT {tj.title}: {line}")
    write_verdict(ctx, tj, path, d, line, 0, st, checkpoint=ck)
    return d


def previous_stage(ctx: Ctx, tj: Trunk) -> None:
    """Trunk.after: the previous stage's verdict file exists and holds the stated verdict, and the model's checkpoint
    is the one it recorded (state.pt at its epoch with its SHA-256), or this job's own continuation of that checkpoint
    (a killed run of this job rerun: logs/<job>.resumed-from.json, written when the check first passed). Anything
    else stops: no stage starts from a verdict, a model or a checkpoint other than the one stated. A plan lists it.
    The verdict is found where the archive keeps it (ctx.path: logs/, else logs/archive/<yyyy-mm>/; I-404)."""
    a = tj.after
    if a is None:
        return
    from cuneiform.paths import job_key as JK
    f = JK.job_verdict(a.job, lambda rel: ctx.path(rel).is_file(), ctx.root)    # its key's, else its name's (I-618)
    ctx.head(f"the previous stage: {a.job} ({f})")
    if ctx.mode == "plan":
        ctx.say(f"(plan: a run first checks that {f} says {a.verdict} and that data/models/{a.model}/state.pt is the "
                "checkpoint it recorded)")
        return
    p = ctx.path(f)
    if not p.is_file():
        (ctx.standin if ctx.mode == "rehearse" and not ctx.preflight_only else ctx.stop)(   # I-404: a rehearsal
            #                                         of a later stage before it ran (the preflight still stops)
            f"{f} missing: the previous stage ({a.job}) has not ended with its verdict; this stage starts only "
            f"after it says {a.verdict}")
        return
    try:
        v = OD.JobVerdict.read(p).as_dict()
    except OD.RecordError as e:
        ctx.stop(f"{f}: {e}")
        return
    if v.get("verdict") != a.verdict:
        ctx.stop(f"{f} says {v.get('verdict')!r}, not {a.verdict}: this stage does not start (resuming after another "
                 "verdict is the lead's decision, written into the spec with its reason)")
        return
    ck = v.get("checkpoint") or {}
    if ck.get("model") != a.model or not isinstance(ck.get("epoch"), int) or not ck.get("sha256"):
        ctx.stop(f"{f} records no checkpoint of {a.model} (model, epoch, SHA-256): {ck}")
        return
    own = ctx.path(f"logs/{ctx.job}.resumed-from.json")
    sf = ctx.models() / a.model / "state.pt"
    ep = state_ep(ctx, a.model)
    if ep == ck["epoch"]:
        if not sf.is_file():
            ctx.stop(f"data/models/{a.model}/state.pt missing: {a.job} left it at epoch {ck['epoch']}")
            return
        sha = TG.sha256(sf)
        if sha != ck["sha256"]:
            ctx.stop(f"data/models/{a.model}/state.pt (epoch {ep}) has SHA-256 {sha[:12]}, not the {ck['sha256'][:12]} "
                     f"{a.job} recorded: not the checkpoint the previous stage left")
            return
        ctx.say(f"ok: {a.job} says {a.verdict}; data/models/{a.model}/state.pt is the checkpoint it recorded (epoch "
                f"{ep}, SHA-256 {sha[:12]})")
        if ctx.mode == "run":
            own.parent.mkdir(parents=True, exist_ok=True)
            ODF.ResumedFrom.write(own, {"job": ctx.job, "after": a.job, "verdict": a.verdict, "checkpoint": ck,
                                        "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    elif ep > ck["epoch"]:
        rec = rf.as_dict() if (rf := ODF.ResumedFrom.read_if(own)) else {}
        if rec.get("checkpoint") != ck or rec.get("after") != a.job:
            ctx.stop(f"data/models/{a.model} is at epoch {ep}, past the epoch {ck['epoch']} {a.job} left it at, and "
                     f"logs/{ctx.job}.resumed-from.json does not record this job resuming that checkpoint: not the "
                     "previous stage's model")
            return
        ctx.say(f"ok: {a.job} says {a.verdict}; data/models/{a.model} at epoch {ep} is this job's own continuation of "
                f"its checkpoint (epoch {ck['epoch']}, SHA-256 {ck['sha256'][:12]}; logs/{ctx.job}.resumed-from.json)")
    else:
        ctx.stop(f"data/models/{a.model} is at epoch {ep}, not the epoch {ck['epoch']} {a.job} recorded")


def train(ctx: Ctx, tj: Trunk, st: _State, m: Model) -> None:
    """Train M (a finished model is kept, a killed run resumed by train_face, a FAILED one stops), then check its
    record: the job's env exactly, its init and dirs, its epochs, its kept SER; its split, curve and encoder."""
    p = st.plans[m.name]
    ctx.head(f"train {m.name}")
    log = ctx.path(f"logs/train_{m.name}.log")
    for _ in range(m.tries):
        if ctx.mode == "run" and S.model_state(ctx, m.name) == 0:
            break
        if ctx.mode == "run" and S.model_state(ctx, m.name) == 2:
            ctx.stop(S.model_done_mod().status(ctx.models() / m.name)[1])
        TC.train_attempt(ctx, m.name, (_train_argv(m, p), {**st.train_env, **p.env}, st.train_unset), log,
                         f"data/models/{m.name} (training, GPU)")
        if ctx.mode != "run":
            break
    if ctx.mode == "plan":
        return
    name = _model(ctx, tj, m.name)
    if ctx.mode == "run" and S.model_state(ctx, name) != 0:
        ctx.stop(f"{m.name} not trained ({log.relative_to(ctx.root).as_posix()})")
    if ctx.mode == "rehearse":
        ctx.say(f"stand-in for {m.name}: {name}")
    meta = _meta(ctx, name) or {}
    flag = ctx.standin if ctx.mode == "rehearse" else ctx.stop
    why = TC.env_problem(name, meta, {**st.train_env, **p.env})
    if why:
        flag(why)
    lin = meta.get("lineage") or {}
    if (lin.get("face_init") != (f"data/models/{m.init}" if m.init else None)
            or [x["dir"] for x in lin.get("data") or []] != p.data):
        flag(f"{name}: init {lin.get('face_init')} data {[x['dir'] for x in lin.get('data') or []]}, not "
             f"{m.init} {p.data}")
    if len(meta.get("epoch_ser") or {}) != p.epochs or meta.get("kept_epoch") != p.epochs:
        flag(f"{name}: {len(meta.get('epoch_ser') or {})} epochs recorded, kept {meta.get('kept_epoch')}: expected "
             f"{p.epochs}, the last")
    ser = meta.get("kept_ser")
    ctx.check(ser is not None and ser < tj.rule6.max_ser, f"{name}: kept val SER {ser}: it did not learn (rule 6: "
                                                          "open the log first)")
    if "ENCODER" in p.env and (meta.get("encoder") or {}).get("name") != p.env["ENCODER"]:
        flag(f"{name}: encoder {meta.get('encoder')}, not {p.env['ENCODER']}")
    if m.split_as:
        (ctx.say if (sa := TG.split_after(m, name, meta, _meta(ctx, _model(ctx, tj, m.split_as)) or {}))[0]
         else flag)(sa[1])
    if meta.get("period_ser"):
        pb = {int(e): v for e, v in meta["period_ser"].items()}
        pa = {int(e): v for e, v in ((_meta(ctx, m.curve_vs) or {}).get("period_ser") or {}).items()} \
            if m.curve_vs else {}
        for e in sorted(pb):
            ctx.say(f"  epoch {e:>2}: " + " ".join(
                f"{q} {v:.3f}" + (f" ({m.curve_vs} {pa[e][q]:.3f}, {pa[e][q] - v:+.3f})" if q in pa.get(e, {}) else "")
                for q, v in pb[e].items()))
        last = pb[max(pb)]
        ctx.check(all(v < tj.rule6.max_ser for v in last.values()), f"{name}: final val SER {last}: a period did "
                                                                     "not learn (rule 6)")
    ctx.say(f"{name}: from {m.init}, {p.epochs} epochs, kept val SER {ser}")


def guard(ctx: Ctx, tj: Trunk, name: str, st: _State | None = None) -> None:
    """The lineage guard on every guarded frozen set (released sets: the tablets still held out) but the accepted; a
    later stage under the versions its first stage was judged under, today's refusals alone reported apart
    (trunkstage.guard)."""
    TS.guard(ctx, tj, st, name, _model(ctx, tj, name))


def reg_diff(ctx: Ctx, tj: Trunk, a: str, b: str, allow: str) -> None:
    """reg.py diff A B --allow ALLOW on the models' files (their stand-ins outside a run): trunkchecks.reg_diff."""
    TC.reg_diff(ctx, (a, b), (_model(ctx, tj, a), _model(ctx, tj, b)), allow)


# ---- reads -----------------------------------------------------------------------------------------------------------
def read(ctx: Ctx, tj: Trunk, st: _State, s: ReadSet, model: str) -> str:
    """One read: face_infer with the set's recipe env, its inputs and RESUME=1 (a finished read is kept by face_infer),
    then scored under the job's gold parse; the wrong-tablet control started beside the next reads. Returns the run
    whose numbers are used (the set's read of record when rehearsing)."""
    run = run_name(tj, s.tag, model)
    ctx.head(f"read {run}")
    env, unset = st.read_env.get(s.tag, ({}, ()))
    env = {**env, **st.inputs.get(s.tag, {}), "RESUME": "1"}
    ctx.run([*FACE_INFER, f"data/models/{model}", st.src.get(s.tag, "?"), run], env, unset,
            writes=f"runs/{run} (a GPU read)", what=f"face_infer {run}")
    ctx.run(["-c", "import sys; sys.path.insert(0, 'src'); from cuneiform import runs; runs.score_run(sys.argv[1])",
             run], writes=f"runs/{run}/summary.json", what=f"score {run}")
    use = run
    if ctx.mode == "rehearse":
        try:
            use = s.standin or S.record_run(s.code)
        except KeyError as e:
            ctx.stop(str(e))
            return run
        ctx.say(f"stand-in for {run}: {use}")
    if ctx.mode != "plan":
        f = ctx.run_dir(use) / "summary.json"
        if ctx.check(f.is_file(), f"runs/{use}/summary.json missing: not scored"):
            sm = ODF.RunSummary.read(f).as_dict()
            if sm.get("gold_parse") not in (tj.gold_parse, A.GOLD_PARSE):   # the two agree on its sets (preflight)
                (ctx.standin if use != run else ctx.stop)(f"{use}: scored under gold parse {sm.get('gold_parse')}, "
                                                          f"not {tj.gold_parse}")
            g = sm["sign"]
            zero = sorted(q for q, v in g["per_tablet"].items() if v.get("f1", 0) == 0)
            ctx.say(f"{use}: P {g['precision']:.4f} R {g['recall']:.4f} F1 {g['f1']:.4f} ({g['n_tablets']} tablets); "
                    f"tablets at F1 0: {' '.join(zero) or 'none'}")
    wrong_tablet(ctx, st, use)
    st.runs[(s.tag, model)] = use
    return use


def wrong_tablet(ctx: Ctx, st: _State, run: str) -> None:
    """The wrong-tablet control (cuneiform.wrong_tablet, two workers): in a run in the background, two at a time, beside
    the next reads; in a rehearsal once per stand-in run (unless --quick)."""
    argv = [*MISMATCH, run, "--workers", "2"]
    if ctx.mode == "rehearse":
        if not ctx.slow or run in st.wrong:
            ctx.say(f"wrong-tablet control of {run}: " + ("skipped (--quick)" if not ctx.slow else "as above"))
            return
        rc, text = ctx.run(argv, capture=True, check=False, what=f"mismatch_control {run}")
        _wrong(ctx, st, run, text, rc)
        return
    while ctx.mode == "run" and sum(p.poll() is None for _r, p in st.mm) >= 2:
        time.sleep(5)
    proc = ctx.spawn(argv, ctx.path(f"logs/{ctx.job}-mismatch-{run}.txt"), what=f"mismatch_control {run}")
    st.mm.append((run, proc))


def _wrong(ctx: Ctx, st: _State, run: str, text: str, rc: int | None) -> None:
    """(matched F1, mismatched F1) at conf >= 0 from the control's output: the line found by its pattern anywhere
    (its first line is the stderr count line, so pairjob's pj_rule6, which read the first line, failed)."""
    m = S.WRONG_TABLET.search(text or "")
    if rc or m is None:
        ctx.stop(f"the wrong-tablet control of {run} failed or printed no conf>=0.0 line (exit {rc})")
        return
    st.wrong[run] = (float(m.group(3)), float(m.group(7)))
    ctx.say(f"wrong-tablet control of {run}: matched F1 {st.wrong[run][0]:.3f}, mismatched {st.wrong[run][1]:.3f}")


def wrong_tablet_wait(ctx: Ctx, st: _State) -> None:
    if ctx.mode != "run":
        return
    ctx.head("the wrong-tablet controls")
    for run, proc in st.mm:
        rc = proc.wait()
        f = ctx.path(f"logs/{ctx.job}-mismatch-{run}.txt")
        _wrong(ctx, st, run, f.read_text(encoding="utf-8", errors="replace") if f.is_file() else "", rc)


def control_check(ctx: Ctx, tj: Trunk, s: ReadSet, run: str) -> None:
    """recipe.py check of the control's read: a RESULT line and no XX line (but MODEL when the control is not the
    recipe's MODEL, with its reason)."""
    c = tj.controls[s.period]
    rc, text = ctx.run(["scripts/docs/recipe.py", "check", run, "--period", s.period, "--set", s.code], capture=True,
                       check=False, what=f"recipe.py check {run}")
    if rc is None and ctx.mode == "plan":
        return
    if not re.search(r"^RESULT: ", text, re.M):
        ctx.stop("recipe.py check of the control read printed no RESULT")
        return
    bad = [ln.strip() for ln in text.splitlines() if ln.startswith("  XX ") and not
           (c.why and ln.startswith("  XX MODEL:"))]
    if bad:
        (ctx.standin if ctx.mode == "rehearse" else ctx.stop)(
            f"the control read of {s.code} is off the recipe: {bad}")


def _cfg(ctx: Ctx, run: str) -> Path:
    return ctx.run_dir(run) / "config.json"


def same_config(ctx: Ctx, tj: Trunk, s: ReadSet) -> None:
    """Every read of the set was made exactly as the control's, the model apart (pj_same_config)."""
    if ctx.mode != "run":
        return
    ctl = run_name(tj, s.tag, tj.controls[s.period].model)
    for m in s.models:
        r = run_name(tj, s.tag, m)
        diff = OD.config_differences(_cfg(ctx, r), _cfg(ctx, ctl), OD.MODEL_AND_STAMP,
                                      raw_accuracy=True)   # F1 pairs: decode_witness is no setting for them
        ctx.check(not diff, f"{r} was read with other settings than {ctl}: {diff}")
    ctx.say(f"{len(s.models)} read(s) of {s.code} made exactly as {ctl} (env, LM, inputs, crop route), the model apart")


# ---- comparisons -----------------------------------------------------------------------------------------------------


def ctl_trained(ctx: Ctx, tj: Trunk, st: _State, s: ReadSet) -> str | None:
    """The file of the tablets set S's control trained on (its lineage trained on, chose a checkpoint on, or holds as
    another record of the same object: pairjob's pj_ctl_trained) (written in a run; a rehearsal writes it to its
    temporary directory, a plan computes it and writes nothing); None when the list is empty (the pairs then take the whole set, as pairjob)."""
    if s.tag in st.ctl_trained:
        return st.ctl_trained[s.tag]
    ctl = tj.controls[s.period].model
    ids = set(S.frozen()[s.code])
    if ctx.mode == "run":
        from .. import predstore as PS          # either prediction layout (I-312: one Parquet per run)
        got = set(PS.pids(ctx.run_dir(run_name(tj, s.tag, ctl))))
        ctx.check(got == ids, f"{run_name(tj, s.tag, ctl)} read {len(got)} tablets, {s.code} has {len(ids)}")
    h = E.lineage_hits(ctx.models() / ctl, ids)
    hit = TS.lineage_ids(h, ids, ("direct", "twins", "near", "selected"))
    hit |= TC.apart_ids(ctx, s.apart, ids, f"{ctl}: its lineage trained on, chose on or holds another record of "
                        f"{len(hit)} of the {len(ids)} tablets of {s.code}") | TC.relatives_apart(
        ctx, ids, [ctx.models() / x for x in PD.lineage_models(
            ctx, tj, (ctl, *(s.models if ctx.mode == "run" else ())), lambda n: _model(ctx, tj, n))],
        run_name(tj, s.tag, ctl))
    if s.arm_lineage:
        hit |= TS.arm_lineage(ctx, _trained(tj), st, s, ids)
    for why in h.get("unknown") or []:
        ctx.say(f"  WARNING: an unknown part of {ctl}'s lineage could hold tablets read ({why}): the list may be "
                "incomplete (said with the result)")
    f = _out(ctx, st, f"logs/{ctx.job}-ctl-trained-{s.tag}.txt")
    if ctx.mode != "plan":
        ctx.path(f).parent.mkdir(parents=True, exist_ok=True)
        ctx.path(f).write_text("".join(f"{i}\n" for i in sorted(hit)), encoding="utf-8")
    st.ctl_trained[s.tag] = f if hit else None
    return st.ctl_trained[s.tag]


def _exclude(ctx: Ctx, tj: Trunk, st: _State, s: ReadSet, ex: str | None) -> str | None:
    return ctl_trained(ctx, tj, st, s) if ex == "ctl_trained" else ex


def compare(ctx: Ctx, tj: Trunk, st: _State) -> None:
    by = {s.tag: s for s in tj.sets}
    for c in tj.compare:
        s = by[c.tag]
        r = {m: st.runs.get((s.tag, m), run_name(tj, s.tag, m)) for m in {tj.controls[s.period].model, *s.models}}
        ex = _exclude(ctx, tj, st, s, c.exclude)
        if isinstance(c, RecordCI):
            ctx.say(f"== {c.tag}: {c.title} (the earlier read {c.record}; SIGMA_SEED {c.sigma}"
                    + (f"; ALLOW_DETR_DIFF=1: {c.detr_why}" if c.detr_why else "") + ")")
            if ctx.mode != "plan" and not ctx.check((ctx.run_dir(c.record) / "summary.json").is_file(),
                                                    f"runs/{c.record}/summary.json missing (RecordCI on {c.tag})"):
                continue
            env = {"SIGMA_SEED": str(c.sigma), **({"ALLOW_DETR_DIFF": "1"} if c.detr_why else {}),
                   **({"EXCLUDE": ex} if ex else {})}
            ctx.run(["scripts/metrics/paired_ci.py", c.record, *[r[a] for a in c.arms]], env,
                    what=f"paired_ci {c.tag} (record)")
            continue
        if isinstance(c, CI):
            ctx.say(f"== {c.tag}: {c.title}")
            env = {"SIGMA_SEED": "0"} if c.spread else {"EQUIV": str(s.delta), "SIGMA_SEED": str(s.sigma)}
            if ex:
                env["EXCLUDE"] = ex
            ctx.run(["scripts/metrics/paired_ci.py", r[c.control], *[r[a] for a in c.arms]], env,
                    what=f"paired_ci {c.tag}")
            continue
        st.pair_json[c.label] = TSR.pair_json(ctx, c, by, TSR.Lookups(         # Pairs (Pairs.only: a stratum) or
            lambda rel: _out(ctx, st, rel), lambda t, m: st.runs.get((t, m), run_name(tj, t, m)),   # a Pooled pair
            lambda t, x: _exclude(ctx, tj, st, by[t], x)))


def rule6(ctx: Ctx, tj: Trunk, st: _State) -> int:
    """Per set (pj_rule6): the control against the set's read of record; each model: |dF1|, its wrong-tablet F1
    against the control's, its tablets at F1 0 that the control reads. Returns the flags."""
    from .. import records as RC
    ctx.head("rule 6")
    recs = RC.records()
    n = 0
    for s in tj.sets:
        ctl = st.runs[(s.tag, tj.controls[s.period].model)]
        cs = ODF.RunSummary.read(ctx.run_dir(ctl) / "summary.json").as_dict()["sign"]
        cw = st.wrong.get(ctl, (None, None))[1]
        rec = recs.get(s.code) or {}
        theirs = None
        if rec.get("run") and (ctx.run_dir(rec["run"]) / "summary.json").is_file():
            theirs = ODF.RunSummary.read(ctx.run_dir(rec["run"]) / "summary.json").as_dict()["sign"]["f1"]
        note, flags = TSR.record_rule(s, cs["f1"], theirs, tj.rule6.record)
        ctx.say(f"{s.code}: control {ctl} F1 {cs['f1']:.4f}; read of record {rec.get('run')}: "
                f"{'n/a' if theirs is None else f'{theirs:.4f}'}{note}")
        for m in s.models:
            r = st.runs[(s.tag, m)]
            sm = ODF.RunSummary.read(ctx.run_dir(r) / "summary.json").as_dict()["sign"]
            w = st.wrong.get(r, (None, None))[1]
            zero = sorted(q for q, v in sm["per_tablet"].items()
                          if v.get("f1", 0) == 0 and cs["per_tablet"].get(q, {}).get("f1", 0) > tj.rule6.zero_ctl)
            notes = ([f"|dF1| {abs(sm['f1'] - cs['f1']):.3f} > {tj.rule6.delta}"]
                     if abs(sm["f1"] - cs["f1"]) > tj.rule6.delta else []) + \
                ([f"wrong-tablet F1 {w:.3f} > the control's {cw:.3f} + {tj.rule6.wrong_tablet}"]
                 if w is not None and cw is not None and w - cw > tj.rule6.wrong_tablet else []) + \
                ([f"F1 0 where the control reads > {tj.rule6.zero_ctl}: {' '.join(zero)}"] if zero else [])
            flags += bool(notes)
            ctx.say(f"  {r}: F1 {sm['f1']:.4f} (control {cs['f1']:.4f}), wrong-tablet "
                    f"{'n/a' if w is None else f'{w:.3f}'} (control {'n/a' if cw is None else f'{cw:.3f}'})"
                    + ("   <- RULE 6: " + "; ".join(notes) if notes else ""))
        ctx.say(f"RULE6 {s.code}: {flags} flag(s)")
        n += flags
    return n


def outcomes(ctx: Ctx, tj: Trunk, st: _State, flags: int) -> Outcomes:
    pairs = {lab: ODD.PairsFile.read(ctx.path(f)).as_dict() for lab, f in st.pair_json.items()}
    f1 = {k: ODF.RunSummary.read(ctx.run_dir(r) / "summary.json").as_dict()["sign"]["f1"]
          for k, r in st.runs.items()}
    names = {m.name for m in tj.models} | {x for s in tj.sets for x in s.models}
    names |= {c.model for c in tj.controls.values()} | {m.curve_vs for m in tj.models if m.curve_vs}
    names |= {m.like.model for m in tj.models} | {m.init for m in tj.models if m.init}
    meta = {n: _meta(ctx, _model(ctx, tj, n)) or {} for n in names}
    return Outcomes(pairs, f1, flags, meta, TP.reads(ctx, st))


def write_verdict(ctx: Ctx, tj: Trunk, path: str, d: Decision, line: str, flags: int, st: _State,
                  checkpoint: dict[str, Any] | None = None) -> Path:
    f = ctx.path(f"logs/{ctx.job}.verdict.json")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.root, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    pairs = {lab: ODD.PairsFile.read(ctx.path(p)).as_dict() for lab, p in st.pair_json.items()}
    out = {"card": tj.card, "job": ctx.job, "spec": path, "title": tj.title, "verdict": d.verdict, "line": line,
           "rule": tj.rule, "tier": tj.tier, "prediction": tj.prediction, "verdicts": d.detail, "rule6_flags": flags,
           "gate": st.gate, "pairs": pairs,
           "models": [[a, b] for c in tj.compare if isinstance(c, Pairs) for a, b in c.pairs],
           "runs": sorted(set(st.runs.values())), "commit": commit, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           **({"checkpoint": checkpoint} if checkpoint else {}),
           **({"after": {"job": tj.after.job, "verdict": tj.after.verdict, "model": tj.after.model}}
              if tj.after else {}),
           **TS.verdict_record(st)}         # I-404: the settings and the lineage-plan versions a later stage reads
    f.parent.mkdir(parents=True, exist_ok=True)
    OD.LibraryVerdict.write(f, out)
    ctx.say(f"verdict written: {f.relative_to(ctx.root).as_posix()}")
    return f


def header(ctx: Ctx, tj: Trunk, path: str) -> None:
    ctx.say(f"job {ctx.job} ({ctx.mode}{', preflight' if ctx.preflight_only else ''}): {tj.card}, {tj.question}")
    ctx.say(f"spec {path}; checkout {ctx.root}")
    ctx.say(f"prediction (stated before the run): {tj.prediction}")
    ctx.say(f"tier {tj.tier} (I-354); the rule: {tj.rule}")
    ctx.say(f"models, in training order: {', '.join(f'{m.name} (from {m.init or "fresh heads"})' for m in tj.models)}")
    if tj.after:
        ctx.say(f"starts only after {tj.after.job} says {tj.after.verdict}, from the checkpoint of {tj.after.model} it "
                "recorded")
    if ends_at_gate(tj):
        ctx.say("ends at its gate whatever it says (STOP, or CONTINUE-RECOMMENDED: the lead queues the next stage)")
    ctx.say("reads: " + "; ".join(f"{s.tag} {s.code}: {tj.controls[s.period].model} then {', '.join(s.models)}"
                                   for s in tj.sets) + PD.trunk_note(tj))


def run(tj: Trunk, ctx: Ctx, path: str = "") -> Decision | None:
    header(ctx, tj, path)
    st = _State()
    try:
        return _run(tj, ctx, path, st)
    finally:
        if st.tmp is not None and st.tmp.name.startswith("trunk_"):
            shutil.rmtree(st.tmp, ignore_errors=True)     # mkdtemp's own directory, nothing else


def _run(tj: Trunk, ctx: Ctx, path: str, st: _State) -> Decision | None:
    previous_stage(ctx, tj)
    st.prev = TS.read_verdict(ctx, tj.after)
    check_recipe(ctx, tj, st)
    TG.make(ctx, tj, lambda: _tmp(st))         # models made from a gate's checkpoint, before any check reads them
    TA.make(ctx, tj, lambda: _tmp(st))         # models averaged from a finished run's kept epochs (I-462)
    check_models(ctx, tj, st)
    TS.stage_checks(ctx, tj, st, _train_argv)
    TC.check_words(ctx, tj)
    TC.power_report(ctx, tj, Pairs)
    preflight_inputs(ctx, tj, st)
    lineage_plans(ctx, tj, st)
    splits(ctx, tj, st)
    replays(ctx, tj, st)
    gpu_starts(ctx, tj, st)
    TP.run(ctx, tj)
    for a, b, allow in tj.read_diffs:
        reg_diff(ctx, tj, a, b, allow)
    for m in tj.models:
        if m.name not in st.plans:
            continue
        v, g = gate(ctx, st, m) if m.gate else ("CONTINUE", None)
        if g is not None and (v == "STOP" or g.on_pass == "end"):         # (no gate: CONTINUE)
            return end_at_gate(ctx, tj, path, st, m, g, v)
        train(ctx, tj, st, m)
        guard(ctx, tj, m.name, st)
        for other, allow in m.diffs:
            reg_diff(ctx, tj, other, m.name, allow)
    if tj.decide is None:      # a job that ends at its gate whose gated model could not be planned (stopped above):
        return None            # nothing to read or decide (a rehearsal without the models used to crash here)
    for s in tj.sets:
        run_c = read(ctx, tj, st, s, tj.controls[s.period].model)
        if tj.control_check:
            control_check(ctx, tj, s, run_c)
        for m in s.models:
            read(ctx, tj, st, s, m)
        same_config(ctx, tj, s)
    wrong_tablet_wait(ctx, st)
    flags = TC.repro(ctx, tj, run_name, _trained(tj))
    ctx.head("comparisons: paired CIs (printed), then the rule's numbers")
    compare(ctx, tj, st)
    if ctx.mode == "plan":
        TC.add_words(ctx, tj, {k: run_name(tj, *k) for k in st.runs})   # the job's runs, not stand-ins
        return None
    flags += rule6(ctx, tj, st)
    o = outcomes(ctx, tj, st, flags)
    d = tj.decide(o)
    total = flags + d.flags
    hold = f" -- HELD: {total} rule-6 flag(s) to explain first" if total else ""
    line = f"{d.line}{hold}"
    if ctx.mode == "rehearse":
        ctx.say(f"REHEARSAL (stand-ins: this tests the pipeline, it is no result): VERDICT {tj.title}: {line}")
    else:
        ctx.say(f"VERDICT {tj.title}: {line}")
        write_verdict(ctx, tj, path, d, line, total, st)
    TC.add_words(ctx, tj, {k: run_name(tj, *k) for k in st.runs})   # the job's runs, not stand-ins
    return d


def main_run(tj: Trunk, ctx: Ctx, path: str) -> int:
    try:
        d = run(tj, ctx, path)
    except _Preflight:
        return FE.preflight_report(ctx)
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    if ctx.mode == "rehearse":
        return rehearse_report(ctx)
    if ctx.mode == "plan":
        for c in ctx.cmds:
            ctx.say(f"PLAN {c.key()}")
        return int(bool(ctx.stops))
    if d is None:
        return 1
    ctx.say("JOB_DONE")
    return 0
