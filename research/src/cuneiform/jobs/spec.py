"""The job spec (IDEAS I-285): what a comparison job trains, reads and decides, as data. A spec is a short Python file
under jobs/specs/ that defines SPEC = Spec(...); `python -m cuneiform.jobs SPEC_FILE` runs it (cuneiform.jobs.job).

A spec states, before the run: the card, the period, the base model every arm continues, the arms (data, model names
per seed, every deviation from the period's training recipe with its reason), the read sets (inputs, run names,
sigma), the prediction, and the decision rule as numbers (Rule). Nothing has a default that stands in for a choice:
a field the job needs and the spec leaves out stops at validate() (rule 4)."""
from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Any

VERDICTS = ("ADOPTED", "DATA ADOPTED, NO GAIN CLAIMED", "NOT ADOPTED", "CANDIDATE", "UNDECIDED",
            "CONTINUE", "NOT YET", "PARK")     # the last three: an explore rule's outcomes (I-354)
# reg.py diff fields a stated difference names (registry.RECIPE_FIELDS); "data" stands for its four fields
DATA_FIELDS = ("data_dirs", "data_fingerprints", "n_train", "vocab")


@dataclass(frozen=True)
class Deviation:
    """One setting the job passes that the recipe does not hold (or a per-job setting), with its reason."""
    var: str                    # the environment variable (train_face / face_infer)
    value: str | None           # None: unset it (env -u VAR)
    reason: str


@dataclass(frozen=True)
class Arm:
    """One arm: its data dirs, the model it trains per seed, and what it changes against the other arms."""
    role: str                   # "control" or "arm"
    data: tuple[str, ...]       # data dirs, in train_face's order (the first holds the val split)
    models: dict[int, str]      # {seed: model name}; the seeds of Train.seeds (and second_seed) must be keys
    deviations: tuple[Deviation, ...] = ()   # this arm only (a deviation on both arms goes in Train.deviations)


@dataclass(frozen=True)
class Train:
    """The continuation stage both arms train (train_face.py DATA data/models/M EPOCHS - data/models/BASE)."""
    epochs: int
    lr_scale: str               # as passed (LR_SCALE)
    blank_init: str             # BLANK_INIT (per job in the recipe)
    seeds: tuple[int, ...]      # trained always, one model per arm and seed
    second_seed: int | None     # trained when the seed gate says so (Rule.second_seed_on); None: never in this job
    deviations: tuple[Deviation, ...] = ()   # both arms (e.g. VAL_SPLIT_FROM, EXCLUDE_PIDS)
    val_split: str = "same"     # "same": every model's val_pids equal BASE's; "subset": a subset (a rebuilt data set);
    #                             "period": as "same", except that an arm with PERIODS (another period replayed, I-272)
    #                             holds BASE's split within the spec's period's dirs, plus the other periods' own splits
    tries: int = 3              # train_face attempts per model (a crash is retried; a FAILED guard stops)
    match_steps: bool = False   # the control trains as many optimiser steps as the arm (I-355): its epochs are
    #                             round(epochs x the arm's steps an epoch / its own), both counted by train_face's own
    #                             batching (batch_memory.py's replay, seed 0) once the data exist; the question pair
    #                             then also differs in epochs (allowed)


@dataclass(frozen=True)
class ReadSet:
    """One evaluation set every model of the job reads alike (face_infer.py data/models/M SOURCE RUN)."""
    code: str                   # frozen set code (evalsets.frozen_sets): ob-val, ob-genres-val, nb-ebl-val ...
    source: str                 # face_infer's source argument (_ob-val)
    run: str                    # run name template: "{model}" is replaced (ob-val.{model}.detr-lmv3-b05-up2)
    detr_dir: str               # DETR_DIR the read uses
    sigma: float                # spread between training runs on this set (paired_ci SIGMA_SEED; seed_gate --sigma)
    crop_route: str             # "saved" (FACES_DIR) or "live"
    faces_dir: str | None = None          # FACES_DIR (saved crops), None for live crops
    redetect: tuple[str, str] | None = None   # (detr_in, detr_out): sparse_redetect.py run them when detr_dir is missing
    redetect_base: str | None = None      # detr_dir must already exist and its redetect.json name this base_dir
    report: str | None = None             # a set report script run on each read (4fd99a9e0e:scripts/metrics/nb_cdli_val_report.py)
    vf_build: tuple[str, str, str] | None = None   # (crops name, PHOTOS, QUALITY): the set's inputs under the recipe's
    #   VIEW_FILTER (I-330), built by the job when missing: build_crops.py SOURCE <name> with VIEW_FILTER into
    #   data/ext/detr_in/<name>, the detector over them (sparse_redetect.py full) into data/ext/detr_out/<name>, then
    #   the sparse re-detection; detr_dir must be data/ext/detr_out/<name>_up2 (and faces_dir, for saved crops,
    #   data/ext/detr_in/<name>)
    sigma_why: str = ""                   # where sigma comes from (SIGMA_BY_SET, borrowed, ...)
    power_ref: tuple[str, str, str] | None = None   # (run A, run B, why): two existing reads of the set whose paired
    #   tablet differences stand for this comparison's tablet noise in the power check (I-354); None: the set's
    #   reference pair (cuneiform.power.REF_PAIRS, or its base set's for a forward version)


@dataclass(frozen=True)
class Rule:
    """The decision rule, as numbers (cuneiform.jobs.rule.evaluate), with its gate tier (I-354, cuneiform.power):
    explore (CONTINUE / NOT YET / PARK on the point estimate against the target), adopt-cheap (non-inferiority at
    delta), adopt-headline (the strict rule: today's evaluate). The job checks before anything trains that the rule can
    see TARGET (power .80 at alpha .05, from the primary set's reference pair); a target below the detectable effect
    stops the job unless low_power gives the reason the spec accepts it."""
    tier: str                   # explore, adopt-cheap or adopt-headline (cuneiform.power.TIERS): no default
    target: float               # the smallest effect worth having (pooled sign F1), stated before the run
    kind: str                   # "data": a tie adopts the data (a refresh); "setting": a tie decides nothing
    primary: str                # the deciding set
    check: str | None           # the check set (no pair wholly below 0 for a record move)
    equiv: float                # equivalence band (paired_ci EQUIV, seed_gate --equiv)
    harm_mean: float | None     # the seed-matched mean arm - control below this is a loss (None: pairs only)
    seeds_for_record: int       # a model of record moves (ADOPTED) only with this many seeds per arm
    record_vs: str              # "base": the record decision is arm - BASE; "control": arm - control
    check_blocks_data: bool     # a check-set pair wholly below 0 also blocks the data (else only the record)
    rule6_delta: float          # |arm - control| above this on the primary set: rule 6 first
    rule6_wrong_tablet: float   # a read whose wrong-tablet F1 is within this of its own F1: rule 6 first
    max_kept_ser: float         # a model whose kept SER is at or above this stops the job
    second_seed_on: tuple[str, ...] = ("ambiguous", "gain")   # seed-gate outcomes that train Train.second_seed
    # ADOPTED also needs the seed-matched mean's widened interval wholly above 0 (rule.evaluate's `mean`: one paired
    # tablet bootstrap of every seed's control and arm, steps.mean_pair), not only its point above 0 (I-321)
    mean_interval: bool = False
    delta: float | None = None  # adopt-cheap's non-inferiority margin (power.NONINF_DELTA, .005, the owner's); other
    #                             tiers: None
    low_power: str = ""         # why the spec accepts a target below its rule's detectable effect (empty: refused)
    direction_why: str = ""     # adopt-headline without mean_interval: why its record test is the older direction
    #                             rule (mean > 0, no pair wholly below 0) rather than the strict interval (specs
    #                             written before I-354 only; a new headline rule sets mean_interval)
    subset: str | None = None   # explore: a file of tablet ids (under the checkout), the declared subset of the primary
    #                             set the outcome is judged on (the whole set's pairs are reported beside it)


@dataclass(frozen=True)
class Requirement:
    """A precondition: a file that must exist, a command that must exit 0, or a code constant."""
    why: str
    file: str | None = None
    argv: tuple[str, ...] | None = None       # run with cwd = the checkout (uv run python ...)
    writes: str | None = None                 # what the command writes (a rehearsal does not run a writer)
    constant: tuple[str, str] | None = None   # ("cuneiform.atf.GOLD_PARSE", "v3"): the full dotted path == value
    grep: tuple[str, str] | None = None       # (file, regex): the file must match


@dataclass(frozen=True)
class PseudoSet:
    """Pseudo-labels the job builds before anything trains (IDEAS I-355; cuneiform.jobs.pseudo): TEACHER reads the
    first TABLETS ids of the backlog BACKLOG (ids.txt, photos/) from crops under the view filter, and its read becomes
    the face set FACES (one of the arm's data dirs), every candidate face kept with its signs under THRESHOLD marked
    as wildcards (scripts/data/wildcard_pseudo.py). Each step runs only when its output is missing."""
    teacher: str                # the reading model (data/models/<teacher>)
    backlog: str                # the backlog dir: ids.txt (its order) and photos/<id>.jpg
    tablets: int                # the first N ids (less the envelope candidates: wildcard_pseudo.py source)
    source: str                 # the source run made from them (runs/<source>/tablets/)
    crops: str                  # the crop set: data/ext/detr_in/<crops>, detector data/ext/detr_out/<crops>(_up2)
    read: str                   # the teacher's read of the source run
    val_read: str               # the val read THRESHOLD was chosen on: the backlog read must be decoded as it was
    threshold: float            # a sign whose confidence is under it is a wildcard
    threshold_why: str          # where THRESHOLD comes from
    out: str                    # the labels: ids.txt, texts.jsonl, labels.jsonl, selection, exclusions, teachers
    faces: str                  # the built and marked face set (build_face_dataset.py, wildcard_pseudo.py mark)
    min_rows: int               # fewer marked rows stop the job before training (too few to test anything)
    min_rows_why: str
    pool: str | None = None     # a pool list (benchmark stable name, "id period photo" rows; I-421's selftrain_pool):
    #                             the source keeps only the backlog's ids that the pool holds for the spec's period
    max_rows: int | None = None  # at most this many faces (wildcard_pseudo.py select --max-faces: a fixed sha1 sample;
    #                              I-421's cap at 2x the period's gold faces); more built faces stop the job
    max_rows_why: str = ""
    redetect_device: str | None = None  # the pool's sparse re-detection on this device (sparse_redetect.py --device),
    #                                     not the recipe's REDETECT_DEVICE: a stated deviation for training inputs only
    redetect_device_why: str = ""


@dataclass(frozen=True)
class Spec:
    card: str                   # I-NNN
    period: str                 # recipe period (ob, nb, mb, ur3, na)
    question: str               # one line: what arm - control measures
    base: str                   # the model every arm continues
    base_is_record: bool        # BASE must be the recipe's MODEL for the period
    train: Train
    arms: tuple[Arm, ...]       # exactly one control and one arm
    reads: tuple[ReadSet, ...]
    rule: Rule
    prediction: str             # stated before the run
    read_base: bool = True      # BASE is read alike as the reference (control - BASE, arm - BASE)
    expect: dict[str, dict[str, Any]] = field(default_factory=dict)   # {"read"|"train": {KEY: value}}: the recipe must still say so
    excepts: tuple[str, ...] = ()                     # recipe exceptions both arms hold (recipe.py --except)
    requires: tuple[Requirement, ...] = ()
    requires_verdicts: tuple[tuple[str, tuple[str, ...]], ...] = ()   # ((job, allowed verdicts), ...)
    memory_arms: tuple[str, ...] = ("arm",)   # roles whose batches batch_memory.py replays before training
    peak_max_gb: float | None = None  # stop above this predicted peak (None: a log line, no gate)
    memory_json: str | None = None    # its --json path template ({model}); None: logs/<job>-batchmem-{model}.json
    guard_sets: tuple[str, ...] = ()  # frozen sets every model's lineage must stay clean for, beside the read sets
    error_breakdown: bool = False     # error_breakdown.py on the primary set for each arm - control pair
    swap_check: bool = True           # face_swap_check.py reads over every read at the end
    lineage_report: bool = True       # lineage_report.py BASE --why before training
    extra_env: dict[str, str] = field(default_factory=dict)   # job-level exports {VAR: value} (CDLI_SNAPSHOT ...)
    stage_allow: tuple[tuple[str, str], ...] = ()     # ((reg.py diff field, reason), ...): BASE -> model, beyond
    #                                                   what allow.stage_allow derives
    pseudo: PseudoSet | None = None   # pseudo-labels the job builds before training (I-355; cuneiform.jobs.pseudo)

    @property
    def control(self) -> Arm:
        return next(a for a in self.arms if a.role == "control")

    @property
    def arm(self) -> Arm:
        return next(a for a in self.arms if a.role == "arm")

    def seeds_all(self) -> tuple[int, ...]:
        return self.train.seeds + ((self.train.second_seed,) if self.train.second_seed is not None else ())

    def read_set(self, code: str) -> ReadSet:
        for r in self.reads:
            if r.code == code:
                return r
        raise KeyError(f"no read set {code!r} in the spec ({', '.join(r.code for r in self.reads)})")

    def run_name(self, code: str, model: str) -> str:
        return self.read_set(code).run.format(model=model)


def requirement_problems(q: Requirement) -> list[str]:
    """What is wrong with requirement Q: not exactly one kind, or a constant not named by its full dotted path (the one
    form, which a module move rewrites: IDEAS I-417)."""
    out = []
    if sum(x is not None for x in (q.file, q.argv, q.constant, q.grep)) != 1:
        out.append(f"requirement {q.why!r}: exactly one of file, argv, constant, grep")
    if q.constant is not None and not q.constant[0].startswith("cuneiform."):
        out.append(f"requirement {q.why!r}: constant {q.constant[0]!r} is not a full dotted path (cuneiform.<module>.<NAME>)")
    return out


def pseudo_terms(spec: Spec) -> list[str]:
    """What is wrong with the spec's PseudoSet (validate's part; [] without one)."""
    ps, out = spec.pseudo, list[str]()
    if ps is None:
        return out
    roles = {a.role for a in spec.arms if ps.faces in a.data}
    if roles != {"arm"}:
        out.append(f"pseudo.faces {ps.faces}: a data dir of the arm alone (it is in {sorted(roles) or 'none'})")
    if not 0 < ps.threshold < 1 or not ps.threshold_why.strip():
        out.append(f"pseudo.threshold {ps.threshold}: in (0, 1), with its reason")
    if ps.tablets < 1 or ps.min_rows < 1 or not ps.min_rows_why.strip():
        out.append("pseudo: tablets and min_rows >= 1, min_rows with its reason")
    if ps.max_rows is not None and (ps.max_rows < ps.min_rows or not ps.max_rows_why.strip()):
        out.append("pseudo: max_rows >= min_rows, with its reason")
    if not ps.source.startswith("_") or not ps.read.startswith("_"):
        out.append("pseudo: the source run and the read are working runs (names starting with _)")
    return out


def validate(spec: Spec) -> list[str]:
    """Every way SPEC is incomplete or inconsistent (empty: runnable)."""
    out: list[str] = []
    if not re.fullmatch(r"I-\d{3}", spec.card):
        out.append(f"card {spec.card!r}: I-NNN")
    out += _arm_terms(spec) + _train_terms(spec)
    codes = [r.code for r in spec.reads]
    out += _read_terms(spec, codes) + _rule_terms(spec, codes) + _requires_terms(spec)
    if not spec.prediction.strip():
        out.append("prediction: state it before the run")
    out += pseudo_terms(spec)
    if spec.train.match_steps and tuple(spec.control.data) == tuple(spec.arm.data):
        out.append("train.match_steps: the arms' data are the same (their steps already match)")
    return out


def _requires_terms(spec: Spec) -> list[str]:
    """validate's checks of the memory arms, the expected sides, the required verdicts and requirements."""
    out: list[str] = [f"memory_arms: {r!r} is no role" for r in spec.memory_arms if r not in ("control", "arm")]
    out.extend(f"expect side {side!r}: read or train" for side in spec.expect if side not in ("read", "train"))
    for job, allowed in spec.requires_verdicts:
        if not allowed or any(v not in VERDICTS for v in allowed):
            out.append(f"requires_verdicts {job}: verdicts from {VERDICTS}")
    for q in spec.requires:
        out += requirement_problems(q)
    return out


def _arm_terms(spec: Spec) -> list[str]:
    """validate's checks of the arms: one control and one arm, each with data, a model per seed and its deviations'
    reasons; the model names distinct and not the base."""
    out: list[str] = []
    roles = sorted(a.role for a in spec.arms)
    if roles != ["arm", "control"]:
        out.append(f"arms: one control and one arm (got {roles})")
    for a in spec.arms:
        if not a.data:
            out.append(f"{a.role}: no data dirs")
        out.extend(f"{a.role}: no model name for seed {s}" for s in spec.seeds_all() if s not in a.models)
        out.extend(f"{a.role} deviation {d.var}: no reason" for d in a.deviations if not d.reason.strip())
    names = [m for a in spec.arms for m in a.models.values()]
    if len(set(names)) != len(names) or spec.base in names:
        out.append(f"model names must be distinct and differ from BASE: {names}")
    return out


def _train_terms(spec: Spec) -> list[str]:
    """validate's checks of Train: its seeds, its val split, its deviations' reasons, and its own fields kept out of
    the deviations."""
    out: list[str] = []
    if not spec.train.seeds:
        out.append("train.seeds: at least one seed")
    if spec.train.second_seed in spec.train.seeds:
        out.append("train.second_seed is one of train.seeds")
    if spec.train.val_split not in ("same", "subset", "period"):
        out.append(f"train.val_split {spec.train.val_split!r}: same, subset or period")
    if spec.train.val_split == "period" and not any(d.var == "PERIODS" for a in spec.arms for d in a.deviations):
        out.append("train.val_split period: no arm has a PERIODS deviation (use same)")
    out.extend(f"train deviation {d.var}: no reason" for d in spec.train.deviations if not d.reason.strip())
    out.extend(f"{v} is a Train field, not a deviation" for v in ("TRAIN_SEED", "BLANK_INIT", "LR_SCALE")
               if any(d.var == v for a in spec.arms for d in a.deviations)
               or any(d.var == v for d in spec.train.deviations))
    return out


def _read_terms(spec: Spec, codes: list[str]) -> list[str]:
    """validate's checks of the read sets: distinct codes, a run template per model, the crop route, sigma."""
    out: list[str] = []
    if len(set(codes)) != len(codes) or not codes:
        out.append(f"reads: distinct set codes, at least one ({codes})")
    for r in spec.reads:
        if "{model}" not in r.run:
            out.append(f"read {r.code}: run template {r.run!r} has no {{model}}")
        if r.crop_route not in ("saved", "live"):
            out.append(f"read {r.code}: crop_route {r.crop_route!r}: saved or live")
        if (r.crop_route == "saved") != (r.faces_dir is not None):
            out.append(f"read {r.code}: crop_route saved needs faces_dir, live none")
        if r.sigma < 0:
            out.append(f"read {r.code}: sigma {r.sigma}")
    return out


def _rule_terms(spec: Spec, codes: list[str]) -> list[str]:
    """validate's checks of the rule: its tier (validate_tier), kind, sets, record comparison and seeds."""
    rl = spec.rule
    out = validate_tier(rl, len(spec.seeds_all()))
    if rl.kind not in ("data", "setting"):
        out.append(f"rule.kind {rl.kind!r}: data or setting")
    if rl.primary not in codes:
        out.append(f"rule.primary {rl.primary!r} is not a read set")
    if rl.check is not None and rl.check not in codes:
        out.append(f"rule.check {rl.check!r} is not a read set")
    if rl.record_vs not in ("base", "control"):
        out.append(f"rule.record_vs {rl.record_vs!r}: base or control")
    if rl.mean_interval and rl.record_vs != "control":
        out.append("rule.mean_interval judges arm - control: record_vs control")
    if rl.mean_interval and rl.seeds_for_record < 2:
        out.append("rule.mean_interval: a mean of seeds needs seeds_for_record >= 2")
    if rl.record_vs == "base" and not spec.read_base:
        out.append("rule.record_vs base needs read_base")
    if rl.seeds_for_record < 1:
        out.append("rule.seeds_for_record >= 1")
    bad = [o for o in rl.second_seed_on if o not in ("gain", "loss", "null", "ambiguous")]
    if bad:
        out.append(f"rule.second_seed_on: {bad} (gain, loss, null, ambiguous)")
    return out


def validate_tier(rl: Rule, seeds: int) -> list[str]:
    """The gate tier's fields (I-354): the tier named, a target stated, delta only (and always) for adopt-cheap, a
    subset only for explore; a cheap or explore rule over two or more seeds judges the seed-matched mean."""
    from .. import power as PW
    out = []
    if rl.tier not in PW.TIERS:
        out.append(f"rule.tier {rl.tier!r}: one of {', '.join(PW.TIERS)}")
    if not rl.target > 0:
        out.append(f"rule.target {rl.target}: the smallest effect worth having, > 0")
    if rl.tier == "adopt-cheap" and (rl.delta is None or not rl.delta > 0):
        out.append(f"rule.delta {rl.delta}: adopt-cheap states its margin (> 0; the owner's is {PW.NONINF_DELTA})")
    if rl.tier != "adopt-cheap" and rl.delta is not None:
        out.append(f"rule.delta is adopt-cheap's margin; tier {rl.tier} has none")
    if rl.subset is not None and rl.tier != "explore":
        out.append("rule.subset: a declared subset decides only an explore rule")
    if rl.tier in ("explore", "adopt-cheap") and seeds > 1 and not rl.mean_interval:
        out.append(f"rule.tier {rl.tier} on {seeds} seeds: judge the seed-matched mean (mean_interval)")
    if rl.tier == "adopt-headline" and rl.seeds_for_record < 2:
        out.append("rule.tier adopt-headline: a model of record moves on two seeds (seeds_for_record >= 2)")
    if rl.tier == "adopt-headline" and not rl.mean_interval and not rl.direction_why.strip():
        out.append("rule.tier adopt-headline: the strict rule judges the seed-matched mean's interval "
                   "(mean_interval), or direction_why says why this rule decides by direction")
    if rl.direction_why and (rl.tier != "adopt-headline" or rl.mean_interval):
        out.append("rule.direction_why: only for an adopt-headline rule without mean_interval")
    if rl.equiv > rl.target and not rl.low_power.strip():
        out.append(f"rule.equiv {rl.equiv} is wider than the target {rl.target}: an EQUIVALENT result could not close "
                   "a null of the target's size; narrow the band, or state low_power")
    if rl.low_power and not rl.low_power.strip():
        out.append("rule.low_power: a reason, or empty")
    return out


def exec_file(path: Path | str, name: str) -> ModuleType:
    """The Python file PATH run as the module NAME (a spec file; a script a step reuses). A file Python has no module
    loader for stops (ValueError)."""
    sp = importlib.util.spec_from_file_location(name, path)
    if sp is None or sp.loader is None:
        raise ValueError(f"{path}: not a Python module file")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def load(path: Path | str, base: str | None = None) -> Spec:
    """SPEC from a spec file; a missing file, no SPEC or an invalid spec stops (ValueError).

    A spec whose base is a variable (I-321: the same question on two bases) defines BASES (the bases it may take),
    spec_for(base) -> Spec instead of SPEC, and JOB_BASE, the base its job runs on (IDEAS I-525: the spec, not a
    wrapper, names it); BASE (`--base NAME`, rehearsals and plans) names another. No default stands in: such a spec
    without JOB_BASE, a base outside BASES, or a base given to a spec with a fixed one stops (rule 4)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such spec file")
    mod = exec_file(p, f"jobspec_{p.stem}")
    spec, make, bases = getattr(mod, "SPEC", None), getattr(mod, "spec_for", None), getattr(mod, "BASES", None)
    if make is not None:
        if spec is not None or not bases:
            raise ValueError(f"{p}: a spec with a variable base defines BASES and spec_for(base), and no SPEC")
        job_base = getattr(mod, "JOB_BASE", None)
        base = base if base is not None else str(job_base) if job_base is not None else None
        if base is None:
            raise ValueError(f"{p}: the base is a variable: the spec names its job's (JOB_BASE, one of "
                             f"{', '.join(bases)})")
        if base not in bases:
            raise ValueError(f"{p}: --base {base}: not one of this spec's bases ({', '.join(bases)})")
        spec = make(base)
        if isinstance(spec, Spec) and spec.base != base:
            raise ValueError(f"{p}: spec_for({base!r}) returned a spec on base {spec.base}")
    elif base is not None:
        raise ValueError(f"{p}: --base {base}: this spec's base is fixed"
                         + (f" ({spec.base})" if isinstance(spec, Spec) else ""))
    if not isinstance(spec, Spec):
        raise ValueError(f"{p}: defines no SPEC = Spec(...)")
    bad = validate(spec)
    if bad:
        raise ValueError(f"{p}: invalid spec:\n  " + "\n  ".join(bad))
    return spec
