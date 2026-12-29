"""A period's first test read (IDEAS I-308): the third flow of the job library, beside the comparison job (job.py) and
the catch-up reads (catchup.py). A spec file defines FIRST = FirstRead(...) and runs as a job
(`python -m cuneiform.jobs SPEC --job NAME [--rehearse | --plan]`).

It follows a VAL STAGE, a job of its own (a trunk spec, trunk.py: I-308's stage 1) that trained the second seed, read
the val set with the period's model of record and the seeds, measured the training spread and chose the period's test
reader by a rule stated before either job ran. This flow trusts nothing of that stage but its verdict file
(logs/<stage job>.verdict.json): it refuses to start without it, with a rule-6 flag in it, or with a choice its spec
does not name (rule 4).

What it does, in order (each step resumes from what exists; a failed check stops with no JOB_DONE, rule 4):
  1. checks, no GPU: the val stage's verdict (the chosen reader, the spread it measured); the recipe still says what
     the spec pinned; the SHA-1s (models, LM, frozen files, the report-apart lists); the frozen sets against their
     source runs; the LM guard on both sets; the lineage guard on the test set for every reader, without the override (it
     must say why it refuses, or pass) and with the frozen report-apart list as LINEAGE_APART, under the guard versions
     in force and the spec's later versions; the frozen list against a recomputation (the leakage audits through each
     reader's lineage, as the audit lists it or as the lineage's own training ids hold the other text, and the LM;
     every hit the override passes; every possible twin in a reader's lineage): a tablet the recomputation finds that
     the list lacks stops the job;
  2. the test inputs (GPU detector, CPU selection and re-detection), each only when missing: the eBL detector on cuda
     over the views and the layout crops, the views chosen by detector boxes (the CDLI photos keep the layout rule),
     the sparse faces re-detected at 2x. No gold is read to make them;
  3. the pre-registration (logs/<job>.prereg.json: the code, the lists, the rules and the val stage's verdict, by
     SHA-1), then test (GPU): the model of record (the control) and each seed of the other route (the readers) read
     the test set, every read with LINEAGE_APART; each read checked, its wrong-tablet control; per reader the
     paired CI against the control (all tablets, without the frozen list, and the stated sensitivity list), the mean
     of the seeds against the control (one bootstrap of all three runs), the seeds against each other, the groups the
     spec fixed; the swap check;
  4. the verdict, printed as `VERDICT <card>: ...` and written to logs/<job>.verdict.json with the proposed README row
     and reads_of_record entry for the reader the val stage chose (the job edits no tracked file). The test reports; it
     does not choose. Then JOB_DONE.

Rehearsal (context.py): every check runs; reads and builds are recorded, not run; a model the val stage has not trained
yet is checked through its stand-in (FirstRead.standins: the seed it repeats), the val stage's verdict through a
stand-in choice (the model of record, the spread at its floor) when the stage has not run, and each TEST read's
stand-in is a val read of the same model (FirstRead.val_refs: a different set, so the test pairs are computed on the val
set, never on test). The flow never opens the test set's gold before its read: the groups use only catalogue labels."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .. import atf as A
from .. import ondisk_files as ODF
from cuneiform.paths import code_state as CS
from cuneiform.paths import job_key as JK
from .. import evalsets as E
from .. import pooled as PO
from .. import widened_pairs as WP
from cuneiform.settings import feature_flags as FF
from .. import ondisk as OD
from .. import cleansubset as CL, records as RC
from .. import runs as RU
from . import catchup as CU, pending as PD
from . import goldparse as GP
from . import detector as DT
from . import steps as S
from .context import Ctx, Stop
from . import spec as SP

if TYPE_CHECKING:
    from collections.abc import Collection, Generator
    from contextlib import AbstractContextManager

FACE_INFER = S.FACE_INFER


# ---- the spec --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ValStage:
    """The val stage this test read follows: a job of its own (a trunk spec) that trained the second seed, read the val
    set with every reader and chose the period's test reader by its rule, stated before either job ran. Its verdict
    file logs/<job>.verdict.json must name SPEC and CARD, hold no rule-6 flag and one of the CHOICES' verdicts, and give
    under verdicts[<period>]: "chosen" (the reader that verdict names), "sigma_used" and "sigma_measured" (the training
    spread the stage measured, the floor applied) and "mean_d" (the val difference of the readers' mean less the
    control, on the stage's deciding set)."""
    job: str                                  # the val stage's job name
    spec: str                                 # its spec file, as its verdict records it
    choices: tuple[tuple[str, str], ...]      # (its verdict, the reader that verdict chooses for the test headline)
    # IDEAS I-404, kind "trunk": the val stage is a trunk stage (trunk.py write_verdict) whose decide() states each
    # period's state under verdicts.periods.<period>.<state_key> (GAIN, NONE, LOSS, UNDECIDED, MIXED) and the val
    # difference under .d; CHOICES then map that STATE to the reader, the spread is SIGMA as the stage stated it (one
    # training run measures none), and a held verdict passes only with HELD_EXPLAINED (cuneiform.jobs.pending)
    kind: str = "choice"                      # "choice" (I-308's stage 1: verdicts.<period>.chosen) | "trunk"
    sigma: float | None = None                # kind trunk: the spread the stage widened its pairs by (stated)
    held_explained: str = ""                  # kind trunk: where a held verdict's flags are explained (else it stops)
    state_key: str = ""                       # kind trunk: the verdict's per-period key read (FW_vs_record: the
    #                                           fine-tune; W_vs_record: the trunk W, owner 2026-12-08); none stops
    lm_differs: str = ""                      # why the val stage's reads used another LM than the test reads (said,
    #                                           not stopped; LM_PATH only, every other read key must match)


@dataclass(frozen=True)
class SetIn:
    """One set's read inputs: saved crops and their detector boxes (sparse faces re-detected: <plain>_up2)."""
    code: str                                 # the frozen set
    source: str                               # runs/<source>/tablets: the read's source run (the view-selected set)
    faces_dir: str                            # FACES_DIR (crop route saved)
    detr_plain: str                           # the plain detector boxes of faces_dir; the read uses <detr_plain>_up2
    prefix: str                               # run-name prefix (na-val-seld)
    legacy: str | None = None                 # a declared legacy override (featureflags.LEGACY, its card and reason) the
    #                                           set's reads run under (none for a test set: it is read as is)

    @property
    def detr_dir(self) -> str:
        return f"{self.detr_plain}_up2"


@dataclass(frozen=True)
class Build:
    """How the test faces are made, as the val set's were (view_select.py select VIEW_SCORE=detr, LAYOUT_IDS)."""
    raw_source: str                           # runs/<raw_source>/tablets: the set's photos (_na-test)
    views_in: str                             # every view as a crop (view_select.py views, made before)
    views_out: str                            # their detector boxes
    layout_in: str                            # the layout rule's crops (made before)
    layout_out: str
    views_run: str                            # the run folder naming the views crop folder for select
    layout_ids: str                           # the file of the tablets with a CDLI photo (written by the job)
    labels_file: str                          # the frozen set file whose catalogue label "photo" says cdli / ebl
    layout_photos: str = "data/img"           # PHOTOS of the layout crops the job builds (build_crops.py) when missing


@dataclass(frozen=True)
class Group:
    """A reporting group of the test set, fixed before the read from catalogue labels (never gold)."""
    name: str
    ids_from: str                             # "label:<key>=<value>" of labels_file, or "file:<benchmark path>" (out)


@dataclass(frozen=True)
class FirstRead:
    card: str
    period: str
    question: str
    prediction: str
    stage: ValStage                           # the val stage: its verdict names the test headline's reader
    control: str                              # the period's model of record (the recipe's MODEL): every pair's control
    readers: tuple[str, ...]                  # the other route's two seeds (seed 0 first), each paired with the control
    #                                           (one, with one_seed's reason: a waived second seed, I-404)
    val: SetIn                                # the val set as the val stage read it (the guards, the stand-ins' inputs)
    test: SetIn
    build: Build
    run_tag: str                              # run name: <prefix>.<model>.<run_tag>
    val_refs: dict                            # {model: a val read of it}: the rehearsal's stand-in for its test read
    standins: dict                            # {model the val stage trains: the model standing in for it before}
    lm: str
    pins: dict                                # `recipe.py env <period> read` as pinned (VAR: value)
    sha1: dict                                # {path under the checkout or a benchmark stable path: SHA-1}
    apart: str                                # the frozen report-apart list (benchmark path; the reads' LINEAGE_APART)
    stated: str                               # the list plus the stated tablets (a sensitivity line)
    audits: tuple[tuple[str, str, str | None], ...]   # ((label, data-root path, the kind of a row that names none
    #                                                   (an audit of one kind of pair) or None: every row names its own)
    guard_versions: tuple[tuple[str, str, str], ...]   # ((label, MUSEUM_TWINS file, LINEAGE_TEXT_COPIES: lists up to it), ...)
    groups: tuple[Group, ...]
    sigma_floor: float                        # the val stage's sigma_used must be at least this
    rule6_seed_gap_test: float                # |F1 seed 0 - seed 1| on test above this: UNDECIDED
    rule6_wrong_tablet: float
    rule6_val_test_gap: float                 # |mean test difference - the val stage's| above this: UNDECIDED
    notes_glob: str | None = None             # the eBL export (data-root glob) whose notes the write-up count reads
    extra_env: dict = field(default_factory=dict)
    readme_row: str = ""                      # the README row's wording, {model} {f1} {lo} {hi} {n} placeholders
    possible_twins: tuple[tuple[str, str], ...] = ()   # ((label, museum twins file), ...): possible links the
    #                                                    recomputation adds (the lineage guard does not read them)
    one_seed: str = ""                        # why one reader (I-404: the second seed waived): no seed pair, no gap


def models(fr: FirstRead) -> tuple[str, ...]:
    """Every model that reads the test set: the control first, then the readers."""
    return (fr.control, *fr.readers)


def validate(fr: FirstRead) -> list[str]:
    bad = PD.first_read_terms(fr)       # two seeds, or one with its reason; the val stage's kind
    if fr.control in fr.readers:
        bad.append("the control is a reader")
    chosen = [m for _v, m in fr.stage.choices]
    if not fr.stage.choices or len({v for v, _m in fr.stage.choices}) != len(fr.stage.choices):
        bad.append(f"stage.choices {fr.stage.choices}: at least one, each verdict once")
    if any(m not in models(fr) for m in chosen):
        bad.append(f"stage.choices name {sorted(set(chosen) - set(models(fr)))}, which read no test")
    if fr.control not in chosen:
        bad.append(f"no val-stage verdict keeps the model of record {fr.control}")
    for m in models(fr):
        if m not in fr.val_refs:
            bad.append(f"val_refs has no val read for {m} (the rehearsal's stand-in for its test read)")
    for m, s in fr.standins.items():
        if m not in fr.readers or s not in models(fr) or s == m:
            bad.append(f"standins {m} -> {s}: a reader the val stage trains, and a model that reads here")
    if not 0 < fr.sigma_floor < .05:
        bad.append(f"sigma_floor {fr.sigma_floor}")
    for s in (fr.val, fr.test):
        if s.legacy is not None and s.legacy not in FF.LEGACY:
            bad.append(f"{s.code}: legacy {s.legacy!r} is not a declared legacy override (featureflags.LEGACY)")
    if fr.test.legacy is not None:
        bad.append(f"{fr.test.code}: a test set is read as the recipe reads it, under no legacy override")
    if fr.pins.get("RECIPE_MODEL") != f"data/models/{fr.control}":
        bad.append(f"the pinned recipe model {fr.pins.get('RECIPE_MODEL')} is not the control {fr.control}")
    if fr.pins.get("LM_PATH") != fr.lm:
        bad.append(f"the LM {fr.lm} is not the pinned recipe's {fr.pins.get('LM_PATH')}")
    if not fr.prediction.strip():
        bad.append("prediction: state it before the run")
    if "{model}" not in fr.readme_row:
        bad.append("readme_row: name the chosen reader ({model})")
    bad += RC.refusals([fr.test.code])              # its test read is proposed as the read of record (IDEAS I-325)
    return bad


def load(path: Path | str) -> FirstRead | None:
    """FIRST from a spec file, None when the file defines none; an invalid one stops."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such spec file")
    mod = SP.exec_file(p, f"jobspec_{p.stem}")
    fr = getattr(mod, "FIRST", None)
    if fr is None:
        return None
    if not isinstance(fr, FirstRead):
        raise ValueError(f"{p}: FIRST is not a FirstRead(...)")
    bad = validate(fr)
    if bad:
        raise ValueError(f"{p}: invalid first-read spec:\n  " + "\n  ".join(bad))
    return fr


# ---- pure helpers ----------------------------------------------------------------------------------------------------
def run_name(s: SetIn, model: str, tag: str) -> str:
    return f"{s.prefix}.{model}.{tag}"


def mean_gate(ctl: dict, arms: list[dict], sigma: float) -> tuple[float, float]:
    """(d, half): the mean of the arms' pooled sign F1 less the control's, on one paired tablet bootstrap of all runs
    (5,000 draws, seed 0, as widened_pairs.gate), half = 1.96 sqrt(SE^2 + 2 sigma^2) (the per-pair widening, kept for the
    mean although averaging the seeds halves their own variance: the conservative side)."""
    import numpy as np
    for a in arms:
        if set(a) != set(ctl):
            raise ValueError(f"runs cover different tablets: {len(set(a) ^ set(ctl))} not in both")
    common = sorted(ctl)
    c = np.array([ctl[p] for p in common], float)
    xs = [np.array([a[p] for p in common], float) for a in arms]
    B = np.random.default_rng(0).integers(0, len(common), (5000, len(common)))
    se = float(np.std([float(np.mean([PO.sign_f1(x[b]) for x in xs])) - PO.sign_f1(c[b]) for b in B]))
    d = float(np.mean([PO.sign_f1(x) for x in xs])) - PO.sign_f1(c)
    return d, 1.96 * float(np.sqrt(se ** 2 + 2 * sigma ** 2))


def f1_interval(c: dict) -> tuple[float, float, float]:
    """(pooled sign F1, 2.5th and 97.5th percentiles of a tablet bootstrap: 5,000 draws, seed 0): the headline's
    interval, computed by the job, not chosen afterwards."""
    import numpy as np
    common = sorted(c)
    a = np.array([c[p] for p in common], float)
    B = np.random.default_rng(0).integers(0, len(common), (5000, len(common)))
    bs = [PO.sign_f1(a[b]) for b in B]
    return float(PO.sign_f1(a)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def widen(f: float, lo: float, hi: float, sigma: float) -> tuple[float, float]:
    """The headline interval with the training spread (rule 3): the tablet bootstrap's half-width and 1.96 sigma
    added in quadrature around F1, as seed_gate widens a pair (one model's F1, so sigma once, not twice)."""
    half = math.sqrt(((hi - lo) / 2) ** 2 + (1.96 * sigma) ** 2)
    return f - half, f + half


def decide(pairs: list[dict], mean: dict) -> str:
    """What the test says of the readers' route against the control, without the frozen list (it reports; it chooses
    nothing): ABOVE when the two-seed mean's widened interval lies wholly above 0 and no seed's interval lies wholly
    below 0; BELOW when the mean's lies wholly below 0; else WITHIN NOISE."""
    if mean["lo"] > 0 and all(p["hi"] >= 0 for p in pairs):
        return "ABOVE"
    if mean["hi"] < 0:
        return "BELOW"
    return "WITHIN NOISE"


def headline_verdict(chosen: str, control: str, state: str, flags: list[str]) -> str:
    """The verdict (the spec's rule): HEADLINE <chosen>, the reader the val stage chose, reported on the test set;
    UNDECIDED when a rule-6 flag holds it, or when the val stage chose the readers' route and the test reads that route
    clearly below the control (BELOW: a rule-6 surprise, explained before anything moves)."""
    if flags:
        return f"UNDECIDED (rule 6: open the tablets and inputs first; the numbers alone: HEADLINE {chosen}, the route {state})"
    if chosen != control and state == "BELOW":
        return (f"UNDECIDED (rule 6: the val stage chose {chosen}, and the test reads its route clearly below "
                f"{control}: explain it before any headline)")
    return f"HEADLINE {chosen}"


def _sha1(f: Path) -> str:
    h = hashlib.sha1()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _p(ctx: Ctx, rel: str) -> Path:
    """A path the job names: a benchmark file from the code's own checkout (its frozen lists travel with the code: a
    rehearsal from a worktree reads the worktree's), anything else under the checkout the commands run in."""
    from cuneiform.paths import repo_files as BF
    if rel.replace("\\", "/").startswith("benchmark/"):
        return BF.resolve_argument(S.LIB_ROOT / rel, S.LIB_ROOT)
    return ctx.path(rel)


def _ids(ctx: Ctx, rel: str) -> set[str]:
    return set(_p(ctx, rel).read_text(encoding="utf-8").split())


def _drop(c: dict, drop: Collection[str]) -> dict:
    return {p: v for p, v in c.items() if p not in drop}


# ---- checks ----------------------------------------------------------------------------------------------------------
def header(ctx: Ctx, fr: FirstRead, path: str) -> None:
    ctx.say(f"job {ctx.job} ({ctx.mode}): {fr.card}, {fr.question}")
    ctx.say(f"spec {path}; checkout {ctx.root}\nprediction (stated before the run): {fr.prediction}")
    ctx.say(f"control {fr.control} (the model of record); readers {', '.join(fr.readers)}"
            + (f" (one seed: {fr.one_seed})" if fr.one_seed else "") + f"; test {fr.test.code} (read "
            f"once, LINEAGE_APART={fr.apart}); the headline's reader and sigma from the val stage {fr.stage.job} ("
            + "; ".join(f"{v} -> {m}" for v, m in fr.stage.choices) + ")")


def check_recipe(ctx: Ctx, fr: FirstRead) -> None:
    ctx.head("the recipe, as pinned when the job was written")
    rec = ctx.recipe()                # the recipe travels with the code; a finished job's, its own (I-506)
    for code in (fr.val.code, fr.test.code):
        got = CU.env_values(rec, fr.period, code)
        for k, want in fr.pins.items():
            ctx.check(got.get(k) == want or GP.parse_moved_on(k, got.get(k), want),     # I-400: held below
                      f"recipe {fr.period} ({code}): {k} is {got.get(k)!r}, pinned {want!r}: the "
                      "recipe changed since this job was written; re-check the job before queueing it (rule 4)")
    GP.holds(ctx, fr.pins.get("RECIPE_GOLD_PARSE"), [fr.val.code, fr.test.code], "the pinned recipe")
    ctx.check(RU.GOLD_REVISION == fr.pins.get("RECIPE_GOLD_REVISION"), f"runs.GOLD_REVISION {RU.GOLD_REVISION}")
    ctx.say(f"{fr.period}: as pinned ({fr.pins['RECIPE_MODEL']}; {fr.pins['RECIPE_READ_ENV']})")


def read_env(fr: FirstRead, s: SetIn, test: bool) -> tuple[dict, tuple]:
    """The pinned recipe read env, the set's saved crops and re-detected boxes, RESUME=1; the test reads also pass the
    frozen report-apart list to the lineage guard (LINEAGE_APART)."""
    import shlex
    toks = shlex.split(fr.pins["RECIPE_READ_ENV"])
    env, unset, i = {}, [], 0
    while i < len(toks):
        if toks[i] == "-u":
            unset.append(toks[i + 1]); i += 2
        else:
            k, v = toks[i].split("=", 1); env[k] = v; i += 1
    env.update({"FACES_DIR": s.faces_dir, "DETR_DIR": s.detr_dir, "RESUME": "1"})
    if s.legacy is not None:                      # a declared legacy override (I-338), recorded in config.json
        env[FF.LEGACY_ENV] = s.legacy
    ed = S.edges_env(s.code, s.faces_dir, s.legacy)   # the edge read (I-340): the crops' edge set where the period
    env.update(ed)                                    # reads edges (NA: not measured, none)
    unset += ["LIVE_CROP", "LINEAGE_UNKNOWN_OK"] + ([] if ed else ["EDGES_DIR"])
    if test:
        env["LINEAGE_APART"] = fr.apart
    else:
        unset.append("LINEAGE_APART")
    return env, tuple(dict.fromkeys(unset))


def check_inputs(ctx: Ctx, fr: FirstRead) -> None:
    ctx.head("SHA-1s, frozen sets, sources and the val reads of record")
    for rel, want in fr.sha1.items():
        f = _p(ctx, rel)
        if ctx.check(f.is_file(), f"{rel} missing"):
            got = _sha1(f)
            ctx.check(got == want, f"{rel}: SHA-1 {got}, pinned {want}")
    frz = S.frozen()
    for s, src in ((fr.val, fr.val.source), (fr.test, fr.build.raw_source)):
        d = ctx.run_dir(src)
        if ctx.check(d.is_dir(), f"runs/{src} missing"):
            got = set(RU.run_tablets(d))      # tablet folders and predictions (IDEAS I-312: either layout)
            ctx.check(got == set(frz[s.code]), f"runs/{src} holds {len(got)} tablets, {s.code} {len(frz[s.code])}")
    for d in (fr.val.faces_dir, fr.val.detr_dir, fr.build.views_in):    # layout_in: built when missing (below)
        ctx.check((ctx.root / d).is_dir(), f"{d} missing")
    for m in models(fr):
        if ctx.mode != "run" and m in fr.standins and not (ctx.models() / m).is_dir():
            ctx.say(f"{m}: not trained yet (the val stage trains it): {fr.standins[m]} stands in for its checks")
            continue
        st, msg = S.model_done_mod().status(ctx.models() / m)
        ctx.check(st == 0, msg)
    venv, _u = read_env(fr, fr.val, test=False)
    for m, run in fr.val_refs.items():
        cf, sm = ctx.run_dir(run) / "config.json", ctx.run_dir(run) / "summary.json"
        if not ctx.check(cf.is_file() and sm.is_file(), f"runs/{run}: the val read standing in for {m} is missing"):
            continue
        c, s = json.loads(cf.read_text(encoding="utf-8")), json.loads(sm.read_text(encoding="utf-8"))
        ctx.check(c.get("model") in (f"data/models/{m}", f"data/models/{fr.standins.get(m, m)}")
                  and c.get("device") == "cuda", f"{run}: model or device")
        for k in ("FACES_DIR", "DETR_DIR", "LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "NSCALE"):
            ctx.check(c["env"].get(k) == venv.get(k), f"{run}: {k} {c['env'].get(k)!r}, the val stage reads "
                                                       f"{venv.get(k)!r}")
        GP.holds(ctx, s.get("gold_parse", "v0"), [fr.val.code], f"{run}'s score")   # summary: missing = v0
        ctx.say(f"{run}: F1 {s['sign']['f1']:.4f} ({m}'s rehearsal stand-in)")


def present(ctx: Ctx, fr: FirstRead, m: str) -> str:
    """M, or before the val stage has trained it (a rehearsal or a plan), the model standing in for it."""
    if (ctx.models() / m).is_dir() or m not in fr.standins:
        return m
    if ctx.mode == "run":
        ctx.stop(f"{m} is not trained: the val stage {fr.stage.job} trains it, and this job runs after it")
    return fr.standins[m]


# ---- the val stage ---------------------------------------------------------------------------------------------------
def check_stage(ctx: Ctx, fr: FirstRead) -> dict:
    """The val stage's verdict file: its card and spec, no rule-6 flag, a verdict the spec names, the reader it chose
    (the same in the verdict and in its detail), the spread it measured (at least the floor) and its val difference.
    Before the stage has run (a rehearsal or a plan) a stand-in: the model of record, the spread at its floor."""
    ctx.head(f"the val stage: {(rel := JK.job_verdict(fr.stage.job, lambda r: ctx.path(r).is_file(), ctx.root))}")
    f = ctx.path(rel)     # its key's, else its name's; where the archive keeps it (logs/archive/<yyyy-mm>/)
    if not f.is_file():
        if ctx.mode == "run":
            ctx.stop(f"{f.name} missing: this job reads the test set only after the val stage {fr.stage.job} has "
                     "chosen its reader (queue it after that job)")
        ctx.standin(f"the val stage has not run: stand-in choice {fr.control} (the model of record), sigma "
                    f"{fr.sigma_floor} (the floor), val difference 0")
        return {"file": None, "sha1": None, "verdict": None, "chosen": fr.control, "sigma": fr.sigma_floor,
                "sigma_measured": None, "val_gain": 0.0, "standin": True}
    try:
        v = OD.JobVerdict.read(f).as_dict()
    except OD.RecordError as e:
        ctx.stop(f"{f.name}: {e}")
        v = {}
    if fr.stage.kind == "trunk":        # a trunk stage (I-404): its period's state chooses the reader
        return PD.trunk_stage(ctx, fr, f, v, check_stage_reads)
    choices = dict(fr.stage.choices)
    det = (v.get("verdicts") or {}).get(fr.period) or {}
    ctx.check(v.get("card") == fr.card and v.get("spec") == fr.stage.spec
              and JK.job_id(str(v.get("job")), ctx.root) == JK.job_id(fr.stage.job, ctx.root),
              f"{f.name}: card {v.get('card')}, spec {v.get('spec')}, job {v.get('job')}: not {fr.card}'s val stage "
              f"{fr.stage.spec}")
    ctx.check(v.get("rule6_flags") == 0, f"{f.name}: {v.get('rule6_flags')} rule-6 flag(s): the val stage's verdict is "
              "held until they are explained (and the stage re-run), so the test set is not touched")
    ctx.check(v.get("verdict") in choices, f"{f.name}: verdict {v.get('verdict')!r}, not one the spec names "
              f"({', '.join(choices)})")
    chosen = choices.get(v.get("verdict"))
    ctx.check(det.get("chosen") == chosen, f"{f.name}: verdicts.{fr.period}.chosen {det.get('chosen')!r}, the verdict "
              f"{v.get('verdict')!r} chooses {chosen!r}")
    for k in ("sigma_used", "sigma_measured", "mean_d"):
        ctx.check(isinstance(det.get(k), (int, float)), f"{f.name}: verdicts.{fr.period}.{k} missing")
    sigma = det.get("sigma_used")
    if isinstance(sigma, (int, float)):
        ctx.check(sigma >= fr.sigma_floor, f"{f.name}: sigma_used {sigma} below the floor {fr.sigma_floor}")
    check_stage_reads(ctx, fr, v.get("runs") or [])
    out = {"file": f"logs/{f.name}", "sha1": _sha1(f), "verdict": v.get("verdict"), "chosen": chosen,
           "sigma": sigma, "sigma_measured": det.get("sigma_measured"), "val_gain": det.get("mean_d"),
           "val_half": det.get("half"), "line": v.get("line"), "standin": False}
    ctx.say(f"{v.get('verdict')}: the headline's reader {chosen}; sigma measured {det.get('sigma_measured')}, used "
            f"{sigma}; val difference (the readers' mean - {fr.control}) {det.get('mean_d')}")
    return out


STAGE_READ_KEYS = PD.STAGE_READ_KEYS


def check_stage_reads(ctx: Ctx, fr: FirstRead, runs: list[str]) -> None:
    """The val reads the val stage's choice rests on (its verdict's runs, <val prefix>-<model>): one per model that
    reads the test set, each of that model, on cuda, with the val inputs and the decode the test reads use."""
    venv, _u = read_env(fr, fr.val, test=False)
    for m in models(fr):
        r = f"{fr.val.prefix}-{m}"
        if not ctx.check(r in runs, f"the val stage's verdict lists no read {r} (its runs: {', '.join(runs)})"):
            continue
        cf = ctx.run_dir(r) / "config.json"
        if not ctx.check(cf.is_file(), f"runs/{r}/config.json missing (the val stage's read of {m})"):
            continue
        c = OD.RunConfig.read(cf).as_dict()
        ctx.check(c.get("model") == f"data/models/{m}" and c.get("device") == "cuda", f"{r}: model or device")
        PD.stage_read_env(ctx, fr, r, c.get("env", {}), venv)
    ctx.say(f"the val stage's reads: {', '.join(f'{fr.val.prefix}-{m}' for m in models(fr))} (inputs and decode "
            "as the test reads)")


def own_runs(fr: FirstRead) -> set[str]:
    return {run_name(fr.test, m, fr.run_tag) for m in (fr.control, *fr.readers)}


def _with_versions(museum: str | None, text: str | None) -> AbstractContextManager[None]:
    """A context manager: the lineage guard's versions set for a check, then restored."""
    import contextlib

    @contextlib.contextmanager
    def cm() -> Generator[None]:
        old = (E.MUSEUM_TWINS, E.LINEAGE_TEXT_COPIES, E._MUSEUM_TWINS, E._MUSEUM_COVERED)
        try:
            if museum:
                E.MUSEUM_TWINS, E._MUSEUM_TWINS, E._MUSEUM_COVERED = museum, None, None
            if text:
                E.LINEAGE_TEXT_COPIES = text
            yield
        finally:
            E.MUSEUM_TWINS, E.LINEAGE_TEXT_COPIES, E._MUSEUM_TWINS, E._MUSEUM_COVERED = old
    return cm()


def guard_overrides(ctx: Ctx, fr: FirstRead, model_dir: Path) -> dict[str, dict]:
    """{version label: {hit: [tablets]}} the override passes for MODEL_DIR on the test set, per guard version; a
    refusal WITH the override stops the job."""
    ids = S.frozen()[fr.test.code]
    apart = _p(ctx, fr.apart)
    out = {}
    for label, museum, text in (("in force", None, None), *fr.guard_versions):
        with _with_versions(museum, text):
            bare = E.lineage_problem(model_dir, ids, unknown_ok=False, apart=False)
            why = E.lineage_problem(model_dir, ids, unknown_ok=False, apart=apart)
            rec = E.lineage_apart_record(model_dir, ids, apart)
        ctx.check(why is None, f"{model_dir.name} on {fr.test.code} ({label}) with LINEAGE_APART: {why}")
        ctx.say(f"{model_dir.name} on {fr.test.code} ({label}): without the override "
                + ("refused" if bare else "passes") + "; with it passes, overriding "
                + (", ".join(f"{i} ({'/'.join(t)})" for i, t in rec["overridden"].items()) or "nothing"))
        out[label] = rec["overridden"]
    return out


def check_guards(ctx: Ctx, fr: FirstRead) -> dict:
    """The LM guard on both sets (the pinned read env), the lineage guard on val (plain) and on test (the override,
    every version). A reader the val stage has not trained yet is checked through its stand-in (FirstRead.standins: the
    seed it repeats, the same data dirs); the run checks the reader itself."""
    ctx.head("the LM guard and the lineage guard")
    from cuneiform.reader import decode as D
    frz = S.frozen()
    f = ctx.path(fr.lm)
    out = {}
    if ctx.check(f.is_file(), f"{fr.lm} missing"):
        lm = D.SignLM.load(str(f))
        venv, _u = read_env(fr, fr.val, test=False)
        for code in (fr.val.code, fr.test.code):
            why, how = E.lm_read_problem(lm, frz[code], str(f), near_copies=venv.get("NEAR_COPIES"),
                                         same_object=venv.get("LM_SAME_OBJECT"))
            ctx.check(why is None, f"{fr.lm} on {code}: {why}")
            ctx.say(f"{Path(fr.lm).name} on {code}: " + ("passes " + how if why is None else "REFUSED"))
        del lm
    for m in models(fr):
        mm = present(ctx, fr, m)
        md = ctx.models() / mm
        if mm != m:
            ctx.say(f"{m}: not trained yet: {mm} stands in (the same data dirs)")
        lw = E.lineage_problem(md, frz[fr.val.code], unknown_ok=False, apart=False)
        ctx.check(lw is None, f"{m} on {fr.val.code}: {lw}")
        out[m] = guard_overrides(ctx, fr, md)
    return out


def load_audits(ctx: Ctx, fr: FirstRead) -> list[tuple[str, dict]]:
    """The leakage audits, each row with its kind: a row that names none takes the kind its spec entry states (an
    audit of one kind of pair, e.g. the partial duplicates of near-copies v6); one with neither stops (rule 4)."""
    out = []
    for label, rel, kind in fr.audits:
        f = E.data_dir() / rel
        if not ctx.check(f.is_file(), f"{f} missing: the leakage audit ({label})"):
            return []
        a = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for r in a["rows"]:
            if "kind" not in r and kind is None:
                ctx.stop(f"{rel}: a row ({r.get('eval')} ~ {r.get('other')}) names no kind and the spec states none")
                return []
            rows.append(r if "kind" in r else {**r, "kind": kind})
        out.append((label, {**a, "rows": rows}))
    return out


def recompute_apart(ctx: Ctx, fr: FirstRead, overrides: dict) -> dict[str, list[str]]:
    """{tablet: [why]}: the audits through each reader's lineage and the LM (catchup.apart_for, lineage warnings
    included), the audits' links through the lineage computed from the lineage itself as well (an audit lists only the
    models that existed when it ran: testread.apart_for's rule), I-474's (cleansubset.read_apart: the same-object
    records each reader's lineage or the LM trained on, and I-474's set-apart list for the lineage; an input it cannot
    tell stops, ValueError), and every tablet a lineage-guard override concerns."""
    audits = load_audits(ctx, fr)
    if not audits:
        return {}
    ids = set(S.frozen()[fr.test.code])
    out: dict[str, list[str]] = {}
    for m in models(fr):
        mm = present(ctx, fr, m)
        for t, why in [*CU.apart_for(fr.test.code, mm, fr.lm, audits, ctx.models(), lineage=True).items(),
                       *CL.read_apart(ids, ctx.models() / mm, fr.lm).items()]:
            out.setdefault(t, []).extend(f"{m}: {w}" for w in why)
        ex = E.lineage_exposure(ctx.models() / mm)
        trained = set().union(set(), *ex["trained"].values())
        for label, a in audits:
            for r in a["rows"]:
                if r["eval"] in ids and mm not in r["models"] and r["other"] in trained:
                    out.setdefault(r["eval"], []).append(f"{m}: {label}: {r['kind']} {r['other']} via lineage of {mm} "
                                                         "(computed)")
    for m, per in overrides.items():
        for label, hits in per.items():
            for i, ts in hits.items():
                for t in ts:
                    out.setdefault(t, []).append(f"{m}: lineage guard ({label}) passes {i} through the override")
    for t, why in possible_twin_hits(ctx, fr).items():
        out.setdefault(t, []).extend(why)
    return out


def possible_twin_hits(ctx: Ctx, fr: FirstRead) -> dict[str, list[str]]:
    """{tablet: [why]}: the test tablets whose POSSIBLE twin (a hedged note's link, evalsets.museum_twins_possible of
    each file in fr.possible_twins, e.g. museum twins v7 of I-320) a reader's lineage trained on. The lineage guard
    does not read possible links, so the recomputation adds them here."""
    out: dict[str, list[str]] = {}
    ids = set(S.frozen()[fr.test.code])
    for label, twins_file in fr.possible_twins:
        poss = E.museum_twins_possible(twins_file)
        for m in models(fr):
            mm = present(ctx, fr, m)
            ex = E.lineage_exposure(ctx.models() / mm)
            trained = E.read_ids(set().union(set(), *ex["trained"].values()))
            for t in sorted(ids):
                for o in sorted(poss.get(t, set()) & trained):
                    out.setdefault(t, []).append(f"{m}: {label}: possible twin {o} in the lineage of {mm}")
    return out


def check_apart(ctx: Ctx, fr: FirstRead, overrides: dict) -> set[str]:
    ctx.head("the frozen report-apart list against a recomputation")
    fz = _ids(ctx, fr.apart)
    st = _ids(ctx, fr.stated)
    ctx.check(fz <= st, f"{fr.stated} does not hold all of {fr.apart}")
    ctx.check(fz <= set(S.frozen()[fr.test.code]), f"{fr.apart} names tablets outside {fr.test.code}")
    rc = recompute_apart(ctx, fr, overrides)
    miss = sorted(set(rc) - fz)
    ctx.check(not miss, f"the recomputation finds {miss}, which {fr.apart} does not hold: an audit or a guard changed "
                        "since the list was frozen; re-freeze it (a new folder) and re-check the job")
    readme = _p(ctx, fr.apart).parent / "README.json"
    why = json.loads(readme.read_text(encoding="utf-8"))["apart"] if readme.is_file() else {}
    ctx.check(set(why) == fz, f"{readme.name}: reasons for {sorted(set(why) ^ fz)} missing or extra")
    for t in sorted(fz):
        ctx.say(f"  {t}: {why.get(t, '?')}" + (" [recomputed]" if t in rc else " [named]"))
    ctx.say(f"stated (sensitivity only): {' '.join(sorted(st - fz)) or '-'}")
    return fz


# ---- reads -----------------------------------------------------------------------------------------------------------
def _scored(ctx: Ctx, run: str, model: str, env: dict, code: str) -> bool:
    cf, sm = ctx.run_dir(run) / "config.json", ctx.run_dir(run) / "summary.json"
    if not (cf.is_file() and sm.is_file()):
        return False
    c, s = json.loads(cf.read_text(encoding="utf-8")), json.loads(sm.read_text(encoding="utf-8"))
    return (c.get("model") == f"data/models/{model}" and s.get("gold_parse") == A.GOLD_PARSE
            and all(c["env"].get(k) == env.get(k) for k in ("FACES_DIR", "DETR_DIR", "LM_PATH", "LM_ALPHA", "LM_BETA",
                                                            "LM_BLANK", "LINEAGE_APART"))
            and set(s["sign"]["per_tablet"]) <= set(S.frozen()[code]))


def read(ctx: Ctx, fr: FirstRead, s: SetIn, model: str, test: bool, standin: str) -> str:
    """One read of S with MODEL (face_infer RESUME=1), scored; returns the run whose numbers are used (the stand-in
    when rehearsing)."""
    run = run_name(s, model, fr.run_tag)
    ctx.head(f"read {run}")
    env, unset = read_env(fr, s, test)
    if not (s.legacy and "envelope" in FF.LEGACY[s.legacy].off):    # the envelope read (I-329; always on, I-338)
        env.update(S.envelope_inputs(ctx, s.code, s.source))
    if _scored(ctx, run, model, env, s.code):
        ctx.say(f"{run}: read and scored: resumed (not re-read)")
    else:
        ctx.run([*FACE_INFER, f"data/models/{model}", s.source, run], env, unset,
                writes=f"runs/{run} (a GPU read)", what=f"face_infer {run}")
        ctx.run(["-c", "import sys; sys.path.insert(0, 'src'); from cuneiform import runs; runs.score_run(sys.argv[1])",
                 run], writes=f"runs/{run}/summary.json", what=f"score {run}")
    if ctx.mode == "rehearse":
        ctx.say(f"stand-in for {run}: {standin}")
        return standin
    return run


def check_run(ctx: Ctx, fr: FirstRead, s: SetIn, run: str, model: str, standin: bool, test: bool) -> list[str]:
    """Model, device, crop route, sparse re-detection, gold parse and revision, every tablet, the override recorded
    (test). Returns the tablets at F1 0."""
    say = ctx.standin if standin else ctx.stop
    cf, smf = ctx.run_dir(run) / "config.json", ctx.run_dir(run) / "summary.json"
    if not ctx.check(smf.is_file() and cf.is_file(), f"runs/{run}: not scored"):
        return []
    c, sm = (CS.check_in_job(ctx, say, run, json.loads(cf.read_text(encoding="utf-8"))),   # committed code (I-393)
             json.loads(smf.read_text(encoding="utf-8")))
    if c.get("model") != f"data/models/{model}":
        say(f"{run}: model {c.get('model')}, not data/models/{model}")
    if c.get("device") != "cuda":
        say(f"{run}: read on {c.get('device')}")
    if (c.get("detr_inputs") or {}).get("sparse_redetect") is not True:
        say(f"{run}: the sparse faces were not re-detected")
    if (c.get("crop_route") or {}).get("route") != "saved":
        say(f"{run}: crop route {(c.get('crop_route') or {}).get('route')}, not saved")
    if c["env"].get("FACES_DIR") != s.faces_dir or c["env"].get("DETR_DIR") != s.detr_dir:
        say(f"{run}: read {c['env'].get('FACES_DIR')} / {c['env'].get('DETR_DIR')}, not {s.faces_dir} / {s.detr_dir}")
    if test:
        la = c.get("lineage_apart") or {}
        want = {} if standin else {i: sorted(t) for i, t in E.lineage_apart_record(
            ctx.models() / model, S.frozen()[fr.test.code], _p(ctx, fr.apart))["overridden"].items()}
        got = la.get("overridden") or {}
        lst = _ids(ctx, fr.apart)
        if la.get("sha1") != _sha1(_p(ctx, fr.apart)):
            say(f"{run}: config.json records no LINEAGE_APART with the frozen list's SHA-1 ({la.get('sha1')})")
        elif got != want or not all(set(t) <= lst for t in got.values()):
            say(f"{run}: the override passed {got}, the guard in process passes {want} (or a tablet off the list)")
        else:
            ctx.say(f"{run}: the override passed " + (", ".join(f"{i} ({'/'.join(t)})" for i, t in
                                                              la.get("overridden", {}).items()) or "nothing"))
    if sm.get("gold_parse") != A.GOLD_PARSE:
        say(f"{run}: gold parse {sm.get('gold_parse')}")
    if RU.summary_gold_revision(sm) != RU.GOLD_REVISION:
        say(f"{run}: gold revision {RU.summary_gold_revision(sm)}")
    pt = sm["sign"]["per_tablet"]
    ids = set(S.frozen()[s.code if not standin or not test else fr.val.code])
    cov = sm.get("coverage", {})
    if not set(pt) <= ids or len(pt) + cov.get("n_no_gold", 0) != len(ids) or cov.get("n_missing", 0):
        ctx.stop(f"{run}: scored {len(pt)} tablets of {len(ids)}")
    zero = sorted(p for p, v in pt.items() if v.get("f1", 0) == 0)
    g = sm["sign"]
    ctx.say(f"{run}: P {g['precision']:.4f} R {g['recall']:.4f} F1 {g['f1']:.4f} ({len(pt)} tablets); at F1 0: "
            + (" ".join(zero) or "none"))
    return zero


def f1_of(ctx: Ctx, run: str, drop: Collection[str] = frozenset()) -> float:
    import numpy as np
    c = _drop(CU.counts(ctx, run), drop)
    return float(PO.sign_f1(np.array([c[p] for p in sorted(c)], float)))


# ---- the test inputs -------------------------------------------------------------------------------------------------
def view_filter(fr: FirstRead) -> str | None:
    """The view filter the test reads use (always on since I-338; None under the test set's legacy override)."""
    env, _u = read_env(fr, fr.test, test=True)
    from .. import viewfilter as VF
    return VF.version(env)


def build_test_inputs(ctx: Ctx, fr: FirstRead) -> None:
    """The val set's rule, without gold: the detector on cuda over the views and the layout crops; the tablets with a
    CDLI photo (the frozen set's catalogue label "photo") keep the layout rule; the other views chosen by detector
    boxes; the sparse faces re-detected at 2x (the detector, on the recipe's REDETECT_DEVICE). Each step only when its output is
    missing."""
    b, t = fr.build, fr.test
    ctx.head(f"{t.code}'s inputs (no gold read)")
    vf = view_filter(fr)
    if not (ctx.root / b.layout_in / "faces.json").is_file():   # the layout crops under the view filter (I-338)
        ctx.run([*S.BUILD_CROPS, b.raw_source, Path(b.layout_in).name],
                {"PHOTOS": b.layout_photos, "QUALITY": "95", **({FF.LEGACY_ENV: fr.test.legacy} if fr.test.legacy
                                                                 else {})},
                writes=f"{b.layout_in} (the layout rule's crops" + (f", VIEW_FILTER={vf})" if vf else ")"),
                what=f"build_crops {Path(b.layout_in).name}")
    elif vf:
        bl = json.loads((ctx.root / b.layout_in / "faces.json").read_text(encoding="utf-8")).get("builder") or ""
        ctx.check(f"VIEW_FILTER={vf}" in bl, f"{b.layout_in} was built by {bl!r}, not with VIEW_FILTER={vf}: "
                                             "view_select's LAYOUT_IDS base must be a filtered layout set")
    for din, dout in ((b.views_in, b.views_out), (b.layout_in, b.layout_out)):
        DT.full_detection(ctx, din, dout, f"detector {din}")
    if not (ctx.root / t.faces_dir / "faces.json").is_file():
        ids = S.frozen()[t.code]
        lab = json.loads(_p(ctx, b.labels_file).read_text(encoding="utf-8"))["labels"]
        lay = sorted(p for p in ids if lab[p]["photo"] == "cdli")
        ctx.say(f"{len(lay)} {t.code} items with a CDLI photo keep the layout rule (catalogue label 'photo')")
        if ctx.live:
            (ctx.root / b.layout_ids).write_text(
                f"# {t.code} items with a CDLI photo: the layout rule (§83); written by {ctx.job} ({fr.card})\n"
                + "".join(f"{p}\n" for p in lay), encoding="utf-8", newline="\n")
            vr = ctx.run_dir(b.views_run)
            vr.mkdir(parents=True, exist_ok=True)
            OD.RunConfig.write(vr / "config.json", {
                "note": f"{fr.card}: names {t.code}'s eBL views crop folder for view_select.py select (views_run_crops)."
                        f" No model read these views: with VIEW_SCORE=detr they are scored by eBL detector boxes only "
                        f"({b.views_out}), as {fr.val.code}'s selection was.",
                "env": {"FACES_DIR": b.views_in}})
        else:
            ctx.say(f"(not written: {b.layout_ids}, runs/{b.views_run}/config.json)")
        ctx.run([*S.VIEW_SELECT, "select", b.raw_source.lstrip("_"), b.views_run, t.source.lstrip("_")],
                {"VIEW_SCORE": "detr", "LAYOUT_IDS": b.layout_ids, "BASE_FACES": b.layout_in,
                 "BASE_DETR": b.layout_out, **({FF.LEGACY_ENV: fr.test.legacy} if fr.test.legacy else {})},
                writes=f"{t.faces_dir}, {t.detr_plain}, runs/{t.source}",
                what="view_select select")
    else:
        ctx.say(f"{t.faces_dir}: selected already")
    if ctx.live:
        from .. import facecrops as FC
        m = FC.load_manifest(ctx.root / t.faces_dir)
        ctx.check(set(m["tablets"]) == set(S.frozen()[t.code]), f"{t.faces_dir} is not the frozen {t.code}")
        crops = {f.stem for f in (ctx.root / t.faces_dir).glob("*.jpg")}
        dets = {f.stem for f in (ctx.root / t.detr_plain).glob("*.json")}
        ctx.check(crops == dets, f"{t.faces_dir}: {len(crops ^ dets)} crops and detector files do not match")
    if (ctx.root / t.detr_dir / "redetect.json").is_file():
        ctx.say(f"{t.detr_dir}: re-detected already")
        DT.check_backend(ctx, t.detr_dir)
        return
    DT.redetect(ctx, [t.faces_dir, t.detr_plain], t.detr_dir, "sparse_redetect")
    if ctx.live:
        ctx.check((ctx.root / t.detr_dir / "redetect.json").is_file(), f"{t.detr_dir}/redetect.json missing")


# ---- the test stage --------------------------------------------------------------------------------------------------
def group_ids(ctx: Ctx, fr: FirstRead, g: Group, ids: set[str]) -> set[str]:
    kind, spec = g.ids_from.split(":", 1)
    if kind == "file":
        return ids - _ids(ctx, spec)
    key, val = spec.split("=", 1)
    lab = json.loads(_p(ctx, fr.build.labels_file).read_text(encoding="utf-8"))["labels"]
    return {p for p in ids if str(lab.get(p, {}).get(key)) == val}


def _tablet_f1(ctx: Ctx, run: str) -> dict[str, float]:
    sm = ODF.RunSummary.read(ctx.run_dir(run) / "summary.json").as_dict()
    return {p: v.get("f1", 0) for p, v in sm["sign"]["per_tablet"].items()}


ZERO_OTHER = .1     # rule 6: a tablet at F1 0 for one model that another reads above this (the trunk flow's zero_ctl)
PER_MODEL = (*OD.MODEL_AND_STAMP, "lineage_apart")   # what may differ between two models' reads (the stamp: when, which
#                                                     code; the model and what its lineage sets apart: ondisk)


def config_diff(ctx: Ctx, a: str, b: str) -> list[str]:
    """The config.json keys on which two reads of the test set differ beyond the model (the hits the lineage override
    passed are the model's own): a pair is made on one read env, inputs and pipeline (trunk.same_config's rule; an
    equivalent edges version is the same read: ondisk.config_differences)."""
    return OD.config_differences(ctx.run_dir(a) / "config.json", ctx.run_dir(b) / "config.json", PER_MODEL,
                                raw_accuracy=True)   # headline F1 pairs (ondisk.RAW_ACCURACY_NEUTRAL)


def test_stage(ctx: Ctx, fr: FirstRead, stage: dict) -> dict:
    """Every model reads the test set once; the checks, the wrong-tablet controls, the pairs against the control (all,
    without the frozen list, without the stated list), the two-seed mean, the seeds, the groups and every model's
    headline interval. SIGMA is the val stage's sigma_used."""
    t = fr.test
    sigma = stage["sigma"]
    used = {m: read(ctx, fr, t, m, test=True, standin=fr.val_refs[m]) for m in models(fr)}
    out: dict = {"runs": {m: run_name(t, m, fr.run_tag) for m in used}, "sigma": sigma, "flags": [], "pairs": {}}
    apart, stated = _ids(ctx, fr.apart), _ids(ctx, fr.stated)
    af, sf = _p(ctx, fr.apart).resolve(), _p(ctx, fr.stated).resolve()
    if ctx.mode == "plan":
        CU.wrong_tablet(ctx, used[fr.control])
        for m in fr.readers:
            CU.wrong_tablet(ctx, used[m])
            for lab, ex in (("all", None), ("apart", af), ("stated", sf)):
                env = {"SIGMA_SEED": str(sigma), **({"EXCLUDE": str(ex)} if ex else {})}
                ctx.run(["scripts/metrics/paired_ci.py", used[fr.control], used[m]], env, what=f"paired_ci {lab}")
        if len(fr.readers) == 2:        # one reader (one_seed): no seed pair
            ctx.run(["scripts/metrics/paired_ci.py", used[fr.readers[0]], used[fr.readers[1]]],
                    {"SIGMA_SEED": "0", "EXCLUDE": str(af)}, what="paired_ci seeds")
        return out
    standin = ctx.mode == "rehearse"
    if standin:
        ctx.say(f"REHEARSAL: the test reads' stand-ins are the {fr.val.code} reads (the test set is never opened)")
    zeros = {}
    for m, r in used.items():
        zeros[m] = check_run(ctx, fr, t, r, m, standin, test=True)
        wt = CU.wrong_tablet(ctx, r)
        out.setdefault("wrong_tablet", {})[m] = wt
        if wt and wt[1] >= wt[0] - fr.rule6_wrong_tablet:
            out["flags"].append(f"{r}: wrong-tablet F1 {wt[1]:.3f} within {fr.rule6_wrong_tablet} of {wt[0]:.3f}")
    if not standin:
        for m in fr.readers:
            diff = config_diff(ctx, used[fr.control], used[m])
            if diff:
                out["flags"].append(f"{used[m]} was read with other settings than {used[fr.control]}: {diff}")
    tf = {m: _tablet_f1(ctx, used[m]) for m in used}
    for m in used:
        z = sorted(p for p in zeros[m] if any(tf[o].get(p, 0) > ZERO_OTHER for o in used if o != m))
        if z and not standin:
            out["flags"].append(f"{used[m]}: {len(z)} tablet(s) at F1 0 that another model reads above {ZERO_OTHER}: "
                                f"{' '.join(z[:8])}")
    ctl = CU.counts(ctx, used[fr.control])
    arms = {m: CU.counts(ctx, used[m]) for m in fr.readers}
    for lab, ex, drop in (("all", None, set()), ("without_apart", af, apart), ("without_stated", sf, stated)):
        ctx.say(f"== {t.code}, {lab.replace('_', ' ')} (sigma {sigma:.4f})")
        rows = []
        for m in fr.readers:
            env = {"SIGMA_SEED": str(sigma), **({"EXCLUDE": str(ex)} if ex else {})}
            ctx.run(["scripts/metrics/paired_ci.py", used[fr.control], used[m]], env,
                    what=f"paired_ci {used[fr.control]} {used[m]} ({lab})")
            _v, d, half = WP.gate(_drop(ctl, drop), _drop(arms[m], drop), sigma)
            rows.append({"reader": m, "d": round(d, 4), "lo": round(d - half, 4), "hi": round(d + half, 4),
                         "f1": round(f1_of(ctx, used[m], drop), 4), "gate": _v})
        d, half = mean_gate(_drop(ctl, drop), [_drop(arms[m], drop) for m in fr.readers], sigma)
        mean = {"d": round(d, 4), "lo": round(d - half, 4), "hi": round(d + half, 4),
                "f1_control": round(f1_of(ctx, used[fr.control], drop), 4), "n": len(_drop(ctl, drop))}
        out["pairs"][lab] = {"seeds": rows, "mean": mean}
        for r in rows:
            ctx.say(f"  {r['reader']}: F1 {r['f1']:.4f}; - {fr.control} {r['d']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
        ctx.say(f"  mean of the seeds - {fr.control} (F1 {mean['f1_control']:.4f}): {mean['d']:+.4f} "
                f"[{mean['lo']:+.4f}, {mean['hi']:+.4f}] (n {mean['n']})")
    PD.seed_pair(ctx, fr, out, (used, af, standin),
                 lambda: f1_of(ctx, used[fr.readers[1]], apart) - f1_of(ctx, used[fr.readers[0]], apart))
    vgain = stage["val_gain"]
    tg = out["pairs"]["without_apart"]["mean"]["d"]
    out["val_test_gap"] = round(tg - vgain, 4)
    if abs(tg - vgain) > fr.rule6_val_test_gap and not standin:
        out["flags"].append(f"the readers' mean - {fr.control} on {t.code} {tg:+.4f} is {tg - vgain:+.4f} from the "
                            f"val stage's {vgain:+.4f} (> {fr.rule6_val_test_gap})")
    ids = set(ctl) - apart
    gr = {}
    for g in fr.groups:
        gi = group_ids(ctx, fr, g, ids) if not standin else ids
        ctx.check(bool(gi), f"group {g.name} ({g.ids_from}) is empty: a mistyped label?")
        row = {"n": len(gi)}
        for m in models(fr):
            row[m] = round(f1_of(ctx, used[m], set(ctl) - gi), 4) if gi else None
        gr[g.name] = row
        ctx.say(f"  group {g.name} (n {len(gi)}): " + ", ".join(f"{m} {row[m]}" for m in models(fr)))
    out["groups"] = gr
    out["decision"] = decide(out["pairs"]["without_apart"]["seeds"], out["pairs"]["without_apart"]["mean"])
    hl = {}
    for m in models(fr):
        for lab, drop in (("all", set()), ("without_apart", apart)):
            f, lo, hi = f1_interval(_drop(CU.counts(ctx, used[m]), drop))
            wlo, whi = widen(f, lo, hi, sigma)
            hl.setdefault(m, {})[lab] = {"f1": round(f, 4), "lo": round(wlo, 4), "hi": round(whi, 4),
                                         "lo_tablets": round(lo, 4), "hi_tablets": round(hi, 4)}
        w = hl[m]["without_apart"]
        ctx.say(f"  {m}: F1 {w['f1']:.4f} [{w['lo']:.4f}, {w['hi']:.4f}] without the list (tablets alone "
                f"[{w['lo_tablets']:.4f}, {w['hi_tablets']:.4f}], sigma {sigma:.4f}); all {hl[m]['all']['f1']:.4f}")
    out["headline"] = hl
    return out


def verdict_line(fr: FirstRead, res: dict, stage: dict) -> tuple[str, str]:
    p = res["pairs"]["without_apart"]
    m = p["mean"]
    chosen = stage["chosen"]
    v = headline_verdict(chosen, fr.control, res["decision"], res["flags"])
    h = res["headline"][chosen]["without_apart"]
    seeds = "; ".join(f"{r['reader']} F1 {r['f1']:.4f}, {r['d']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                      for r in p["seeds"])
    return v, (f"VERDICT {fr.card}: {v}: {fr.test.code} without the {len(_ids_static(fr))} report-apart tablets, "
               f"{chosen} (the val stage's {stage['verdict'] or 'stand-in'}) F1 {h['f1']:.4f} [{h['lo']:.4f}, "
               f"{h['hi']:.4f}]; the readers' mean - {fr.control} (F1 {m['f1_control']:.4f}) {m['d']:+.4f} "
               f"[{m['lo']:+.4f}, {m['hi']:+.4f}] ({res['decision']}; sigma {res['sigma']:.4f}); " + seeds)


def _ids_static(fr: FirstRead) -> set[str]:
    from cuneiform.paths import repo_files as BF
    return set(BF.resolve_argument(S.LIB_ROOT / fr.apart, S.LIB_ROOT).read_text(encoding="utf-8").split())


def noted_duplicates(ctx: Ctx, fr: FirstRead) -> dict:
    """For the write-up (descriptive; never a decision, never gold): the test tablets off the frozen list whose eBL
    note names a museum number (numbers_v3, note mode, key rule v3b) held by a model's lineage (each model that reads
    the test set, or its stand-in) or by the LM's sources less its exclusions. Duplicates under
    the .8 copy bar that no list holds; the write-up gives their count."""
    from cuneiform.reader import decode as D
    if not fr.notes_glob:
        return {}
    ids = set(S.frozen()[fr.test.code]) - _ids(ctx, fr.apart)
    notes = {}
    for f in sorted(E.data_dir().glob(fr.notes_glob)):
        for x in json.loads(f.read_text(encoding="utf-8")).get("fragments", []):
            if x.get("_id") in ids:
                n = x.get("notes")
                notes[x["_id"]] = (n.get("text") or "") if isinstance(n, dict) else str(n or "")
    ctx.check(bool(notes), f"{fr.notes_glob}: no eBL record of a {fr.test.code} tablet")
    held = set()
    for m in models(fr):
        held |= set().union(*E.lineage_exposure(ctx.models() / present(ctx, fr, m))["trained"].values())
    lm = D.SignLM.load(str(ctx.path(fr.lm)))
    held |= E.lm_source_ids(lm.build) - set(lm.excluded)
    del lm
    by_key: dict[str, set[str]] = {}
    for i in held:
        for _a, _b, k in E.numbers_v3(i.replace(".", " ", 1), mode="field", rule="v3b"):
            if k:
                by_key.setdefault(k, set()).add(i)
    out = {}
    for t, txt in sorted(notes.items()):
        own = {k for _a, _b, k in E.numbers_v3(t.replace(".", " ", 1), mode="field", rule="v3b") if k}
        hit = sorted({i for _a, _b, k in E.numbers_v3(txt, mode="note", rule="v3b") if k and k not in own
                      for i in by_key.get(k, ())})
        if hit:
            out[t] = hit
    ctx.say(f"write-up count: {len(out)} {fr.test.code} tablets off the list whose eBL note names a number held by a "
            f"reader's lineage or the LM (under the .8 copy bar; not set apart): "
            + "; ".join(f"{t} ~ {', '.join(v[:3])}" for t, v in list(out.items())[:8]) + (" ..." if len(out) > 8 else ""))
    return {"n": len(out), "tablets": out, "of": len(notes)}


def code_state() -> dict:
    """The code's own checkout (S.LIB_ROOT): HEAD and whether the job's files differ from it. A failed git call stops
    the job with git's reason (I-446: it gave commit None and dirty False, so check_code passed a checkout it could
    not read)."""
    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=S.LIB_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as e:
            raise CS.CommitUnknown(f"git {' '.join(a[:2])} in {S.LIB_ROOT}: "
                                   f"{(getattr(e, 'stderr', None) or str(e)).strip()[:300]}") from None
    return {"root": str(S.LIB_ROOT), "commit": CS.commit(S.LIB_ROOT, short=False),
            "dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS))}


# the code a test read runs or is judged with: uncommitted changes there stop the job before its inputs are built
# (a study script elsewhere under scripts/ does not)
CODE_PATHS = ("src", "scripts/recog", "scripts/metrics", "scripts/data", "scripts/ext",
              "scripts/studies/face_swap_check.py", "jobs/specs", "benchmark")
PREREG_CODE = ("src/cuneiform/jobs/firstread.py", "src/cuneiform/jobs/catchup.py", "src/cuneiform/jobs/steps.py",
               "src/cuneiform/evalsets.py", "src/cuneiform/runs.py", "src/cuneiform/atf.py",
               "scripts/metrics/seed_gate.py", "scripts/metrics/paired_ci.py", "src/cuneiform/widened_pairs.py",
               "scripts/recog/face_infer.py", "src/cuneiform/face_read.py", "src/cuneiform/face_read_inputs.py")
# widened_pairs: the seed gate's code since I-527 (was seed_gate.py's); face_read, face_read_inputs: face_infer's since
# I-527 (the script is its command line)


def check_code(ctx: Ctx) -> None:
    """Before any build or read: the code checkout holds no uncommitted change to the code a test read runs (the
    pre-registration records its commit)."""
    cs = code_state()
    ctx.check(not cs["dirty"], f"the code checkout {cs['root']} has uncommitted changes under "
              f"{', '.join(CODE_PATHS)}: commit before the test read")


def prereg(fr: FirstRead, path: str, stage: dict, weights: dict | None = None) -> dict:
    """What the test read is judged by, fixed before its first read: the spec, the val stage's spec, the flow and the
    scripts it computes with (SHA-1s), the frozen lists, every threshold, and the val stage's verdict (its file's
    SHA-1, the reader it chose and the spread)."""
    files = {rel: _sha1(S.LIB_ROOT / rel) for rel in (path, fr.stage.spec, *PREREG_CODE)}
    from cuneiform.paths import repo_files as BF
    for rel in (fr.apart, fr.stated):
        files[rel] = _sha1(BF.resolve_argument(S.LIB_ROOT / rel, S.LIB_ROOT))
    if stage.get("file"):
        files[stage["file"]] = stage["sha1"]
    files.update(weights or {})                 # {data/models/<m>/face.pt: SHA-1} of every model that reads
    rules = {k: getattr(fr, k) for k in ("sigma_floor", "rule6_seed_gap_test", "rule6_wrong_tablet",
                                         "rule6_val_test_gap")}
    rules.update({"zero_other": ZERO_OTHER, "chosen": stage["chosen"], "sigma": stage["sigma"],
                  "val_gain": stage["val_gain"], "control": fr.control, "readers": list(fr.readers)})
    return {"card": fr.card, "files": files, "rules": rules}


def check_prereg(ctx: Ctx, fr: FirstRead, path: str, stage: dict) -> None:
    """Before the first test read: write logs/<job>.prereg.json; on a relaunch, stop unless the spec, the code, the
    lists and the val stage's verdict are exactly those it holds (no rule changes after test numbers may have been
    seen)."""
    ctx.head("pre-registration (before the first test read)")
    weights = {}
    for m in models(fr):
        w = ctx.models() / present(ctx, fr, m) / "face.pt"
        if ctx.check(w.is_file(), f"{w} missing"):
            weights[f"data/models/{m}/face.pt"] = _sha1(w)
    now = prereg(fr, path, stage, weights)
    f = ctx.root / "logs" / f"{ctx.job}.prereg.json"
    if not f.is_file():
        begun = sorted(r for r in own_runs(fr) if ctx.run_dir(r).is_dir() and any(ctx.run_dir(r).iterdir()))
        ctx.check(not begun, f"{f.name} is missing but test reads exist ({', '.join(begun)}): the rules cannot be "
                  "fixed again after test numbers may have been seen (restore the file, or explain and write up)")
    if f.is_file():
        old = json.loads(f.read_text(encoding="utf-8"))
        diff = sorted(k for k in set(old["files"]) | set(now["files"]) if old["files"].get(k) != now["files"].get(k))
        ctx.check(not diff and old["rules"] == now["rules"], f"{f.name}: the spec, code or lists changed since the "
                  f"pre-registration ({diff or 'rules'}): the test read is judged only by what was fixed before it")
        ctx.say(f"{f.name}: unchanged since {old.get('written')}")
        return
    now.update(code_state())
    now["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    ctx.check(not now["dirty"], f"the code checkout {now['root']} has uncommitted changes under "
              f"{', '.join(CODE_PATHS)}: commit before the test read")
    if ctx.live:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
    ctx.say(f"pre-registered: {len(now['files'])} files, commit {now['commit']}" + ("" if ctx.live else " (not written)"))


def run(fr: FirstRead, ctx: Ctx, path: str) -> dict | None:
    header(ctx, fr, path)
    if FF.get(E.LINEAGE_APART_ENV):
        ctx.stop(f"{E.LINEAGE_APART_ENV} is set in the shell that started the job: the guard checks without the "
                 "override would use it (unset it)")
    stage = check_stage(ctx, fr)
    check_code(ctx)
    check_recipe(ctx, fr)
    check_inputs(ctx, fr)
    ov = check_guards(ctx, fr)
    check_apart(ctx, fr, ov)
    if ctx.stops and ctx.mode == "run":
        raise Stop("; ".join(ctx.stops))
    noted = noted_duplicates(ctx, fr) if ctx.mode != "plan" else {}
    build_test_inputs(ctx, fr)
    check_prereg(ctx, fr, path, stage)
    if ctx.stops and ctx.mode == "run":
        raise Stop("; ".join(ctx.stops))
    res = test_stage(ctx, fr, stage)
    if ctx.mode == "plan":
        ctx.run(["scripts/studies/face_swap_check.py", "reads", *res["runs"].values()], what="face_swap_check")
        return None
    if ctx.mode == "rehearse":
        v, line = verdict_line(fr, res, stage)
        ctx.say(f"REHEARSAL (stand-ins: the val reads; this tests the pipeline, it is no result): {line}")
        return {"stage": stage, "test": res}
    ctx.head("the swap check over the test reads")
    ctx.run(["scripts/studies/face_swap_check.py", "reads", *res["runs"].values()], what="face_swap_check")
    v, line = verdict_line(fr, res, stage)
    ctx.head("verdict")
    ctx.say(line)
    out = {"card": fr.card, "job": ctx.job, "spec": path, "verdict": v, "line": line, "stage": stage, "test": res,
           "noted_duplicates": noted, "apart": sorted(_ids(ctx, fr.apart)),
           "stated": sorted(_ids(ctx, fr.stated) - _ids(ctx, fr.apart)),
           "proposals": proposals(fr, res, stage, _ids(ctx, fr.apart)),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    kept, refused = RC.split_proposals(out["proposals"]["reads_of_record"])   # superseded while it ran (I-325)
    out["proposals"]["reads_of_record"] = kept
    if refused:
        out["proposals"]["refused"] = refused
        ctx.say("refused proposals (a superseded set): " + "; ".join(refused.values()))
    out["code"] = code_state()
    f = ctx.root / "logs" / f"{ctx.job}.verdict.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    OD.LibraryVerdict.write(f, out)
    ctx.say(f"verdict written: logs/{f.name} (the job edits no tracked file)")
    return out


def proposals(fr: FirstRead, res: dict, stage: dict, apart: set[str]) -> dict:
    """The write-up's proposals (the job edits no tracked file; rule 7 comes first): the README row and the
    reads_of_record entry of the reader the val stage chose, and NA's model of record when that reader is not the
    control (the recipe's MODEL moves only after the rule-7 review and the write-up)."""
    chosen = stage["chosen"]
    h = res["headline"][chosen]["without_apart"]
    out = {"readme_row": fr.readme_row, "headline_model": chosen,
           "reads_of_record": {fr.test.code: {
               "run": res["runs"][chosen], "model": chosen, "lm": fr.lm, "role": "headline",
               "decode": f"the {fr.period} read recipe ({fr.card})", "report_apart": sorted(apart),
               "since": "<the write-up date>", "finding": "<the write-up's finding>"}},
           "headline": h,
           "readme_row_filled": fr.readme_row.format(model=chosen, f1=f"{h['f1']:.3f}", lo=f"{h['lo']:.3f}",
                                                     hi=f"{h['hi']:.3f}",
                                                     n=res["pairs"]["without_apart"]["mean"]["n"])}
    if chosen != fr.control:
        out["recipe_model"] = {fr.period: f"data/models/{chosen}"}
    return out


def main_run(fr: FirstRead, ctx: Ctx, path: str) -> int:
    from .job import rehearse_report
    try:
        out = run(fr, ctx, path)
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    if ctx.mode == "rehearse":
        return rehearse_report(ctx)
    if ctx.mode == "plan":
        for c in ctx.cmds:
            ctx.say(f"PLAN {c.key()}")
        ctx.say(f"PLAN: {len(ctx.cmds)} commands; sigma shown at its floor {fr.sigma_floor} (the val stage's sigma_used at run "
                f"time)")
        return int(bool(ctx.stops))
    if out is None:
        return 1
    ctx.say("JOB_DONE")
    return 0
