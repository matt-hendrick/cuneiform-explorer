"""A chosen model's test reads, paired with the period's model of record (IDEAS I-079): the fourth flow of the job
library, beside the comparison job (job.py), the catch-up reads (catchup.py) and a period's first test read
(firstread.py). A spec file defines TESTREAD = TestRead(...) and runs as a job
(`python -m cuneiform.jobs SPEC --job NAME [--rehearse | --plan]`).

The model under test (the ARM) was chosen on val. The test read reports; it does not choose. Per row (one headline test
set of a period), in order; each step resumes from what exists, and a failed check stops with no JOB_DONE (rule 4):
  1. checks, no GPU: the recipe still says what the spec pinned (a moved model of record or setting stops: the lead
     re-checks the job); the SHA-1s of the models and LMs; the headline read of record (reg.py records --check); the
     inputs; the LM guard and the reader's own lineage guard for both models; the STRICT lineage guard for the arm
     (cuneiform.evalsets.lineage_hits: any tablet read, twin, near-copy, other record of the same object, checkpoint
     chosen on the set, or unknown part stops the row, unless the spec accepts that hit by name with its reason);
     the frozen report-apart lists against a recomputation; `reg.py diff CONTROL ARM --allow <the intended differences>`; whether the control's read of record
     can be REUSED (`recipe.py check` lists no deviation from the recipe, and it read the inputs the arm will read) or
     must be RE-READ, against what the spec states;
  2. inputs (CPU, and the detector on cuda), each only when missing: the forward version's source run, the crops under
     the view filter and the detector over them, the views chosen again under the filter, the envelope inputs, the
     sparse faces re-detected;
  3. reads (GPU): the control (re-read, or its read of record reused) and the arm, with one environment but the model;
     each read checked, with its wrong-tablet control and `recipe.py check` (only the stated deviations may differ);
  4. the pair: paired_ci CONTROL ARM on all tablets and without the report-apart tablets (both sides), widened for the
     training spread (SIGMA_SEED, the row's sigma); the numbers from widened_pairs.gate. Informational: the old read of
     record against the arm's read (the headline row's move, which mixes everything the recipe changed);
  5. the verdict per period, by the rule stated in the spec before any read: the arm becomes the period's model of
     record unless a row's interval lies wholly below 0 (a clear loss: a rule-6 surprise to explain before anything
     changes); any other rule-6 flag makes the period UNDECIDED until it is explained. `VERDICT <card>: ...`, and
     logs/<job>.verdict.json with the proposed reads_of_record entries and recipe models (the job edits no tracked
     file). Then JOB_DONE.

Rehearsal (context.py): every check runs; builds and reads are recorded, not run; each new read's stand-in is the
row's read of record (for a forward version, its base set's read), so the pairs run on one run against itself.
Report-apart lists: `cuneiform-test-reads freeze SPEC` writes them (per set, model and LM: catchup's rule,
with the audits' links through the model's lineage computed from the lineage itself, so a model trained after an audit
is covered; cuneiform.jobs.testapart).

An arm a later job trains (IDEAS I-404's test step: the specs are written and rehearsed before val has chosen the model)
is named as PENDING (cuneiform.jobs.pending.Pending) with a stand-in model and its predicted lineage: a rehearsal or a
plan checks the stand-in's files and the arm's predicted lineage (the strict guard, the ancestors), and leaves its
frozen report-apart lists to the pre-registration (`freeze` skips an arm not trained yet and says so); a run stops
unless the arm is trained, its face.pt SHA-1 pinned in the spec and its lists frozen. A near-copy named by the spec
(Row.named) is accepted by name whether the arm's lineage trains on it or holds it out (its val split), and its set
tablet is reported apart."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from cuneiform.errors import ConfigError
from cuneiform.paths import data_root as DR
from .. import evalsets as E
from .. import pooled as PO
from .. import ondisk as OD
from .. import ondisk_files as ODF
from .. import records as RC
from .. import widened_pairs as WP
from . import catchup as CU
from . import flowend as FE
from . import goldparse as GP
from . import pending as PD
from . import detector as DT
from . import steps as S
from . import viewcover as VC
from . import testapart as TA
from .context import Ctx, Stop
from . import spec as SP

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

LIB_ROOT = S.LIB_ROOT
# The gate tier of every test read (I-354, cuneiform.power): a model of record and the headline rows move, so the
# strict tier; the rule (the arm moves unless a row lies wholly below 0) is a confirmation of a choice made on val under
# that tier, not a choice of its own.
TIER = "adopt-headline"
HIT_KINDS = ("direct", "twins", "near", "same_object", "selected", "unknown", "unknown_near")


# ---- the spec --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Prep:
    """What a row's reads read, and how the job makes what is missing."""
    source: str                               # runs/<source>/tablets: the set's tablets (the read's source run)
    detr_dir: str                             # the boxes read: <plain>_up2 (the sparse faces re-detected)
    plain: tuple[str, str]                    # (crops, plain detector output) the sparse re-detection starts from
    faces_dir: str | None = None              # saved crops (FACES_DIR); None: cut live from the photo (LIVE_CROP v0)
    forward: bool = False                     # runs/<source> is made by python -m cuneiform.forward_versions prepare <code>
    from_frozen: bool = False                 # runs/<source> is made from the frozen set's ids when missing (an empty
    #   folder per tablet, `cuneiform-pending source CODE SOURCE`): a never-read set whose photos are not
    #   under data/img (IDEAS I-404: ur3-test2's, in data/train_ur3/photos)
    vf_build: tuple[str, str, str] | None = None   # (crops name, PHOTOS, QUALITY): build_crops.py under the view filter,
    #                                                then the detector on cuda over them (steps.vf_inputs)
    vs_build: tuple[str, str] | None = None   # (SRC, VIEWS_RUN): view_select.py select VIEW_SCORE=detr under the view
    #                                           filter, writing the crops and boxes named by plain
    vs_layout: tuple[str, str, str, str] | None = None   # with vs_build, for a set mixing eBL photos (views chosen) and
    #   CDLI photos (the layout rule, §83; IDEAS I-231): (LAYOUT_IDS, crops name, PHOTOS, QUALITY). The tablets the id
    #   list names keep the layout rule's faces, copied from build_crops.py's crops under the view filter (crops name)
    #   and the detector over them, each built when missing (steps.vf_inputs); view_select's LAYOUT_IDS / BASE_FACES /
    #   BASE_DETR. Their photos were never cut into views, so without it the selection stops on the first of them.
    edges_beside: tuple[str, str] | None = None   # with vs_build, where the period reads edges: (PHOTOS, QUALITY) of
    #   scripts/studies/edge_strips_beside.py build FACES_DIR <its edge set>, built when missing (view_select writes no
    #   edge set; I-361 / I-366 cut NB's val sets' so; IDEAS I-404: nb-ebl-test read as nb-ebl-valv2 was)

    def __post_init__(self) -> None:
        if self.vs_layout and (not self.vs_build or self.vs_layout[1] == Path(self.plain[0]).name):
            raise ValueError(f"{self.source}: vs_layout needs vs_build and crops of its own (not {self.plain[0]})")
        if (self.forward and self.from_frozen) or (self.edges_beside and not self.vs_build):
            raise ValueError(f"{self.source}: a source run by cuneiform.forward_versions or from the frozen set, not both; "
                             "edges_beside cuts the edge set beside view-selected crops (vs_build)")

    @property
    def route(self) -> str:
        return "saved" if self.faces_dir else "live"

    def inputs(self) -> CU.Inputs:
        return CU.Inputs(source=self.source, detr_dir=self.detr_dir, redetect=self.plain, faces_dir=self.faces_dir)


@dataclass(frozen=True)
class Row:
    """One headline test set: the arm and the control read it once each, with one environment but the model."""
    code: str                                 # the headline test set (a forward version where it is the current one)
    period: str                               # recipe period
    arm: str                                  # the model under test (chosen on val)
    control: str                              # the period's model of record (pinned in TestRead.pins)
    lm: str                                   # the LM both read (the recipe's, or a stated deviation)
    lm_audit: str                             # the LM whose audited holdings stand for LM's (a superset of its texts)
    lm_tag: str                               # run-name tag of the LM
    record: str                               # the headline row's read of record (of the base set, for a version)
    record_set: str                           # the set reads_of_record.json files RECORD under
    record_model: str
    prefix: str                               # run-name prefix (the record's)
    prep: Prep
    sigma: float                              # the pair's training spread (paired_ci SIGMA_SEED)
    sigma_why: str
    allow: str                                # reg.py diff CONTROL ARM --allow: the differences the design intends
    control_read: str                         # "reread" or "reuse": the stated plan for the control
    control_why: str
    accepted: tuple[tuple[str, str, str], ...] = ()   # (kind, hit, why): arm lineage hits the spec accepts by name;
    #                                                   hit is the id ("museum:P107603") or, for unknown parts, the
    #                                                   text the entry starts with
    deviations: tuple[tuple[str, str], ...] = ()     # (recipe KEY, why): recipe.py check may list these as XX
    named: tuple[tuple[str, str, str], ...] = ()     # (set tablet, near-copy, why): near-copies of the set's tablets
    #   in the arm's lineage's data dirs, accepted by name whether trained (the strict guard's hit) or held out (its
    #   val split); each must be a near-copy of its tablet in a dir of the lineage (else the spec is stale: stops);
    #   the set tablet is reported apart on both sides (IDEAS I-404: ur3-t150's three, the pre-flight review)


@dataclass(frozen=True)
class TestRead:
    card: str
    tag: str                                  # the run-name tag of this job's reads
    question: str
    rows: tuple[Row, ...]
    pins: dict[str, dict[str, str]]           # {period: {"RECIPE_MODEL": ..., "RECIPE_READ_ENV": ..., ...}}
    sha1: dict[str, str]                      # {path under the checkout: SHA-1}
    audits: tuple[tuple[str, str], ...]       # ((label, data-root path), ...): the leakage audits
    apart_dir: str                            # the frozen report-apart lists (a benchmark stable name)
    record_apart: tuple[str, ...]             # report-apart folders of the reads of record (the informational line)
    not_read: tuple[tuple[str, str], ...] = ()   # (set, why): headline test sets this job leaves unread
    apart_adds: tuple[tuple[str, str], ...] = ()
    lm_checks: tuple[tuple[str, str], ...] = ()
    rule6_move: float = .10                   # rule 6 at |arm - control| above this on a test set
    rule6_control: float = .04                # rule 6 at |control's read - its record| above this (same model)
    rule6_wrong_tablet: float = .05
    extra_env: dict[str, str] = field(default_factory=dict)
    pending: tuple[PD.Pending, ...] = ()      # arms not trained when the spec was written (cuneiform.jobs.pending)
    checks: tuple[tuple[str, Callable[[Ctx], str | None]], ...] = ()   # (what, fn(ctx) -> None | why it stops): the
    #   spec's own checks before any read (e.g. the val stage's verdict)


def validate(tr: TestRead) -> list[str]:
    bad, seen = [], set()
    for r in tr.rows:
        if r.code in seen:
            bad.append(f"{r.code}: two rows")
        seen.add(r.code)
        pin = tr.pins.get(r.period)
        if pin is None:
            bad.append(f"{r.code}: period {r.period} has no pins")
            continue
        if pin["RECIPE_MODEL"] != f"data/models/{r.control}":
            bad.append(f"{r.code}: control {r.control}, the pinned recipe's model {pin['RECIPE_MODEL']}")
        if r.arm == r.control:
            bad.append(f"{r.code}: the arm is the control")
        if r.lm != pin["LM_PATH"] and not any(k == "LM_PATH" for k, _ in r.deviations):
            bad.append(f"{r.code}: LM {r.lm} is not the recipe's {pin['LM_PATH']} and no deviation says why")
        if r.control_read not in ("reread", "reuse"):
            bad.append(f"{r.code}: control_read {r.control_read!r}, not reread or reuse")
        if not r.allow:
            bad.append(f"{r.code}: no reg.py diff --allow list (two models always differ somewhere)")
        for kind, _hit, why in r.accepted:
            if kind not in HIT_KINDS or not why:
                bad.append(f"{r.code}: accepted hit of kind {kind!r} without a reason or of no known kind")
        if r.prep.vf_build and r.prep.vs_build:
            bad.append(f"{r.code}: both vf_build and vs_build")
        if r.prep.detr_dir != f"{r.prep.plain[1]}_up2":
            bad.append(f"{r.code}: detr_dir {r.prep.detr_dir} is not {r.prep.plain[1]}_up2 (sparse_redetect's output)")
        if r.prep.vf_build:
            n = r.prep.vf_build[0]
            if r.prep.plain != (f"data/ext/detr_in/{n}", f"data/ext/detr_out/{n}") or r.prep.faces_dir:
                bad.append(f"{r.code}: vf_build {n} builds data/ext/detr_in/{n} and detr_out/{n}, read live")
        if r.prep.vs_build:
            n = Path(r.prep.plain[0]).name
            if (r.prep.plain[1] != f"data/ext/detr_out/{n}" or r.prep.faces_dir != r.prep.plain[0]
                    or r.prep.source != f"_{n.replace('_', '-')}"):
                bad.append(f"{r.code}: vs_build writes {r.prep.plain[0]}, data/ext/detr_out/{n} and runs/_"
                           f"{n.replace('_', '-')}, read as saved crops")
        if r.code in E.FORWARD_OF and r.record_set not in E.forward_chain(r.code):   # its base's record, or its own
            bad.append(f"{r.code}: a forward version of {E.forward_root(r.code)}, record set {r.record_set}")
    if set(seen) & {c for c, _ in tr.not_read}:
        bad.append("a set is both read and not read")
    bad += RC.refusals(r.code for r in tr.rows) + PD.terms(tr)   # the arm's read is proposed as the read of record
    #                                                                (IDEAS I-325); the pending arms and named ids
    return bad


def load(path: Path | str) -> TestRead | None:
    """TESTREAD from a spec file, None when the file defines none; an invalid one stops."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p}: no such spec file")
    mod = SP.exec_file(p, f"jobspec_{p.stem}")
    tr = getattr(mod, "TESTREAD", None)
    if tr is None:
        return None
    if not isinstance(tr, TestRead):
        raise ValueError(f"{p}: TESTREAD is not a TestRead(...)")
    bad = validate(tr)
    if bad:
        raise ValueError(f"{p}: invalid test-read spec:\n  " + "\n  ".join(bad))
    return tr


# ---- pure helpers ----------------------------------------------------------------------------------------------------
def point(tr: TestRead, row: Row) -> CU.Point:
    p = tr.pins[row.period]
    return CU.Point(p["LM_ALPHA"], p["LM_BETA"], p["LM_BLANK"])


def run_name(tr: TestRead, row: Row, model: str) -> str:
    """<prefix>.<model>.detr-<lm>-<decode>-up2[-edge<surfaces>]-<tag>, as a catch-up read is named (catchup.test_run:
    the edge read of I-340, e.g. -edgeLBT for OB) plus this job's tag, which keeps these reads apart from another job's
    pattern."""
    from .. import edges as ED
    surf = CU.row_edges(_shim(row, model))
    return (f"{row.prefix}.{model}.detr-{row.lm_tag}-{point(tr, row).tag()}-up2" + (f"-{ED.tag(surf)}" if surf else "")
            + f"-{tr.tag}")


def _shim(row: Row, model: str) -> SimpleNamespace:
    """The attributes catchup's read helpers use, for one of the row's two models."""
    return SimpleNamespace(code=row.code, period=row.period, model=model, lm=row.lm, env_set=(),
                           deviations=row.deviations)


def unaccepted(h: dict[str, Any], accepted: tuple[tuple[str, str, str], ...]) -> dict[str, list[str]]:
    """{kind: [hit]} of lineage_hits H that the spec does not accept (the external flags and the chain aside)."""
    out: dict[str, list[str]] = {}
    acc = defaultdict(list)
    for kind, hit, _why in accepted:
        acc[kind].append(hit)
    for kind in HIT_KINDS:
        v = h.get(kind) or {}
        if isinstance(v, dict):
            items = sorted(f"{k}: {i}" for k, ids in v.items() for i in ids if i not in acc[kind])
        else:
            items = sorted(x for x in v if not any(x.startswith(a) for a in acc[kind]))
        if items:
            out[kind] = items
    return out


def unused_acceptances(h: dict[str, Any], accepted: tuple[tuple[str, str, str], ...]) -> list[str]:
    """Accepted hits the lineage no longer holds (the spec is stale: say so rather than carry a dead exception)."""
    out = []
    for kind, hit, _why in accepted:
        v = h.get(kind) or {}
        held = ({i for ids in v.values() for i in ids} if isinstance(v, dict) else set(v))
        if not any(x == hit or (not isinstance(v, dict) and x.startswith(hit)) for x in held):
            out.append(f"{kind} {hit}")
    return out


XX_ANY = re.compile(r"^  XX (.+?):", re.M)


def reuse_reasons(check_text: str, record_cfg: dict[str, Any], record_model: str, control: str,
                  env: dict[str, Any]) -> list[str]:
    """Why the control's read of record is not a read on the arm's recipe and inputs (empty: it can be reused): every
    XX line of `recipe.py check RECORD --set CODE`, another model, other inputs (DETR_DIR, FACES_DIR) or decode."""
    out = [f"recipe.py check: {k}" for k in XX_ANY.findall(check_text)]
    if record_model != control:
        out.append(f"model {record_model}, the recipe's {control}")
    # as every comparison of two reads takes them (ondisk.canonical_env): an older record's unset LM_BLANK is 0, and
    # "1" and "1.0" are one value; the arm's env is the job's, its blank given
    ce, env = (OD.canonical_env(record_cfg.get("env", {}), record_cfg.get("lm")),
               OD.canonical_env(env, {"path": env.get("LM_PATH"), "blank": None}))
    out.extend(f"{k} {ce.get(k)!r}, the arm's {env.get(k)!r}"
               for k in ("LM_PATH", "LM_ALPHA", "LM_BETA", "LM_BLANK", "DETR_DIR", "FACES_DIR")
               if (ce.get(k) or None) != (env.get(k) or None))
    return list(dict.fromkeys(out))


def period_verdicts(rows: list[dict[str, Any]]) -> dict[str, str]:
    """{period: ADOPT | HOLD (clear loss) | UNDECIDED (rule 6)} by the stated rule."""
    out: dict[str, str] = {}
    for per in dict.fromkeys(r["period"] for r in rows):
        rs = [r for r in rows if r["period"] == per]
        if any(r["ci"]["all"]["hi"] < 0 for r in rs):
            out[per] = "HOLD (a clear loss on test: a rule-6 surprise to explain before anything changes)"
        elif any(r["flags"] for r in rs):
            out[per] = "UNDECIDED (rule 6: open the tablets and inputs first)"
        else:
            out[per] = "ADOPT (after the rule-7 review)"
    return out


# ---- the checks ------------------------------------------------------------------------------------------------------
def _sha1(f: Path) -> str:
    h = hashlib.sha1()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_recipe(ctx: Ctx, tr: TestRead, rec: dict[str, Any]) -> None:
    ctx.head("the recipe, as pinned when the job was written")
    for per, pin in tr.pins.items():
        for c in [r.code for r in tr.rows if r.period == per]:
            got = CU.env_values(rec, per, c)
            for k, want in pin.items():
                if got.get(k) != want and not GP.parse_moved_on(k, got.get(k), want):   # I-400: held below
                    ctx.stop(f"recipe {per} ({c}): {k} is {got.get(k)!r}, pinned {want!r}: the recipe changed since "
                             "this job was written; re-check the job (rows, pins, lists, SHA-1s) before queueing it")
        ctx.say(f"{per}: as pinned ({pin['RECIPE_MODEL']}; {pin['RECIPE_READ_ENV']})")
        GP.holds(ctx, pin.get("RECIPE_GOLD_PARSE"), [r.code for r in tr.rows if r.period == per],
                 f"{per}: the pinned recipe")


def check_inputs(ctx: Ctx, tr: TestRead) -> None:
    ctx.head("models, LMs, reads of record and inputs")
    for rel, want in tr.sha1.items():
        f = ctx.path(rel)                       # a recorded path wherever it sits (a job file, a run: I-369)
        if ctx.check(f.is_file(), f"{rel} missing"):
            got = _sha1(f)
            ctx.check(got == want, f"{rel}: SHA-1 {got}, pinned {want}")
    for lm, cj in tr.lm_checks:
        f, c = ctx.path(lm), ctx.path(cj)
        if ctx.check(f.is_file() and c.is_file(), f"{lm} or {cj} missing"):
            chk = json.loads(c.read_text(encoding="utf-8"))
            ctx.check(chk.get("ok") is True, f"{cj}: the LM's checks did not pass: {chk.get('problems')}")
            ctx.check(chk.get("sha1") == _sha1(f), f"{lm}: its SHA-1 is not the one {cj} recorded")
    fr = S.frozen()
    for r in tr.rows:
        for m in [x for x in (r.arm, r.control) if PD.inputs_arm(ctx, tr, x)]:     # a pending arm: its stand-in
            st, msg = S.model_done_mod().status(ctx.models() / PD.present(ctx, tr, m))
            ctx.check(st == 0, msg)
        ctx.run(["scripts/docs/reg.py", "records", "--check", r.record_set, r.record, "--why", ""],
                what=f"reg.py records --check {r.record_set} {r.record}")
        p = r.prep
        src = ctx.run_dir(p.source)
        if (p.forward or p.from_frozen) and not src.is_dir():
            ctx.say(f"runs/{p.source}: made by the job (" + ("python -m cuneiform.forward_versions prepare" if p.forward else "from the frozen")
                    + f" {r.code})")
        elif not (p.vs_build and not src.is_dir()) and ctx.check(src.is_dir(), f"runs/{p.source} missing"):
            from .. import runs as RU
            got = set(RU.run_tablets(src))
            ctx.check(got == set(fr[r.code]), f"runs/{p.source} holds {len(got)} tablets, {r.code} "
                                               f"{len(fr[r.code])} ({len(got ^ set(fr[r.code]))} differ)")
        built = p.vf_build or p.vs_build
        if p.vs_build:
            vsrc, vrun = p.vs_build
            ctx.check(ctx.run_dir(f"_{vsrc}").is_dir(), f"runs/_{vsrc} missing (view_select.py select's SRC)")
            ctx.check((ctx.run_dir(vrun) / "config.json").is_file(), f"runs/{vrun}/config.json missing (the views)")
            if p.vs_layout:
                ctx.check(ctx.path(p.vs_layout[0]).is_file(), f"{p.vs_layout[0]} missing (LAYOUT_IDS, {r.code})")
        for d in ([] if built else [*p.plain, p.faces_dir]):
            if d:
                ctx.check((ctx.root / d).is_dir(), f"{d} missing ({r.code})")
        if built:
            ctx.say(f"{r.code}: {p.plain[0]} and {p.plain[1]} built by the job under the view filter when missing")


def check_guards(ctx: Ctx, tr: TestRead, rec: dict[str, Any]) -> None:
    """The reader's own guards for both models (the LM guard with the recipe's versions; lineage_problem, unknown
    lineage not allowed), and the strict guard for the arm: every lineage hit stops unless the spec accepts it."""
    ctx.head("the LM guard, the reader's lineage guard, and the strict lineage guard of the arm")
    from cuneiform.reader import decode as D
    fr = S.frozen()
    lms = {}
    for r in tr.rows:
        f = ctx.path(r.lm)
        if not ctx.check(f.is_file(), f"{r.lm} missing ({r.code})"):
            continue
        lm = lms.get(r.lm) or D.SignLM.load(str(f))
        lms[r.lm] = lm
        vals, _u = CU.read_env(rec, None, _shim(r, r.arm), r.code, r.prep.inputs(), point(tr, r))
        try:
            why, how = E.lm_read_problem(lm, fr[r.code], str(f), near_copies=vals.get("NEAR_COPIES"),
                                         same_object=vals.get("LM_SAME_OBJECT"))
        except ValueError as e:
            why, how = str(e), ""
        if ctx.check(why is None, f"{r.lm} on {r.code}: {why}"):
            ctx.say(f"{Path(r.lm).name} on {r.code}: passes ({how})")
        for m in [x for x in (r.control, r.arm) if PD.waiting(ctx, tr, x) is None]:   # a pending arm: at the run
            lw = E.lineage_problem(ctx.models() / m, fr[r.code], unknown_ok=False, apart=False)
            if ctx.check(lw is None, f"{m} on {r.code}: {lw}"):
                ctx.say(f"{m} on {r.code}: the reader's lineage guard passes")
        ex, lin, how = PD.exposure(ctx, tr, r.arm)       # its record, or before it is trained its predicted lineage
        h = E.lineage_hits(ctx.models() / r.arm, fr[r.code], exposure=ex)
        bad = unaccepted(h, r.accepted + tuple(("near", o, why) for _t, o, why in r.named))
        for kind, hit, why in r.accepted:
            ctx.say(f"{r.arm} on {r.code}: accepted {kind} {hit}: {why}")
        stale = unused_acceptances(h, r.accepted)
        ctx.check(not stale, f"{r.code}: the spec accepts hits {r.arm}'s lineage does not hold: {stale}")
        PD.check_named(ctx, r, h, lin)
        if ctx.check(not bad, f"{r.arm} on {r.code}: lineage hits (strict guard: any hit stops the set): "
                              + "; ".join(f"{k} {len(v)} (e.g. {v[:3]})" for k, v in bad.items())):
            ctx.say(f"{r.arm} on {r.code}: strict lineage guard clean ({how}; chain {' -> '.join(h['chain'])})")


def own_runs(tr: TestRead) -> set[str]:
    return {run_name(tr, r, m) for r in tr.rows for m in (r.arm, r.control)}


def check_diffs(ctx: Ctx, tr: TestRead) -> None:
    ctx.head("reg.py diff control -> arm: only the intended differences (before any read and any CI)")
    for c, a, allow in [x for x in dict.fromkeys((r.control, r.arm, r.allow) for r in tr.rows)
                        if PD.diff_now(ctx, tr, x[0], x[1])]:     # a pending arm's: once it is trained
        ctx.run(["scripts/docs/reg.py", "diff", c, a, "--allow", allow], what=f"reg.py diff {c} {a} --allow {allow}")


def read_env(ctx: Ctx, tr: TestRead, rec: dict[str, Any], row: Row,
             model: str) -> tuple[dict[str, str], tuple[str, ...]]:
    env, unset = CU.read_env(rec, None, _shim(row, model), row.code, row.prep.inputs(), point(tr, row))
    env.update(S.envelope_env(ctx.runs(), row.prep.source, row.code))   # the envelope read (always on, I-338)
    return env, unset


def check_reuse(ctx: Ctx, tr: TestRead, rec: dict[str, Any]) -> dict[str, list[str]]:
    """Per row: why the control's read of record cannot serve as the control (empty: reusable); a spec that says
    reuse where a reason exists stops, one that says reread where none exists is told so."""
    ctx.head("the control: its read of record reused, or re-read on the recipe")
    out = {}
    for r in tr.rows:
        rc, text = ctx.run(["scripts/docs/recipe.py", "check", r.record, "--set", r.code], capture=True, check=False,
                           what=f"recipe.py check {r.record} --set {r.code}")
        cf = ctx.run_dir(r.record) / "config.json"
        cfg = OD.RunConfig.read(cf).as_dict() if cf.is_file() else {}
        env, _u = read_env(ctx, tr, rec, r, r.control) if ctx.mode != "plan" else ({}, ())
        why = reuse_reasons(text, cfg, r.record_model, r.control, env) if rc is not None else []
        if set(S.frozen().get(r.record_set, [])) != set(S.frozen()[r.code]):
            why.append(f"it read {r.record_set}, not {r.code}")
        out[r.code] = why
        ctx.say(f"{r.code}: the spec says {r.control_read} ({r.control_why}); the record's reasons: "
                + ("(decided at run time)" if rc is None else "; ".join(why) or "none (reusable)"))
        if r.control_read == "reuse" and why and rc is not None:
            ctx.stop(f"{r.code}: the spec reuses {r.record}, which is not on the arm's recipe and inputs: {why}")
        if r.control_read == "reread" and not why and rc is not None:
            ctx.say(f"{r.code}: {r.record} is on the arm's recipe and inputs and could be reused; re-read as the spec says")
    return out


# ---- inputs ----------------------------------------------------------------------------------------------------------
def prepare(ctx: Ctx, tr: TestRead) -> None:
    prepare_sets(ctx, [(r.code, r.prep) for r in tr.rows])


def prepare_sets(ctx: Ctx, sets: list[tuple[str, Prep]]) -> None:
    """Each (set code, Prep)'s inputs, every step only when missing (also the hand-written jobs' read inputs:
    setinputs.py). The sparse re-detection starts from the plain boxes: vf_build's (steps.vf_inputs) or view_select's,
    else the recipe's detector over the crops into PLAIN[1] (detector.full_detection: a folder of another backend
    stops), so a set named for transformers' new folders (detr_inputs.box_dir) is detected again from its crops."""
    ctx.head("inputs: forward source runs, crops and views under the view filter, envelopes, sparse re-detection")
    for code, p in sets:
        selected = False                             # view_select made the plain boxes in this run
        if p.forward and not ctx.run_dir(p.source).is_dir():
            ctx.run(["-m", "cuneiform.forward_versions", "prepare", code], writes=f"runs/{p.source} (the tablets)",
                    what=f"forward_sets prepare {code}")
        PD.extra_inputs(ctx, code, p, "source")      # Prep.from_frozen
        if p.vf_build:
            S.vf_inputs(ctx, SimpleNamespace(code=code, source=p.source, vf_build=p.vf_build, detr_dir=p.detr_dir,
                                             redetect_base=None, faces_dir=p.faces_dir), None)
        if p.vs_build:
            crops = ctx.root / p.plain[0] / "faces.json"
            if crops.is_file():
                ctx.check("VIEW_FILTER=" in (json.loads(crops.read_text(encoding="utf-8")).get("builder") or ""),
                          f"{p.plain[0]} was not built under the view filter")
                ctx.say(f"{p.plain[0]}: chosen under the view filter already")
            else:
                vsrc, vrun = p.vs_build
                name = Path(p.plain[0]).name.replace("_", "-")
                env, layout = {"VIEW_SCORE": "detr"}, set()
                if p.vs_layout:
                    ids, lname, photos, quality = p.vs_layout
                    if ctx.check(ctx.path(ids).is_file(), f"{ids} missing (LAYOUT_IDS: the tablets that keep the "
                                                          f"layout rule, {code})"):
                        layout = set(E.id_list(ctx.path(ids)))
                    din, dout = S.vf_inputs(ctx, SimpleNamespace(
                        code=code, source=f"_{vsrc}", vf_build=(lname, photos, quality),
                        detr_dir=f"{DT.recipe_box_dir(f'data/ext/detr_out/{lname}')}_up2", redetect_base=None, faces_dir=None), None)
                    env.update(LAYOUT_IDS=ids, BASE_FACES=din, BASE_DETR=dout)
                VC.views_cover(ctx, code, vsrc, vrun, layout)
                ctx.run([*S.VIEW_SELECT, "select", vsrc, vrun, name], env,
                        writes=f"{p.plain[0]}, {p.plain[1]}, runs/_{name} (the views chosen under the view filter"
                               + (f"; {p.vs_layout[0]}'s tablets by the layout rule)" if p.vs_layout else ")"),
                        what=f"view_select select {name}")
                selected = True
        PD.extra_inputs(ctx, code, p, "edges")       # Prep.edges_beside
        S.envelope_inputs(ctx, code, p.source)
        S.edges_inputs(ctx, code, p.faces_dir, built=bool(p.vf_build or p.edges_beside))   # build_crops.py writes it
        rd = ctx.root / p.detr_dir / "redetect.json"
        if rd.is_file():
            base = json.loads(rd.read_text(encoding="utf-8")).get("base_dir")
            ctx.check(base == p.plain[1], f"{p.detr_dir}: re-detected from {base}, not {p.plain[1]}")
            ctx.say(f"{p.detr_dir}: exists (from {base})")
            DT.check_backend(ctx, p.detr_dir)
            continue
        if not p.vf_build and not (p.vs_build and selected):   # vf_inputs / view_select made the plain boxes
            DT.full_detection(ctx, p.plain[0], p.plain[1], f"detector {code}")
        DT.redetect(ctx, list(p.plain), p.detr_dir, f"sparse_redetect {code}")


def read(ctx: Ctx, tr: TestRead, rec: dict[str, Any], row: Row, model: str) -> str:
    """One read (face_infer, RESUME=1) and its score; the run whose numbers are used (the record when rehearsing)."""
    run = run_name(tr, row, model)
    env, unset = read_env(ctx, tr, rec, row, model)
    if CU._done(ctx, run, model, env):
        ctx.say(f"{run}: read and scored: resumed (not re-read)")
    else:
        ctx.run([*S.FACE_INFER, f"data/models/{model}", row.prep.source, run], env, unset,
                writes=f"runs/{run} (a GPU read)", what=f"face_infer {run}")
        ctx.run(["-c", "import sys; sys.path.insert(0, 'src'); from cuneiform import runs; runs.score_run(sys.argv[1])",
                 run], writes=f"runs/{run}/summary.json", what=f"score {run}")
    if ctx.mode == "rehearse":
        ctx.say(f"stand-in for {run}: {row.record}")
        return row.record
    return run


def _restrict(counts: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    return {p: v for p, v in counts.items() if p in keep}


def pair(ctx: Ctx, tr: TestRead, rec: dict[str, Any], row: Row) -> dict[str, Any]:
    ctx.head(f"{row.code}: the control {row.control} and the arm {row.arm}")
    ctl = read(ctx, tr, rec, row, row.control) if row.control_read == "reread" else row.record
    arm = read(ctx, tr, rec, row, row.arm)
    standin = ctx.mode == "rehearse"
    out = {"row": row.code, "period": row.period, "arm": row.arm, "control": row.control, "arm_run": arm,
           "control_run": ctl, "record": row.record, "decode": point(tr, row).tag(), "flags": []}
    if ctx.mode != "plan":
        for m, run in ((row.control, ctl), (row.arm, arm)):
            zero = CU.check_run(ctx, None, _shim(row, m), row.code, row.prep.inputs(), run, standin)
            out[f"zero_{'arm' if m == row.arm else 'control'}"] = zero
            wt = CU.wrong_tablet(ctx, run)
            out[f"wrong_tablet_{'arm' if m == row.arm else 'control'}"] = wt
            if wt and wt[1] >= wt[0] - tr.rule6_wrong_tablet:
                out["flags"].append(f"{run}: wrong-tablet F1 {wt[1]:.3f} within {tr.rule6_wrong_tablet} of "
                                    f"{wt[0]:.3f}")
        z = CU.zero_new(ctx, ctl, arm)
        if z:
            out["flags"].append(f"{arm}: {len(z)} tablet(s) at F1 0 that the control reads above 0: {' '.join(z[:8])}")
    else:
        CU.wrong_tablet(ctx, ctl)
        CU.wrong_tablet(ctx, arm)
    CU.recipe_check(ctx, _shim(row, row.control), ctl, [], standin)
    CU.recipe_check(ctx, _shim(row, row.arm), arm, ["MODEL"], standin)
    apart = {t for t, _o, _w in row.named}          # the spec's named near-copies' tablets (Row.named)
    if ctx.mode != "plan":
        for m in [x for x in (row.control, row.arm) if PD.present(ctx, tr, x) == x]:   # a pending arm's: frozen later
            apart |= CU.frozen_list(tr, CU.apart_name(row.code, m, row.lm_audit))
    af = ctx.root / "logs" / f"{ctx.job}.apart.{row.code}.txt"
    if ctx.mode != "plan":
        af.parent.mkdir(parents=True, exist_ok=True)
        af.write_text("".join(f"{t}\n" for t in sorted(apart)), encoding="utf-8", newline="\n")
    out["apart"] = sorted(apart)
    env = {"SIGMA_SEED": str(row.sigma)}
    ctx.say(f"== {row.code}: {row.control} -> {row.arm} (sigma {row.sigma}: {row.sigma_why})")
    ctx.run(["scripts/metrics/paired_ci.py", ctl, arm], env, what=f"paired_ci {ctl} {arm}")
    ctx.say(f"== {row.code}: the same, without the {len(apart)} report-apart tablet(s) (both sides)")
    ctx.run(["scripts/metrics/paired_ci.py", ctl, arm], {**env, "EXCLUDE": str(af.resolve())},
            what=f"paired_ci {ctl} {arm} (apart)")
    # informational: the headline row's move (the old read of record -> the arm), which mixes every recipe change
    rest = sorted(set(S.frozen()[row.record_set]) - set(S.frozen()[row.code]))
    rf = ctx.root / "logs" / f"{ctx.job}.record-rest.{row.code}.txt"
    if ctx.mode != "plan":
        rf.write_text("".join(f"{t}\n" for t in sorted(set(rest) | apart | CU.record_apart(tr, row.record))),
                      encoding="utf-8", newline="\n")
    ctx.say(f"== {row.code}: informational, the row's move {row.record} -> {row.arm}'s read (mixes the model and every "
            f"recipe change since the record; ALLOW_DETR_DIFF=1; without {len(rest)} tablet(s) outside {row.code}, the "
            "report-apart tablets and the record's own lists)")
    ctx.run(["scripts/metrics/paired_ci.py", row.record, arm],
            {"SIGMA_SEED": str(row.sigma), "ALLOW_DETR_DIFF": "1", "EXCLUDE": str(rf.resolve())},
            what=f"paired_ci {row.record} {arm} (informational)")
    if ctx.mode == "plan":
        return out
    keep = set(S.frozen()[row.code])
    ca, cb = _restrict(CU.counts(ctx, ctl), keep), _restrict(CU.counts(ctx, arm), keep)
    out["ci"] = {}
    for lab, drop in (("all", set()), ("without_apart", apart)):
        a = {p: v for p, v in ca.items() if p not in drop}
        b = {p: v for p, v in cb.items() if p not in drop}
        try:
            _v, d, half = WP.gate(a, b, row.sigma)
        except ValueError as e:
            ctx.stop(f"{arm} - {ctl}: {e}")
            return out
        out["ci"][lab] = {"d": round(d, 4), "lo": round(d - half, 4), "hi": round(d + half, 4), "n": len(a)}
    al, wo = out["ci"]["all"], out["ci"]["without_apart"]
    if al["hi"] < 0:
        out["flags"].append(f"{row.code}: a clear loss, {al['d']:+.4f} [{al['lo']:+.4f}, {al['hi']:+.4f}]")
    if abs(al["d"]) > tr.rule6_move:
        out["flags"].append(f"{row.code}: {al['d']:+.4f} between the models (> {tr.rule6_move})")
    if row.control_read == "reread" and row.record_model == row.control:
        rc = _restrict(CU.counts(ctx, row.record), keep)
        common = set(rc) & set(ca)
        import numpy as np
        f_rec = PO.sign_f1(np.array([rc[p] for p in sorted(common)], float))
        f_ctl = PO.sign_f1(np.array([ca[p] for p in sorted(common)], float))
        out["control_vs_record"] = round(f_ctl - f_rec, 4)
        if abs(f_ctl - f_rec) > tr.rule6_control:
            out["flags"].append(f"{row.code}: the control's re-read moves {f_ctl - f_rec:+.4f} from its record "
                                f"(> {tr.rule6_control}, the same model)")
    for lab, run in (("control", ctl), ("arm", arm)):
        g = ODF.RunSummary.read(ctx.run_dir(run) / "summary.json").as_dict()["sign"]
        out[lab + "_prf"] = [round(g["precision"], 4), round(g["recall"], 4), round(g["f1"], 4)]
    out["outcome"] = "GAIN" if al["lo"] > 0 else "LOSS" if al["hi"] < 0 else "WITHIN"
    ctx.say(f"  {row.code}: {out['outcome']} {al['d']:+.4f} [{al['lo']:+.4f}, {al['hi']:+.4f}] {row.arm} against "
            f"{row.control} (n {al['n']}); without the {len(apart)} report-apart tablet(s) {wo['d']:+.4f} "
            f"[{wo['lo']:+.4f}, {wo['hi']:+.4f}] (n {wo['n']})")
    return out


# ---- the flow --------------------------------------------------------------------------------------------------------
def header(ctx: Ctx, tr: TestRead, path: str) -> None:
    ctx.say(f"job {ctx.job} ({ctx.mode}): {tr.card}, {tr.question}")
    ctx.say(f"spec {path}; checkout {ctx.root}" + PD.pending_note(tr))
    for r in tr.rows:
        ctx.say(f"row {r.code} ({r.period}): {r.arm} against {r.control}, {Path(r.lm).name}, decode "
                f"{point(tr, r).tag()}; control {r.control_read}; record {r.record}; crops {r.prep.route}; sigma "
                f"{r.sigma}; reg.py diff --allow {r.allow}")
        for k, why in r.deviations:
            ctx.say(f"  deviation {k}: {why}")
    for c, why in tr.not_read:
        ctx.say(f"not read: {c}: {why}")


def verdict_line(tr: TestRead, rows: list[dict[str, Any]]) -> tuple[dict[str, str], str]:
    pv = period_verdicts(rows)
    parts = [f"{r['row']} {r['outcome']} {r['ci']['all']['d']:+.4f} [{r['ci']['all']['lo']:+.4f}, "
             f"{r['ci']['all']['hi']:+.4f}]" for r in rows]
    return pv, (f"VERDICT {tr.card}: " + "; ".join(f"{p} {v}" for p, v in pv.items()) + " | " + "; ".join(parts))


def proposals(tr: TestRead, rows: list[dict[str, Any]], pv: dict[str, str]) -> dict[str, Any]:
    rec, models = {}, {}
    for o in rows:
        r = next(x for x in tr.rows if x.code == o["row"])
        if not pv[r.period].startswith("ADOPT"):
            continue
        rec[r.code] = {"run": o["arm_run"], "model": r.arm, "lm": r.lm, "role": "headline",
                       "decode": f"the current recipe ({r.period}), decode {o['decode']}, {tr.card}'s test read",
                       "since": "<the write-up date>", "finding": "<the write-up's section>",
                       "report_apart": o["apart"], "paired_control": o["control_run"]}
        models[r.period] = f"data/models/{r.arm}"
    rec, refused = RC.split_proposals(rec)          # a set superseded while the job ran (IDEAS I-325)
    return {"reads_of_record": rec, "recipe_models": models, **({"refused": refused} if refused else {})}


def run(tr: TestRead, ctx: Ctx, path: str) -> dict[str, Any] | None:
    header(ctx, tr, path)
    rec = ctx.recipe()
    check_recipe(ctx, tr, rec)
    PD.check_spec(ctx, tr.checks)
    check_inputs(ctx, tr)
    check_guards(ctx, tr, rec)
    TA.check_apart(ctx, tr)
    check_diffs(ctx, tr)
    reasons = check_reuse(ctx, tr, rec)
    if ctx.stops and ctx.mode == "run":
        raise Stop("; ".join(ctx.stops))
    prepare(ctx, tr)
    rows = [pair(ctx, tr, rec, r) for r in tr.rows]
    reads = [x for o in rows for x in (o["control_run"], o["arm_run"])]
    if ctx.mode == "plan":
        ctx.run(["scripts/studies/face_swap_check.py", "reads", *reads], what="face_swap_check")
        return None
    if any("ci" not in o for o in rows):
        ctx.stop("a comparison gave no numbers")
        return None
    if ctx.mode == "rehearse":
        ctx.say(f"REHEARSAL (stand-ins: this tests the pipeline, it is no result): {verdict_line(tr, rows)[1]}")
        return {"rows": rows}
    ctx.head("the swap check over every read")
    ctx.run(["scripts/studies/face_swap_check.py", "reads", *reads], what="face_swap_check")
    pv, line = verdict_line(tr, rows)
    ctx.head("verdict")
    for o in rows:
        ctx.say(f"{o['row']}: {o['arm_run']} P/R/F1 {o['arm_prf']} against {o['control_run']} {o['control_prf']}; "
                f"{o['outcome']}; apart {len(o['apart'])}; flags: " + ("; ".join(o["flags"]) or "none"))
    ctx.say(line)
    out = {"card": tr.card, "job": ctx.job, "spec": path, "tier": TIER, "verdict": pv, "line": line, "rows": rows,
           "control_reuse_reasons": reasons, "not_read": dict(tr.not_read), "proposals": proposals(tr, rows, pv),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    if out["proposals"].get("refused"):
        ctx.say("refused proposals (a superseded set): " + "; ".join(out["proposals"]["refused"].values()))
    return FE.write_verdict(ctx, out)


def main_run(tr: TestRead, ctx: Ctx, path: str) -> int:
    return FE.main_run(lambda: run(tr, ctx, path), ctx)


def main(argv: list[str] | None = None) -> int:
    """cuneiform-test-reads freeze SPEC [--checkout DIR]: write the frozen report-apart lists."""
    import argparse
    ap = argparse.ArgumentParser(prog="cuneiform-test-reads", description=main.__doc__)
    ap.add_argument("cmd", choices=["freeze"])
    ap.add_argument("spec")
    ap.add_argument("--checkout")
    a = ap.parse_args(argv)
    root = Path(a.checkout).resolve() if a.checkout else LIB_ROOT
    if E.data_dir().resolve() != DR.data_of(root).resolve():
        raise ConfigError(reason=f"the data root is {E.data_dir()} (CUNEIFORM_DATA), not {DR.data_of(root)}",
                          setting="CUNEIFORM_DATA")
    CU.use_checkout_snapshots(root)
    tr = load(a.spec)
    if tr is None:
        raise ConfigError(reason=f"{a.spec} defines no TESTREAD", setting="spec")
    d = TA.freeze(tr, E.data_dir(), DR.data_of(root) / "models", Path(a.spec).as_posix(), LIB_ROOT)
    print(f"frozen: {d}")
    for f in sorted(d.glob("*.txt")):
        ids = f.read_text(encoding="utf-8").split()
        print(f"  {f.name}: {len(ids)} {' '.join(ids)}")
    return 0


if __name__ == "__main__":
    from cuneiform.jobs import testread as _testread
    sys.exit(_testread.main())
