"""The trunk flow's epoch gates (src/cuneiform/jobs/trunk.py, IDEAS I-081, I-403): what a Gate states beyond its
epochs and count (a fixed margin in place of z sd, a control stopped at a gate, the epochs reported beside the rule,
the words of a gate that decides something other than training on), their validation, the epoch_gate.py arguments,
the unfinished control's check, the memory replay's limit over the epochs a gated job trains, and the verdict's words;
the SHA-256 of the checkpoint a gate leaves; and a model a job makes from a gate's checkpoint (FromGate, IDEAS I-428:
average_checkpoints.py on a run stopped at its gate, so the checkpoint can be read). Kept apart from trunk.py, whose
size the strict checks hold."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import epochfiles as EF
from .. import evalsets as E
from .. import ondisk as OD
from . import steps as S

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from .context import Ctx
    from .trunk import Gate, Model, Replay, Trunk

CONTINUE_RECOMMENDED = "CONTINUE-RECOMMENDED"   # the verdict of a gate that ends the job on a pass (trunk.py's)
EPOCH_GATE = ("-m", "cuneiform.epoch_gate")


def _chain(g: Gate | None) -> list[Gate]:
    """G and the gates it leads to (Gate.then), in order."""
    out = []
    while g is not None:
        out.append(g)
        g = g.then
    return out


def rules(g: Gate | None) -> list[Gate]:
    """Every rule of G's chain: each gate and its second rule at the same epoch (Gate.also, I-404), in order."""
    return [r for x in _chain(g) for r in (x, *([x.also] if x.also is not None else []))]


def _gate_numbers(r: dict[str, Any]) -> str:
    """One gate's per-period numbers (epoch_gate.py's JSON): the arm's mean val SER against the control's; its second
    rule's (Gate.also, recorded under "also") after it."""
    out = "; ".join(f"{p} {x['arm']:.4f} vs {x['control']:.4f} (D {x['d']:+.4f}, threshold {x['threshold']:.4f}: "
                    f"{x['state']})" for p, x in r["periods"].items())
    a = r.get("also")
    return out if a is None else (f"{out}. AND against {a.get('control_model', '?')} ({a['verdict']}: {a['ahead']} "
                                  f"ahead, {a['behind']} behind): {_gate_numbers(a)}")


def _second_terms(name: str, x: Gate) -> list[str]:
    """terms' checks of I-404's additions to gate X: behind_max in [0, 4), NEED 0 only with it; its second rule (also)
    at its epoch, ending the job as it does, with no chain, words or rule of its own (and the terms of a gate)."""
    bad = []
    if x.behind_max is not None and not 0 <= x.behind_max < len(x.periods or "1234"):
        bad.append(f"{name}: gate at {x.at}: behind_max {x.behind_max}: below the periods compared (a STOP above it)")
    if x.need == 0 and x.behind_max is None:
        bad.append(f"{name}: gate at {x.at}: need 0 only with behind_max (a non-inferiority rule)")
    a = x.also
    if a is None:
        return bad
    if a.at != x.at or a.on_pass != x.on_pass or a.then is not None or a.middle is not None or a.also:
        bad.append(f"{name}: gate at {x.at}: its second rule (also) is at the same epoch and on_pass, with no next "
                   "gate, middle outcome or rule of its own")
    if a.words is not None:
        bad.append(f"{name}: gate at {x.at}: its second rule states no words (the gate's own say what it means)")
    return bad + terms(name, [a], None)


def terms(name: str, chain: list[Gate], replay: Replay | None) -> list[str]:
    """validate's checks of a model's gate chain (CHAIN) and its replay: a margin replaces z (z 0, a positive SER
    difference), else z > 0; reported epochs within the gate's; words (pass, stop) on a gate that ends the job; a
    replay checked to the gate only on a model whose gate ends the job; behind_max in [0, 4) and NEED 0 only with it;
    a second rule (also) at its gate's epoch, ending the job as its gate does, with no chain or rule of its own."""
    bad = [e for x in chain for e in _second_terms(name, x)]
    for x in chain:
        if x.margin is not None and (x.margin <= 0 or x.z != 0):
            bad.append(f"{name}: gate at {x.at}: a margin is a positive SER difference, with z 0 (it replaces z)")
        if x.margin is None and x.z <= 0:
            bad.append(f"{name}: gate at {x.at}: z > 0 (or a margin)")
        if any(e < 1 or e > x.at for e in x.report):
            bad.append(f"{name}: gate at {x.at}: reported epochs {x.report} within 1..{x.at}")
        if x.words is not None and (x.on_pass != "end" or len(x.words) != 2 or not all(w.strip() for w in x.words)):
            bad.append(f"{name}: gate at {x.at}: words are (pass, stop), for a gate that ends the job")
    if replay is not None and replay.upto_gate and not (chain and chain[0].on_pass == "end"):
        bad.append(f"{name}: replay upto_gate: for a model whose gate ends the job")
    return bad


def argv(g: Gate) -> list[str]:
    """epoch_gate.py's rule arguments for G after --epochs and --need: --z, or --margin; --control-unfinished;
    --report."""
    return ((["--z", f"{g.z:g}"] if g.margin is None else ["--margin", f"{g.margin:g}"])
            + (["--control-unfinished"] if g.control_unfinished else [])
            + (["--report", ",".join(map(str, g.report))] if g.report else [])
            + (["--behind-max", str(g.behind_max)] if g.behind_max is not None else [])
            + (["--periods", ",".join(g.periods)] if g.periods else []))


def unfinished_controls(ctx: Ctx, chains: list[list[Gate]], trained: set[str],
                        state_ep: Callable[[Ctx, str], int]) -> None:
    """A gate's control that may be unfinished (control_unfinished) holds the epochs the gate compares and reports
    (STATE_EP: its finished epochs or its state.pt's); a plan does not read it. A rehearsal before the control has
    trained that far (I-404: a later stage written while its control trains) lists it as a stand-in: the rehearsal
    reads that rule on another control (rehearsal_control), the run checks it here."""
    for g in (g for c in chains for g in c if g.control_unfinished and g.control not in trained):
        need = max((*g.epochs, *g.report))
        if ctx.mode == "plan":
            continue
        got = state_ep(ctx, g.control)
        if got < need and ctx.mode == "rehearse":
            ctx.standin(f"gate control {g.control} holds {got} epoch(s), the gate reads up to {need}: a run stops here "
                        "until it holds them")
            continue
        ctx.check(got >= need, f"gate control {g.control} holds {got} epoch(s), the gate reads up to {need}")
        ctx.say(f"gate control {g.control}: {got} epoch(s) logged (finished or stopped at a gate); the gate reads epochs "
                f"up to {need}")


def rehearsal_control(ctx: Ctx, g: Gate, other: str, state_ep: Callable[[Ctx, str], int]) -> str:
    """The control a rehearsal reads rule G on (against itself, a stand-in): G's own, or OTHER (a finished model)
    when G's control is unfinished and does not yet hold the epochs G reads (listed by unfinished_controls)."""
    if g.control_unfinished and state_ep(ctx, g.control) < max((*g.epochs, *g.report)):
        return other
    return g.control


def replay_peak(ctx: Ctx, m: Model, chain: list[Gate], epochs: list[dict[str, Any]]) -> dict[str, Any]:
    """The replay's epoch whose predicted peak the limit is checked against: every epoch's, or with upto_gate only
    those the job trains (to its last gate's epoch; the full run's peak printed, not checked)."""
    if m.replay is None or not m.replay.upto_gate:
        return max(epochs, key=lambda e: e["gb"])
    last = max(g.at for g in chain)
    full = max(epochs, key=lambda e: e["gb"])
    ctx.say(f"{m.name} replay: the job trains to epoch {last} (its gate ends it): the limit applies to epochs 1-{last}; "
            f"the full run's peak would be {full['gb']} GB (epoch {full['epoch']}), not checked")
    return max((e for e in epochs if e["epoch"] <= last), key=lambda e: e["gb"])


def plan_drawn(ctx: Ctx, name: str, replay: dict[str, Any]) -> list[dict[str, Any]]:
    """IDEAS I-268: every replayed epoch's batches hold exactly the PERIOD_BALANCE plan's faces per period (batching,
    area or bucket, and MAX_CELLS only cut the epoch's draw into batches; tests/recog/test_batch_shape.py), checked on
    the replay's own count (batch_memory.py: "plan", "padding" "draws_by_period"; a replay without a plan, or written
    before the count, is not checked). Stops on any difference. Returns the replay's epochs (replay_peak's input)."""
    plan, by = replay.get("plan"), (replay.get("padding") or {}).get("draws_by_period")
    if plan and by is not None:
        bad = [f"{p} epoch {e}: {got[e - 1]} drawn, the plan {plan.get(p)}" for p, got in by.items()
               for e in range(1, len(got) + 1) if got[e - 1] != plan.get(p)]
        ctx.check(not bad and set(by) == set(plan), f"{name} replay: the batches do not hold the period plan's draws "
                                                    f"({'; '.join(bad[:4]) or sorted(set(by) ^ set(plan))})")
        if not bad:
            ctx.say(f"{name} replay: every epoch draws the period plan exactly ("
                    + ", ".join(f"{p} {k}" for p, k in plan.items()) + ")")
    return replay["epochs"]


def words(g: Gate, v: str, js: str, nums: str, keep: str) -> tuple[str, str]:
    """(the verdict, its line) of a job ending at gate G with V (CONTINUE or STOP): G's own words when it states them
    (I-403: which encoder size), else CONTINUE-RECOMMENDED (the lead queues the next stage) or STOPPED AT THE GATE."""
    if g.words is not None:
        short = g.words[0] if v == "CONTINUE" else g.words[1]
        return short, f"{short} at the epoch-{g.at} gate ({js}): {nums}. The job ends here; {keep}"
    if v == "CONTINUE":
        return CONTINUE_RECOMMENDED, (f"{CONTINUE_RECOMMENDED} at the epoch-{g.at} gate ({js}): {nums}. The job ends "
                                      f"here (the gate ends it on a pass); {keep}: the next stage resumes it once the "
                                      "lead has reviewed this")
    return f"STOPPED AT THE EPOCH-{g.at} GATE", f"STOPPED AT THE EPOCH-{g.at} GATE ({js}; {keep}): {nums}"


@dataclass(frozen=True)
class GateIO:
    """What run_rules needs of the trunk flow: where a step writes a file (trunk._out), the job's gate records (its
    state's list) and the epochs a model holds (trunk.state_ep)."""
    out_of: Callable[[str], str]
    gates: list[dict[str, Any]]
    state_ep: Callable[[Ctx, str], int]


def _rule(ctx: Ctx, g: Gate, m: Model, io: GateIO) -> dict[str, Any] | None:
    """epoch_gate.py on one rule G for M (a rehearsal: G's control against itself, or M's Like model when that control
    does not yet hold the epochs, rehearsal_control): its JSON, or None when not run (a plan) or failed (stopped)."""
    from .. import ondisk_files as ODF
    ctl = g.control if ctx.mode != "rehearse" else rehearsal_control(ctx, g, m.like.model, io.state_ep)
    arm = m.name if ctx.mode != "rehearse" else ctl
    if ctx.mode == "rehearse":
        ctx.standin(f"the gate reads {ctl} against itself (D = 0 by construction)")
    js = io.out_of(g.json.format(job=ctx.job))
    from . import steps as S          # a rehearsal from another checkout runs the code's own epoch_gate (its rule
    #                                   options: its src first on PYTHONPATH), as it finds setinputs' spec; a plan lists
    #                                   it as a run issues it
    from ..paths.script_modules import own_code_env
    own = ({} if ctx.root == S.LIB_ROOT or ctx.mode == "plan" else
           own_code_env({k: v for k, v in ctx.base_env.items() if k == "PYTHONPATH"}, S.LIB_ROOT))
    rc, _ = ctx.run([*EPOCH_GATE, f"data/models/{ctl}", f"data/models/{arm}", "--epochs", ",".join(map(str, g.epochs)),
                     "--need", str(g.need), *argv(g), "--json", js], own, check=False, what="epoch_gate")
    if rc is None:
        return None
    if rc not in (0, 3):
        ctx.stop(f"epoch_gate.py failed (exit {rc})")
        return None
    return ODF.EpochGate.read(ctx.path(js)).as_dict()



def run_rules(ctx: Ctx, g: Gate, m: Model, io: GateIO) -> str:
    """Gate G on model M after its training to G's epoch (trunk.one_gate): epoch_gate.py on G, then on its second rule
    (Gate.also, I-404) when it states one; CONTINUE only when both say so. The record (appended to io.gates) is G's JSON
    with the second rule's under "also" and "verdict" the gate's (G's own in "rule_verdict"); the middle outcome reads
    G's own count (middle). A rehearsal exercises every rule on stand-ins and goes on; a plan lists the commands."""
    r = _rule(ctx, g, m, io)
    a = _rule(ctx, g.also, m, io) if g.also is not None else None
    if r is None or (g.also is not None and a is None):
        return "CONTINUE"
    r["rule_verdict"] = r["verdict"]
    if a is not None:
        r["also"] = a
        r["verdict"] = "CONTINUE" if r["verdict"] == a["verdict"] == "CONTINUE" else "STOP"
    io.gates.append(r)
    if ctx.mode == "rehearse":
        ctx.say(f"(rehearsal: the gate on the stand-in says {r['verdict']}; the rehearsal goes on)")
        return "CONTINUE"
    return r["verdict"]


def middle(r: dict[str, Any], g: Gate | None) -> bool:
    """The middle outcome of gate G's record R (run_rules): G's own rule had at least `middle` periods ahead, and its
    second rule (also), if any, passed: a STOP of the second rule (behind its control) ends the job."""
    return (g is not None and g.middle is not None and r["ahead"] >= g.middle
            and (r.get("also") is None or r["also"]["verdict"] == "CONTINUE"))


SCOPES = ("all", "periods", "data")     # Model.split_scope: what of split_as's val split the model's must equal
#   all      exactly its split (the same data, or rebuilt data with VAL_SPLIT_FROM)
#   periods  (I-404) a PERIODS model against a PERIODS model of fewer periods: the reference's periods' val tablets and
#            val faces exactly (its meta.json "periods"), the other periods' val tablets apart
#   data     (I-404) a model on part of its reference's data (a per-period fine-tune of a multi-period trunk): the
#            reference's split of the tablets this data holds


def split_terms(m: Model) -> list[str]:
    """validate's check of a model's split scope (SCOPES; split_as named for any but the default)."""
    if m.split_scope not in SCOPES:
        return [f"{m.name}: split_scope {m.split_scope!r}: one of {', '.join(SCOPES)}"]
    if m.split_scope != "all" and not m.split_as:
        return [f"{m.name}: split_scope {m.split_scope} without split_as"]
    return []


def split_after(m: Model, name: str, meta: dict[str, Any], ref: dict[str, Any]) -> tuple[bool, str]:
    """After training (trunk.train): NAME's recorded val split (META, its meta.json) against M.split_as's (REF) by M's
    scope: all, the same tablets; periods, REF's every val tablet, the same val tablets and faces per period of REF's,
    the rest the other periods' (their count); data, a part of REF's (the exact part was checked before training).
    Returns (as it should be, the line to say or flag)."""
    want, vp = set(ref.get("val_pids") or []), set(meta.get("val_pids") or [])
    why = None
    if m.split_scope == "all" and vp != want:
        why = f"{len(vp ^ want)} differ"
    elif m.split_scope == "periods":
        mine, theirs = meta.get("periods") or {}, ref.get("periods") or {}
        per = [p for p, x in theirs.items() if (mine.get(p) or {}).get("val_faces") != x.get("val_faces")
               or (mine.get(p) or {}).get("val_tablets") != x.get("val_tablets")]
        rest = sum((x.get("val_tablets") or 0) for p, x in mine.items() if p not in theirs)
        if not want <= vp or per or len(vp - want) != rest:
            why = (f"{len(want - vp)} of its val tablets not held out; periods whose val tablets or faces differ "
                   f"{per}; {len(vp - want)} others against the other periods' {rest}")
    elif m.split_scope == "data" and not vp <= want:
        why = f"{len(vp - want)} val tablets not in its split"
    if why:
        return False, f"{name}: val split {len(vp)} tablets, {m.split_as}'s {len(want)} ({m.split_scope}: {why})"
    return True, f"{name}: val split = {m.split_as}'s ({m.split_scope}; {len(vp)} tablets, {len(want)} theirs)"


def sha256(f: Path) -> str:
    """The SHA-256 of a file (a gate's state.pt), read in 4 MB blocks."""
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---- a model made from a gate's checkpoint (IDEAS I-428) ---------------------------------------------------------------
AVERAGE = "scripts/recog/average_checkpoints.py"


@dataclass(frozen=True)
class FromGate:
    """A model the job MAKES, not trains, before any other step: scripts/recog/average_checkpoints.py SOURCE NAME K
    with GATE_VERDICT=logs/<JOB>.verdict.json (I-399), from a run stopped at its gate (state.pt and its KEEP_EPOCHS
    files, no meta.json: face_infer cannot read it). The verdict file must hold one of VERDICTS and record SOURCE's
    checkpoint at EPOCH (average_checkpoints.py checks its SHA-256 against state.pt, before and after reading); K 1 is
    the gate's epoch alone (nothing averaged), K > 1 the average of the last K kept epochs. Made, it is checked: its
    gate record names that checkpoint, its epochs are the stated ones, its lineage record (data dirs and fingerprints,
    EXCLUDE_PIDS, inits; not the encoder's pretrained weights) and val split are LINEAGE_AS's, and in a run, on every
    read set, face_infer's lineage guard passes and its lineage hits are LINEAGE_AS's tablet for tablet. A model dir of
    that name that exists already is kept when it is this one (a rerun of the job), else the job stops. Outside a run
    STANDIN stands for it in every check (trunk._model); a rehearsal makes it in a temporary directory when the
    verdict file exists (the preflight at queue time) and otherwise lists the gate as not ended yet; a plan lists its
    command and names it in every later one."""
    name: str
    source: str
    job: str
    verdicts: tuple[str, ...]
    epoch: int
    k: int
    standin: str
    lineage_as: str


def made_terms(tj: Trunk) -> list[str]:
    """validate's checks of the models a job makes from a gate (Trunk.made)."""
    trained = {m.name for m in tj.models}
    names = [f.name for f in tj.made]
    bad = [] if len(set(names)) == len(names) else [f"made: distinct names ({names})"]
    for f in tj.made:
        if f.name in trained or f.name in {c.model for c in tj.controls.values()}:
            bad.append(f"made {f.name}: also trained by the job or a control")
        if not f.job.strip() or not f.verdicts or f.epoch < 1 or not 1 <= f.k <= f.epoch:
            bad.append(f"made {f.name}: the gate's job, its verdicts, its epoch >= 1 and 1 <= k <= epoch")
        if len({f.name, f.source, f.standin}) != 3 or not f.lineage_as.strip():
            bad.append(f"made {f.name}: a source and a stand-in other than itself, and the model its lineage repeats")
    return bad


def made_standin(tj: Trunk, name: str) -> str | None:
    """The stand-in of NAME when the job makes it from a gate (FromGate.standin), else None."""
    return next((f.standin for f in tj.made if f.name == name), None)


def unmade(ctx: Ctx, tj: Trunk) -> set[str]:
    """The models a plan does not check as finished: those the job makes (a run makes them first)."""
    return {f.name for f in tj.made} if ctx.mode == "plan" else set()


def make(ctx: Ctx, tj: Trunk, tmp: Callable[[], Path]) -> None:
    """Each FromGate model made (FromGate's rules; TMP: the rehearsal's temporary directory)."""
    for f in tj.made:
        ctx.head(f"{f.name}: made from {f.source}'s epoch-{f.epoch} gate checkpoint (average_checkpoints.py, k={f.k})")
        vf = f"logs/{f.job}.verdict.json"
        env, out = {"GATE_VERDICT": vf}, ctx.models() / f.name
        argv = [AVERAGE, f"data/models/{f.source}", f"data/models/{f.name}", str(f.k)]
        if ctx.mode == "plan":
            ctx.run(argv, env, writes=f"data/models/{f.name}", what=f"average_checkpoints {f.name}")
            continue
        ck = _gate_checkpoint(ctx, f, vf)
        if ck is None:
            continue
        if (out / "meta.json").is_file():
            ctx.say(f"data/models/{f.name} exists: kept if it is this checkpoint's model (a rerun of the job)")
            _check_made(ctx, tj, f, out, ck)
            continue
        if ctx.mode == "rehearse":
            d = tmp() / f.name
            rc, _ = ctx.run([*argv[:2], d.as_posix(), argv[3]], env, check=False, what=f"average_checkpoints {f.name}")
            if ctx.check(rc == 0, f"average_checkpoints.py could not make {f.name} from {vf} (exit {rc}, above)"):
                _check_made(ctx, tj, f, d, ck)
            continue
        ctx.run(argv, env, writes=f"data/models/{f.name}", what=f"average_checkpoints {f.name}")
        _check_made(ctx, tj, f, out, ck)


def _gate_checkpoint(ctx: Ctx, f: FromGate, vf: str) -> dict[str, Any] | None:
    """The checkpoint the gate's verdict file records (model, epoch, SHA-256), checked against FromGate F; None when
    it is missing (a run stops; a rehearsal before the gate has ended says so and checks the stand-in) or wrong."""
    p = ctx.path(vf)
    if not p.is_file():
        why = (f"{vf} missing: {f.job} has not ended at its gate, so {f.name} cannot be made (the job stops here "
               f"until it has); checked on its stand-in {f.standin}")
        (ctx.standin if ctx.mode == "rehearse" else ctx.stop)(why)
        return None
    try:
        v = OD.JobVerdict.read(p).as_dict()
    except OD.RecordError as e:
        ctx.stop(f"{vf}: {e}")
        return None
    ck = EF.gate_record(v, f.source)
    if v.get("verdict") not in f.verdicts or ck.get("model") != f.source or ck.get("epoch") != f.epoch \
            or not ck.get("sha256"):
        ctx.stop(f"{vf}: verdict {v.get('verdict')!r}, checkpoint {ck}: {f.name} is made from {f.source}'s epoch-"
                 f"{f.epoch} checkpoint after a verdict of {' or '.join(f.verdicts)}")
        return None
    ctx.say(f"ok: {vf} says {v['verdict']}; checkpoint {f.source} epoch {f.epoch} (SHA-256 {ck['sha256'][:12]})")
    return ck


def _check_made(ctx: Ctx, tj: Trunk, f: FromGate, d: Path, ck: dict[str, Any]) -> None:
    """A made model dir D against its gate's checkpoint CK and LINEAGE_AS (FromGate's checks)."""
    m = OD.ModelMeta.read(d / "meta.json").as_dict()
    g = m.get("gate_ended") or {}
    eps = list(range(f.epoch - f.k + 1, f.epoch + 1))
    got = [(m.get("single_epoch") or {}).get("epoch")] if f.k == 1 else m.get("averaged_epochs")
    ref = OD.ModelMeta.read(ctx.models() / f.lineage_as / "meta.json").as_dict()
    lin, rlin = ({k: v for k, v in (x.get("lineage") or {}).items() if k != "encoder_init"} for x in (m, ref))
    ok = ctx.check(g.get("state_sha256") == ck["sha256"] and g.get("epoch") == f.epoch and got == eps,
                   f"{d.name}: made from {g.get('epoch')} / {str(g.get('state_sha256'))[:12]}, epochs {got}; the gate "
                   f"left epoch {f.epoch} / {ck['sha256'][:12]}, epochs {eps} wanted")
    ok &= ctx.check(bool(lin) and lin == rlin and sorted(m.get("val_pids") or []) == sorted(ref.get("val_pids") or [])
                    and sorted(m.get("sel_pids") or []) == sorted(ref.get("sel_pids") or []),
                    f"{d.name}: its lineage record or val split is not {f.lineage_as}'s")
    ser = (m.get("period_ser") or {}).get(str(f.epoch)) or {}
    if ok:
        ctx.say(f"ok: {d.name} is epoch(s) {eps} of {f.source} (gate SHA-256 {ck['sha256'][:12]}); val SER "
                f"{m.get('kept_ser') if f.k == 1 else m.get('averaged_epoch_ser')} ("
                + ", ".join(f"{p} {v:.4f}" for p, v in sorted(ser.items())) + f"); lineage and val split "
                f"{f.lineage_as}'s ({len(m.get('val_pids') or [])} tablets; encoder_init apart)")
    if ctx.mode != "run" or d != ctx.models() / f.name:
        ctx.say(f"(the lineage guard on each read set runs on data/models/{f.name} in the run: evalsets reads a "
                "model's held-out split from data/models)")
        return
    same_hits(ctx, tj, d, f.lineage_as)


def same_hits(ctx: Ctx, tj: Trunk, d: Path, ref: str) -> None:
    """In a run, on every read set: face_infer's lineage guard passes on the made model dir D and its lineage hits
    are REF's tablet for tablet (a model made from REF's own weights, FromGate or trunkavg.FromRun)."""
    for s in tj.sets:
        ids = S.frozen()[s.code]
        why = E.lineage_problem(d, ids)
        a, b = (E.lineage_hits(x, ids) for x in (d, ctx.models() / ref))
        same = all(set().union(set(), *a[k].values()) == set().union(set(), *b[k].values())
                   for k in ("direct", "twins", "near", "same_object", "selected"))
        ctx.check(why is None and same, f"{d.name} on {s.code}: face_infer's lineage guard {why or 'passes'}; its "
                                        f"lineage hits {'are' if same else 'are NOT'} {ref}'s")
        ctx.say(f"{d.name} on {s.code}: lineage guard passes; hits {ref}'s, tablet for tablet")
