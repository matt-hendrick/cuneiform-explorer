"""The trunk flow's checks (src/cuneiform/jobs/trunk.py, IDEAS I-285): before any read, the power of each comparison
(I-354) and each read set's word model; after the reads, the repro of
each read against an earlier job's read of the same model (pj_repro; on a forward version's tablets, I-396; without
the tablets a gold version corrects, I-398) and the words of every read (I-306, as the generic flow: F-0169 found the
trunk flow's reads of record without them); the reads' run names and their checks (a set's own name, I-398). Kept
apart from trunk.py, whose size the strict checks hold."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .. import evalsets as E
from .. import scorecache as SCC
from .. import ondisk as OD
from . import steps as S
from .. import ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any
    from pathlib import Path

    from .context import Ctx
    from .trunk import Trunk


def run_name(tj: Trunk, tag: str, model: str) -> str:
    """The run a read of the set TAG by MODEL is: <run_prefix><tag>-<model>, or the set's own name (ReadSet.name,
    "{model}" replaced) where the name says what the read is scored on: a gold version's read is named
    <code>.<model>.<decode> (IDEAS I-367: runs.gold_set_of_run finds its gold by the name, and records.config_set_code
    stops a read of its source run under any other name; I-398)."""
    s = next((x for x in tj.sets if x.tag == tag), None)
    return s.name.replace("{model}", model) if s is not None and s.name else f"{tj.run_prefix}{tag}-{model}"


def check_names(tj: Trunk) -> list[str]:
    """validate's checks of the sets' run names (trunk.validate): a set's own name holds "{model}" once (and no other
    brace) and names its set (evalsets.frozen_set_of_run: the scorer, config_set_code and the records read the set from
    the name); a gold version (runs.set_gold: it corrects gold texts) is read under such a name, since a read named
    <run_prefix><tag>-<model> would stop before reading."""
    from .. import runs as RU
    bad = []
    for s in tj.sets:
        if s.name is None:
            if RU.set_gold(s.code):
                bad.append(f"set {s.tag}: {s.code} corrects gold texts (a gold version, I-367): its reads are named "
                           f"{s.code}.{{model}}.<decode> (ReadSet.name)")
            continue
        rest = s.name.replace("{model}", "")
        fs = E.frozen_set_of_run(s.name.replace("{model}", "m"))
        if s.name.count("{model}") != 1 or "{" in rest or "}" in rest or fs is None or fs[0] != s.code:
            bad.append(f"set {s.tag}: name {s.name!r} holds {{model}} once and names its set {s.code} "
                       f"(<code>[-seld].{{model}}.<decode>; it names {fs[0] if fs else 'no frozen set'})")
    return bad


def power_report(ctx: Ctx, tj: Trunk, pairs_type: type) -> None:
    """Before any training (I-354): per Pairs comparison, the smallest effect the trunk's tier detects on its set
    (power .80, alpha .05; cuneiform.power) from the set's reference pair (power.REF_PAIRS, or the nearest set it is a
    forward version of), its sigma and the pairs' count as seeds. A trunk states no target, so the set's equivalence
    band (delta) stands in for it, said so. A report only, never a stop: the trunk's decide() is the spec's own and
    implements its tier, so the lead reads it; a set with no reference pair is named. PAIRS_TYPE: trunk.Pairs (passed,
    so this module does not import trunk)."""
    import numpy as np

    from .. import power as PW
    ctx.head(f"the power of each comparison (tier {tj.tier}; I-354)")
    by = {s.tag: s for s in tj.sets}
    for c in tj.compare:
        if not isinstance(c, pairs_type):
            continue
        s = by[c.tag]
        ref = next(((*PW.ref_pair(x), x) for x in E.forward_chain(s.code) if x in PW.REF_PAIRS), None)
        if ref is None:
            ctx.say(f"  {c.label} ({s.code}): no reference pair: power not estimated")
            continue
        ra, rb, why, of = ref
        try:
            ca, cb = SCC.sign_counts(ra, str(ctx.runs())), SCC.sign_counts(rb, str(ctx.runs()))
        except (FileNotFoundError, ValueError, KeyError, SystemExit) as e:
            ctx.say(f"  {c.label} ({s.code}): the reference reads cannot be read ({e}): power not estimated")
            continue
        ids = sorted(set(ca) & set(cb) & set(S.frozen().get(s.code) or set(ca)))
        if len(ids) < 2:
            ctx.say(f"  {c.label} ({s.code}): the reference pair shares {len(ids)} tablet(s): power not estimated")
            continue
        pw = PW.check(s.code, np.array([ca[p] for p in ids], float), np.array([cb[p] for p in ids], float),
                      sigma=s.sigma, tier=tj.tier, target=s.delta, seeds=len(c.pairs),
                      delta=PW.NONINF_DELTA if tj.tier == "adopt-cheap" else None,
                      source=f"{ra} : {rb}" + (f" ({of}'s pair)" if of != s.code else "") + f"; {why}")
        ctx.say(f"  {c.label} (target: the set's equivalence band {s.delta}, no target stated): {pw.text()}")


SET_IDENTITY = ("source_run", "set_code", "set_code_how", "set_superseded", "set_report_apart")   # what a read
#   records of the set it read: the only config.json fields in which a read of a forward version's tablets differs from
#   a read of its base set made with the same model, inputs and decode (repro on a subset, I-396) or of a gold version
#   from a read of its base (repro without the tablets whose gold it corrects, I-398). set_report_apart: the near-copy
#   pairs the tablets read passed (I-392, information only), so it follows the tablets (I-401). The edges record's
#   set-naming text and the words written after the read are no settings anywhere (ondisk.RunConfig.canonical)


def _subset_f1(runs: Path, run: str, pids: set[str]) -> float:
    """RUN's pooled sign F1 on PIDS only (the per-tablet counts, pooled as paired_ci pools them)."""
    import numpy as np

    from .. import scorecache as SC
    from ..pooled import sign_f1
    sc = SC.tablet_scores(run, "sign", runs_dir=runs)
    return sign_f1(np.array([(sc[p]["pred_signs"], sc[p]["matched_pred"], sc[p]["gold_visible"],
                              sc[p]["matched_visible"]) for p in sorted(pids)], float))


def repro(ctx: Ctx, tj: Trunk, run_name: Callable[[Trunk, str, str], str], trained: set[str]) -> int:
    """A model read again here must read as the earlier job read it (|dF1| <= rule6.repro), like with like only: a
    pair read with another read config is printed with what differs, not flagged (pj_repro). The earlier read is
    <repro_prefix><repro_tag or tag>-<model>. When it holds a strict superset of this read's tablets (a read of the
    base set a forward version is cut from, I-396), the two are compared on this read's tablets and may differ only in
    the set they name (SET_IDENTITY); so are a read of a gold version and one of its base (the same tablets, I-398),
    on the tablets whose gold neither corrects; other tablet sets are printed, not flagged. A tablet this read scores 0 that the
    earlier read scores above rule6.zero_ctl is a flag too. Models in TRAINED (trained by this job) are skipped.
    RUN_NAME: trunk.run_name (passed, so this module does not import trunk). Returns the flags."""
    if not tj.repro_prefix or ctx.mode != "run":
        return 0
    ctx.head(f"re-reads against {tj.repro_prefix}*")
    n = 0
    for s in tj.sets:
        for m in (tj.controls[s.period].model, *s.models):
            if m not in trained:
                n += _repro_one(ctx, tj, run_name(tj, s.tag, m), f"{tj.repro_prefix}{s.repro_tag or s.tag}-{m}")
    ctx.say(f"REPRO: {n} flag(s)")
    return n


def _gold_apart(new: str, old: str) -> set[str]:
    """The tablets two reads are scored on different gold texts of: those a gold version corrects (runs.set_gold),
    when the reads are named after different gold (runs.gold_set_of_run; I-398: a read of nb-ebl-valv2 against one of
    nb-ebl-val); empty when both are scored on the same gold."""
    from .. import runs as RU
    a, b = RU.gold_set_of_run(new), RU.gold_set_of_run(old)
    return set() if a == b else {p for g in (a, b) if g for p in RU.set_gold(g)}


def _repro_one(ctx: Ctx, tj: Trunk, new: str, old: str) -> int:
    flag, line = repro_pair(ctx.runs(), new, old, tj.rule6.repro, tj.rule6.zero_ctl)
    ctx.say(line)
    return flag


def repro_pair(runs: Path, new: str, old: str, repro: float, zero_ctl: float) -> tuple[int, str]:
    """(flag, line): the read NEW against the earlier read OLD of the same model, both found by name under the runs
    root RUNS (see repro): the one repro rule of the trunk flow and pairjob's pj_repro (2026-12-02, I-401: pj_repro
    compared like with like on the same tablets only). REPRO: the |dF1| that flags; ZERO_CTL: a tablet at F1 0 here
    that the earlier read scores above it flags."""
    from cuneiform.paths import repo_files as AR

    def rd(r: str) -> Path:
        return AR.run_dir(r, runs=runs)
    if not (rd(old) / "summary.json").is_file():
        return 0, f"{new}: no earlier read {old} to compare with"
    sm = [ODF.RunSummary.read(rd(r) / "summary.json").as_dict()["sign"] for r in (new, old)]
    pt0, pt1 = sm[0]["per_tablet"], sm[1]["per_tablet"]
    subset, apart = set(pt0) < set(pt1), _gold_apart(new, old) & set(pt0)
    why = (["tablets"] if set(pt0) != set(pt1) and not subset else []) + OD.config_differences(
        rd(new) / "config.json", rd(old) / "config.json", OD.READ_STAMP + (SET_IDENTITY if subset or apart else ()),
        raw_accuracy=True)   # an F1 repro (ondisk.RAW_ACCURACY_NEUTRAL)
    if why:
        return 0, (f"{new}: F1 {sm[0]['f1']:.4f}; earlier {old}: {sm[1]['f1']:.4f}: no repro check (read "
                   f"differently: {', '.join(why)})")
    ids = set(pt0) - apart                 # the tablets both reads are scored on the same gold of
    f_new = _subset_f1(runs, new, ids) if apart else sm[0]["f1"]
    f_old = _subset_f1(runs, old, ids) if subset or apart else sm[1]["f1"]
    on = (f" on this read's {len(pt0)} of its {len(pt1)} tablets" if subset else "") + (
        f" on {len(ids)} tablets (without {' '.join(sorted(apart))}, scored on other gold texts: a gold version)"
        if apart else "")
    zero = sorted(q for q in ids if pt0[q].get("f1", 0) == 0 and pt1[q].get("f1", 0) > zero_ctl)
    moved = sum(pt0[q].get("f1") != pt1[q].get("f1") for q in ids)
    notes = (["the re-read moved"] if abs(f_new - f_old) > repro else []) + (
        [f"F1 0 where the earlier read reads > {zero_ctl}: {' '.join(zero)}"] if zero else [])
    return int(bool(notes)), (f"{new}: F1 {f_new:.4f}; earlier {old}: {f_old:.4f}{on}; tablets whose F1 moved: "
                              f"{moved}" + ("   <- RULE 6: " + "; ".join(notes) if notes else ""))


def check_words(ctx: Ctx, tj: Trunk) -> None:
    """Before any read: each read set's word model of record (steps.check_words: a period without one stops; a
    set whose tablets trained it gets no words, said once)."""
    if tj.sets:
        S.check_words(ctx, [s.code for s in tj.sets])


def add_words(ctx: Ctx, tj: Trunk, runs: dict[tuple[str, str], str]) -> None:
    """After the verdict (in a plan: after the comparisons): every read of the job (RUNS: {(tag, model): run}) gets its
    words (steps.words: add_words.py on the CPU, kept when current), so a read that becomes a read of record carries
    them. The words never change a score or the verdict."""
    if not runs:
        return
    code = {s.tag: s.code for s in tj.sets}
    ctx.head("the words of every read (IDEAS I-306)")
    for (tag, _m), run in sorted(runs.items()):
        S.words(ctx, run, code[tag])


def exclude_file(ctx: Ctx, name: str, env: dict[str, str]) -> None:
    """The model NAME's EXCLUDE_PIDS and EXCLUDE_FACES files (ENV, the job's variables) exist in the checkout. A
    benchmark list the code's own checkout adds (I-404: a branch's new exclusion list, rehearsed or planned against the
    main checkout before the merge) is a stand-in there: a rehearsal reads the code's copy (ENV then names it by its
    absolute path, in the rehearsal only), a plan lists the command as the run will issue it; a run stops."""
    from cuneiform.paths import repo_files as AR
    for var in ("EXCLUDE_PIDS", "EXCLUDE_FACES"):
        ex = env.get(var)
        if not ex or ctx.path(ex).is_file():
            continue
        own = AR.resolve(S.LIB_ROOT / ex, S.LIB_ROOT)
        if ctx.mode == "run" or not str(ex).replace("\\", "/").startswith("benchmark/") or not own.is_file():
            ctx.stop(f"{name}: {var} {ex} missing")
            continue
        ctx.standin(f"{name}: {var} {ex} is not in {ctx.root} yet (this code's checkout adds it: {own}); the run "
                    "reads the checkout's own copy")
        if ctx.mode == "rehearse":
            env[var] = own.as_posix()


def apart_ids(ctx: Ctx, files: tuple[str, ...], ids: set[str], said: str) -> set[str]:
    """The tablets of IDS that report-apart lists FILES name (I-404, I-442: the control's lineage holds copies the
    lineage hits do not see), said after SAID; ctl_trained adds them, so the pairs leave them out on both sides. A
    missing list stops."""
    got: set[str] = set()
    for f in files:
        p = ctx.path(f)
        if not ctx.check(p.is_file(), f"report-apart list {f} missing"):
            continue
        got |= set(p.read_text(encoding="utf-8").split()) & ids
    ctx.say(said + (f"; the report-apart lists {', '.join(files)} name {len(got)} of its tablets (added)"
                    if files else ""))
    return got


def relatives_apart(ctx: Ctx, ids: set[str], models: list[Path], ctl_run: str) -> set[str]:
    """The tablets of IDS whose same-object record (or a composite derived from it) the lineage of one of MODELS (the
    control's, and in a run every model read) or the LM of the control's read CTL_RUN trained on (IDEAS I-474, the
    review's F3 and F4: cleansubset.relatives_apart): ctl_trained adds them, so the pairs leave them out on both sides,
    by rule, for every set and model (K.2936 for any model descending from mp-face-30). Outside a run the LM is the
    stand-in's. An input that cannot be told stops (rule 4, the fifth review): a control read with no config.json, one
    decoded with an LM it does not name, a lineage or LM whose training data cannot be told."""
    from .. import cleansubset as CS
    lm = None
    if ctx.mode == "run":
        rc = OD.RunConfig.read_if(ctx.run_dir(ctl_run) / "config.json")
        cfg = rc.as_dict() if rc is not None else {}
        lm = (cfg.get("lm") or {}).get("path") if isinstance(cfg.get("lm"), dict) else None
        ctx.check(rc is not None and (lm is not None or "LM" not in str(cfg.get("decoding") or "")),
                  f"{ctl_run}: its config.json names no LM for a read decoded with one (or is missing): the "
                  "same-object records to report apart cannot be told (I-474)")
    else:
        ctx.standin(f"{ctl_run}: the LM read and the models trained in the job are the run's (the same-object records "
                    "reported apart are computed on the control's lineage alone)")
    got, unknown = CS.relatives_apart(ids, [CS.lineage_inputs(m) for m in models]
                                      + ([CS.lm_inputs(lm)] if lm else []))
    for why in unknown:
        ctx.check(False, f"the same-object records to report apart cannot be told for an input ({why}) (I-474)")
    for t, why in got.items():
        ctx.say(f"  REPORTED APART (I-474, the same object in training): {t}: {'; '.join(why)}")
    return set(got)


# The words of apart_unlisted's stop: a completed job whose control holds such records stops here on a rerun (the
# fifth review: its comparisons were never set up to leave them out; tests pin the stop).
APART_STOP = "set ReadSet.ctl_trained so the pairs report them apart"


def apart_unlisted(ctx: Ctx, code: str, ctls: list[Path], lm: str) -> None:
    """A set without ctl_trained (its pairs take every tablet) whose tablets' same-object records the control's lineage
    (CTLS: its model, or none while a plan leaves a pending control to the run, pending.lineage_models) or the recipe's
    LM trained on stops (I-474, the review's F4): set ctl_trained so they are reported apart."""
    from .. import cleansubset as CS
    ids = next((set(i) for c, _r, i, _s in E.frozen_sets() if c == code), None)
    if not ctx.check(ids is not None, f"{code}: no frozen set of that code (I-474's same-object check)"):
        return
    got, unknown = CS.relatives_apart(ids or set(), [*(CS.lineage_inputs(c) for c in ctls), CS.lm_inputs(lm)])
    for why in unknown:
        ctx.check(False, f"{code}: the same-object records in the control's inputs cannot be told ({why}) (I-474)")
    ctx.check(not got, f"{code}: the control's lineage or LM trained on the same object as {sorted(got)[:5]} "
                       f"(I-474): {APART_STOP}")


def reg_diff(ctx: Ctx, names: tuple[str, str], files: tuple[str, str], allow: str) -> None:
    """reg.py diff A B --allow ALLOW (NAMES; FILES: the models whose records are compared, a stand-in outside a run):
    exit 0 or 1, a RESULT line, no XX line beyond the allowed fields (pj_regdiff). On stand-ins a difference is the
    stand-ins' (listed, not counted). A rehearsal against another checkout runs this library's reg.py (its recipe
    fields, e.g. I-462's averaged_epochs) on that checkout (--root), its caches in the system's temporary directory
    (nothing written into the checkout), as power.py pool and lineage_plan.py run the library's own."""
    import re
    import tempfile
    from pathlib import Path
    (a, b), (sa, sb) = names, files
    head = [(S.LIB_ROOT / "scripts/docs/reg.py").as_posix(), "--root", ctx.root.as_posix(), "--cache",
            (Path(tempfile.gettempdir()) / f"{ctx.job}-regcache").as_posix()]         if ctx.mode == "rehearse" and ctx.root != S.LIB_ROOT else ["scripts/docs/reg.py"]
    rc, text = ctx.run([*head, "diff", sa, sb, "--allow", allow], capture=True, check=False,
                       what=f"reg.py diff {a} {b}")
    if rc is None:
        return
    if rc not in (0, 1):
        ctx.stop(f"reg.py diff {sa} {sb} failed (exit {rc})")
    elif not re.search(r"^RESULT: ", text, re.M):
        ctx.stop(f"reg.py diff {sa} {sb} printed no RESULT line")
    else:
        xx = [ln.strip() for ln in text.splitlines() if ln.startswith("  XX ")]
        if xx:
            (ctx.standin if (sa, sb) != (a, b) else ctx.stop)(
                f"reg.py diff {sa} {sb}: differences beyond the intended ones ({allow}): {xx}")


# Guard settings a job may pass to train_face.py: not in its recorded recipe env (RECIPE_ENV; I-506 moved guards out of
# the recipe) but in meta.json's carved_out_in_training, under the part named here (I-423 stopped on them, 2026-12-09)
GUARD_ENV = {"PRE_SEAL": "sealed", "SAME_OBJECT_KNOWN": "same_object_known"}


def env_problem(name: str, meta: dict[str, Any], want: dict[str, str]) -> str | None:
    """What differs between the env a trunk job set (WANT) and the trained model's record (META), or None: the recipe
    env exactly, and each guard setting by what meta.json says it let through."""
    carved = meta.get("carved_out_in_training") or {}
    for k, part in GUARD_ENV.items():
        if k in want and part not in carved:
            return f"{name}: the job set {k}, and meta.json's carved_out_in_training records no {part!r}"
    got = (meta.get("recipe") or {}).get("env") or {}
    rest = {k: v for k, v in want.items() if k not in GUARD_ENV}
    return None if got == rest else f"{name}: trained with env {got}, the job set {want}"


OOM = re.compile(r"OutOfMemoryError|CUDA out of memory")


def train_attempt(ctx: Ctx, name: str, cmd: tuple[list[str], dict[str, str], tuple[str, ...]], log: Path,
                  writes: str) -> None:
    """One train_face attempt of model NAME (CMD: its argv, env and unset), output appended to LOG. An out-of-memory in
    this attempt's part of the log stops the job, never retried: a resume replays the same batches into the same error
    (I-565: the batch plan is the spec's, never shrunk; a cap such as PYTORCH_CUDA_ALLOC_CONF per_process_memory_fraction
    turns a Windows spill into this error). Any other failure is left to the caller's retry."""
    start = log.stat().st_size if log.is_file() else 0
    rc, _ = ctx.run(cmd[0], cmd[1], cmd[2], log=log, check=False, writes=writes)
    if not rc or not log.is_file():
        return
    with open(log, "rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", errors="replace")
    if OOM.search(text):
        ctx.stop(f"{name} ran out of GPU memory ({log.name}): not retried (a resume replays the same batches); the "
                 "batch plan is the spec's, never shrunk: change it in the spec, with its reason")
