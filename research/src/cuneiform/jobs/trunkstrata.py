"""The trunk flow's strata and its rule-6 exception for a read of record made by another model (IDEAS I-448 (b): I-404's
stage 4 reads mb-kassite-val, MB's eBL-photo val stratum, by photo source; src/cuneiform/jobs/trunk.py). Kept apart
from trunk.py, whose size the strict checks hold.

  stratum      a Pairs comparison with ONLY = (label, value) is made on the set's tablets whose set label
               (evalsets.SET_LABELS) is that value: the others join the pair's exclusions, written to
               logs/<job>-<label>-exclude.txt; a tablet without the label stops (rule 4)
  record_rule  rule 6's comparison of the control's read with the set's read of record, unless the set states why not
               (ReadSet.record_not_compared: the record was read by another model, so there is nothing to reproduce)
  Pooled       one (control, arm) pair pooled over several read sets (owner 2026-12-03: I-404's MB verdict on
               mb-val3v3 + mb-kassite-val): scripts/metrics/power.py pool (cuneiform.power.pool) with the stated weights
               and spread, each set without its exclusion (ctl_trained), each set's sigma, one equivalence band; written
               as widened_pairs.py writes a pair, so the decision rule reads it as any Pairs label
  pair_json    a Pairs or Pooled comparison run (widened_pairs.py or power.py pool), its JSON's path
  pair_terms   validate's terms for all of them
  early_reads  a set whose inputs no read has used yet (ReadSet.early, its reason) has its CONTROL read at the first GPU
               step, right after the inputs are built and before any training: an input or read failure then shows
               before the training's GPU hours, not after them (I-404 stage 4's mbkas). It is the control read the job
               makes later anyway, under the same name, env and inputs: face_infer's RESUME=1 keeps it then."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import evalsets as E
from . import steps as S

if TYPE_CHECKING:
    from collections.abc import Callable

    from .context import Ctx
    from .trunk import Pairs, ReadSet, Trunk, _State


POWER = "scripts/metrics/power.py"      # pool's --exclude / --equiv / --pairs-json are I-448's: a rehearsal against
#                                        another checkout runs this library's copy, as lineageplan runs its plan script


@dataclass(frozen=True)
class Pooled:
    """A (control, arm) pair pooled over the read sets TAGS (the first is TAG): d = sum_s w_s (F1_arm,s - F1_ctl,s),
    WEIGHTS "gold" (each set's share of the visible gold signs of the tablets compared), "equal" or numbers; SPREAD
    "shared" (one model reads every set) or "independent"; each set's sigma its ReadSet's; EQUIV the band; WHY the
    weights' reason. Each set leaves out its EXCLUDE ("ctl_trained": the set's list)."""
    label: str
    tag: str
    pairs: tuple[tuple[str, str], ...]
    tags: tuple[str, ...]
    weights: str
    spread: str
    equiv: float
    why: str
    exclude: str | None = "ctl_trained"
    only: None = None


def stratum(ctx: Ctx, out: Callable[[str], str], s: ReadSet, c: Pairs, ex: str | None) -> str | None:
    """The exclude file of pair C on set S: EX as it is when C names no stratum; else EX's tablets (if any) and every
    tablet of the set whose set label is not the stratum's value, written where OUT puts logs/<job>-<label>-exclude.txt
    (a plan computes it and writes nothing)."""
    if c.only is None:
        return ex
    field, value = c.only
    lab = json.loads(E.bench(E.SET_LABELS).read_text(encoding="utf-8"))["labels"]
    ids = set(S.frozen()[s.code])
    none = sorted(p for p in ids if field not in (lab.get(p) or {}))
    ctx.check(not none, f"{c.label}: {s.code}'s tablets {none[:5]} have no set label {field!r} ({E.SET_LABELS})")
    left = {p for p in ids if str((lab.get(p) or {}).get(field)) != value}
    if ex and ctx.mode != "plan":
        left |= set(ctx.path(ex).read_text(encoding="utf-8").split())
    ctx.say(f"{c.label}: the stratum {field} = {value} of {s.code}: {len(ids) - len(left)} of its {len(ids)} tablets "
            f"(the others and the pairs' exclusions left out)")
    f = out(f"logs/{ctx.job}-{c.label}-exclude.txt")
    if ctx.mode != "plan":
        ctx.path(f).parent.mkdir(parents=True, exist_ok=True)
        ctx.path(f).write_text("".join(f"{i}\n" for i in sorted(left)), encoding="utf-8")
    return f


def early_reads(ctx: Ctx, tj: Trunk, st: _State, run_name: Callable[[Trunk, str, str], str], face_infer: tuple[str, ...]) -> None:
    """The control reads of the sets that state ReadSet.early, made now (ST: trunk._State; RUN_NAME, FACE_INFER: the
    trunk's own, passed so this module does not import trunk)."""
    for s in tj.sets:
        if not s.early:
            continue
        ctl = tj.controls[s.period].model
        run = run_name(tj, s.tag, ctl)
        ctx.head(f"the control read of {s.code} now, before any training: {s.early}")
        env, unset = st.read_env.get(s.tag, ({}, ()))
        ctx.run([*face_infer, f"data/models/{ctl}", st.src.get(s.tag, "?"), run],
                {**env, **st.inputs.get(s.tag, {}), "RESUME": "1"}, unset,
                writes=f"runs/{run} (a GPU read, before the training)", what=f"face_infer {run} (early)")


def record_rule(s: ReadSet, ctl_f1: float, record_f1: float | None, limit: float) -> tuple[str, int]:
    """(note, flags) of rule 6's check of the control's read (CTL_F1) against the set's read of record (RECORD_F1):
    a flag when they differ by more than LIMIT, unless S states why they are not compared."""
    if s.record_not_compared:
        return f"   (shown, not compared: {s.record_not_compared})", 0
    if record_f1 is not None and abs(ctl_f1 - record_f1) > limit:
        return f"   <- RULE 6: more than {limit} from the read of record", 1
    return "", 0


@dataclass(frozen=True)
class Lookups:
    """What pair_json asks the trunk: OUT(rel) a log file's path, RUN(tag, model) the read's run, EXCLUDE(tag, exclude)
    the set's exclusion file (ctl_trained's list, or a file)."""
    out: Callable[[str], str]
    run: Callable[[str, str], str]
    exclude: Callable[[str, str | None], str | None]


def pair_json(ctx: Ctx, c: Pairs | Pooled, sets: dict[str, ReadSet], lk: Lookups) -> str:
    """Run comparison C (Pairs: widened_pairs.py on its set, a stratum's tablets only; Pooled: power.py pool over its
    sets) and return its JSON's path. SETS: the job's read sets by tag; LK: the trunk's lookups."""
    out, run, exclude = lk.out, lk.run, lk.exclude
    js = out(f"logs/{ctx.job}-{c.label}.json")
    if isinstance(c, Pooled):
        ctx.say(f"== {c.label}: pooled over {', '.join(sets[t].code for t in c.tags)} (weights {c.weights}: {c.why}; "
                f"spread {c.spread}; equivalence +-{c.equiv})")
        items, opts = [], ["--weights", c.weights, "--spread", c.spread, "--equiv", str(c.equiv), "--label", c.label,
                           "--pairs-json", js]
        for t in c.tags:        # the SET=CTL:ARM items together, before the options (argparse's nargs="+")
            s, ex = sets[t], exclude(t, c.exclude)
            items.append(f"{s.code}={run(t, c.pairs[0][0])}:{run(t, c.pairs[0][1])}")
            opts += ["--sigma", f"{s.code}={s.sigma}"] + (["--exclude", f"{s.code}={ex}"] if ex else [])
        ctx.run([POWER if ctx.root == S.LIB_ROOT or ctx.mode == "plan" else (S.LIB_ROOT / POWER).as_posix(), "pool",
                 *items, *opts], writes=None, what=f"power.py pool {c.label}")      # the library's own copy (its options)
        return js
    s = sets[c.tag]
    ex = stratum(ctx, out, s, c, exclude(c.tag, c.exclude))
    ctx.run(["scripts/metrics/widened_pairs.py", "--sigma", str(s.sigma), "--equiv", str(s.delta), "--label",
             c.label, "--json", js, *(["--exclude", ex] if ex else []),
             *[f"{run(c.tag, a)}:{run(c.tag, b)}" for a, b in c.pairs]], writes=None, what=f"widened_pairs {c.label}")
    return js


def pair_terms(tj: Trunk) -> list[str]:
    """validate's terms: a stratum names a set label and its value; a pooled pair names one (control, arm) pair read
    on each of its sets (the first its tag), stated weights, spread, band and reason, and a label no other comparison
    has."""
    bad = [f"compare {c.label}: only names a set label and its value" for c in tj.compare
           if getattr(c, "only", None) is not None and not all(str(x).strip() for x in c.only)]
    by = {s.tag: s for s in tj.sets}
    labels = [c.label for c in tj.compare if hasattr(c, "label")]
    for c in tj.compare:
        if not isinstance(c, Pooled):
            continue
        if len(c.pairs) != 1 or len(c.tags) < 2 or c.tags[0] != c.tag or any(t not in by for t in c.tags):
            bad.append(f"compare {c.label}: one pair over two or more read sets, the first its tag ({c.tags})")
            continue
        read = [{tj.controls[by[t].period].model, *by[t].models} for t in c.tags]
        if any(m not in r for r in read for m in c.pairs[0]):
            bad.append(f"compare {c.label}: {c.pairs[0]} is not read on every set of {c.tags}")
        if c.weights not in ("gold", "equal") and len(c.weights.split(",")) != len(c.tags):
            bad.append(f"compare {c.label}: weights gold, equal or one number per set")
        if c.spread not in ("shared", "independent") or c.equiv <= 0 or not c.why.strip():
            bad.append(f"compare {c.label}: a spread (shared / independent), a band > 0 and the weights' reason")
        if labels.count(c.label) != 1:
            bad.append(f"compare {c.label}: a label no other comparison has")
    return bad
