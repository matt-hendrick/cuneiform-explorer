"""A trunk spec's own terms (trunk.validate): its fields and tier, its models and their gates, its read sets, read
diffs and comparisons, its controls, a job that ends at a gate, and the previous stage. Kept apart from trunk.py (its
size); each function returns what is wrong, in the order trunk.validate reports it."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import trunkstrata as TSR
from .trunkgates import _chain

if TYPE_CHECKING:
    from .trunk import CI, Gate, Pairs, RecordCI, Trunk

ON_PASS = ("train", "end")


def head_terms(tj: Trunk, names: list[str]) -> list[str]:
    """The card, the stated fields, the tier, the models' names and a reads-only job's training fields."""
    bad: list[str] = []
    if not re.fullmatch(r"I-\d{3}", tj.card):
        bad.append(f"card {tj.card!r}: I-NNN")
    bad.extend(f"{f}: state it" for f in ("title", "question", "prediction", "rule", "run_prefix", "gold_parse")
               + (("inputs",) if tj.sets else ()) if not str(getattr(tj, f)).strip())
    from .. import power as PW
    if tj.tier not in PW.TIERS:
        bad.append(f"tier {tj.tier!r}: one of {', '.join(PW.TIERS)}")
    if len(set(names)) != len(names) or not (names or tj.sets):
        bad.append(f"models: distinct names, at least one, or none in a reads-only job with sets ({names})")
    if not names and (tj.train_periods or tj.train_holds):
        bad.append("a reads-only job (no models) states no training periods or tokens")
    return bad


def model_terms(tj: Trunk, names: list[str]) -> list[str]:
    """Each model: its init trained before it, its changes with reasons, its gates, its diffs."""
    bad: list[str] = []
    seen: set[str] = set()
    for m in tj.models:
        if m.init in names and m.init not in seen:
            bad.append(f"{m.name}: init {m.init} is trained later in the job")
        bad.extend(f"{m.name}: change {c.var}: no reason" for c in m.changes if not c.reason.strip())
        if len({c.var for c in m.changes}) != len(m.changes):
            bad.append(f"{m.name}: a variable changed twice")
        bad += _gate_terms(m.name, m.gate)
        for other, allow in m.diffs:
            if other == m.name or not allow:
                bad.append(f"{m.name}: diff against {other}: another model and an allow list")
        seen.add(m.name)
    return bad


def _gate_terms(name: str, gate: Gate | None) -> list[str]:
    """A model's gate and the chain of gates after it."""
    bad: list[str] = []
    if gate and (gate.at < 1 or not gate.epochs or max(gate.epochs) > gate.at
                 or gate.need < (0 if gate.behind_max is not None else 1)):
        bad.append(f"{name}: gate epochs {gate.epochs} must end at or before its epoch {gate.at}")
    g = gate
    while g is not None and g.then is not None:
        if g.middle is None or not 1 <= g.middle < g.need or g.then.at <= g.at or max(g.then.epochs) > g.then.at:
            bad.append(f"{name}: gate at {g.at}: a next gate needs middle in [1, need) and a later epoch")
        g = g.then
    chain = _chain(gate)
    if any(x.on_pass not in ON_PASS for x in chain):
        bad.append(f"{name}: a gate's on_pass is one of {', '.join(ON_PASS)}")
    elif len({x.on_pass for x in chain}) > 1:
        bad.append(f"{name}: every gate of a chain ends the job on a pass, or none does")
    return bad


def set_terms(tj: Trunk, names: list[str]) -> list[str]:
    """The read sets (distinct tags, a control per period, read once each, sigma and delta) and the read diffs."""
    bad: list[str] = []
    tags = [s.tag for s in tj.sets]
    if len(set(tags)) != len(tags):
        bad.append(f"sets: distinct tags ({tags})")
    for s in tj.sets:
        if s.period not in tj.controls:
            bad.append(f"set {s.tag}: no control for period {s.period}")
        elif tj.controls[s.period].model in s.models:
            bad.append(f"set {s.tag}: the control is read first, not among the models")
        if len(set(s.models)) != len(s.models):
            bad.append(f"set {s.tag}: a model read twice")
        if s.sigma < 0 or s.delta <= 0:
            bad.append(f"set {s.tag}: sigma {s.sigma}, delta {s.delta}")
    for a, b, allow in tj.read_diffs:
        if a == b or not allow.strip() or a in names or b in names:
            bad.append(f"read_diffs {a} -> {b}: two models the job does not train, and an allow list")
    return bad


def compare_terms(tj: Trunk, ci: type[CI], record_ci: type[RecordCI], pairs: type[Pairs]) -> list[str]:
    """The comparisons (CI, RECORD_CI, PAIRS: trunk's classes, passed so this module does not import trunk): distinct
    labels, each over a set of the job and the models read on it."""
    bad: list[str] = []
    by = {s.tag: s for s in tj.sets}
    labels = [c.label for c in tj.compare if isinstance(c, pairs)]
    if len(set(labels)) != len(labels):
        bad.append(f"compare: labels must be distinct ({labels})")
    for c in tj.compare:
        if not isinstance(c, (ci, record_ci, pairs, TSR.Pooled)):
            bad.append(f"compare: {c!r} is no CI, RecordCI, Pairs or Pooled")
            continue
        s = by.get(c.tag)
        if s is None:
            bad.append(f"compare {c}: no set {c.tag}")
            continue
        read = {tj.controls[s.period].model, *s.models} if s.period in tj.controls else set(s.models)
        ms = ([c.control, *c.arms] if isinstance(c, ci) else list(c.arms) if isinstance(c, record_ci)
              else [m for p in c.pairs for m in p])
        if any(m not in read for m in ms):
            bad.append(f"compare {c.label if isinstance(c, pairs) else c.title}: models not read on {c.tag}: "
                       f"{sorted(set(ms) - read)}")
        if isinstance(c, record_ci) and (not c.record.strip() or not c.arms or c.sigma < 0):
            bad.append(f"compare {c.title}: a record run, at least one arm and sigma >= 0")
        if c.exclude == "ctl_trained" and not s.ctl_trained:
            bad.append(f"compare on {c.tag}: exclude ctl_trained, but the set lists none (ReadSet.ctl_trained)")
    return bad


def end_terms(tj: Trunk, names: list[str]) -> list[str]:
    """The controls (none trained by the job), a job that ends at a gate (no reads, no decide) and the previous
    stage."""
    bad: list[str] = []
    for p, c in tj.controls.items():
        if c.model in names:
            bad.append(f"control {c.model} of {p} is trained by the job")
    ends = [m.name for m in tj.models if m.gate and m.gate.on_pass == "end"]
    if ends:
        if ends != [names[-1]]:
            bad.append(f"a gate that ends the job on a pass is on the last model only ({ends}): nothing after it runs")
        if tj.sets or tj.compare:
            bad.append("the job ends at a gate: no reads or comparisons (they would never run; the next stage's)")
        if tj.decide is not None:
            bad.append("decide: None when the job ends at a gate (the gate decides)")
    elif not callable(tj.decide):
        bad.append("decide: a function of the outcomes")
    return bad + _previous_terms(tj, names)


def _previous_terms(tj: Trunk, names: list[str]) -> list[str]:
    """The previous stage (After): its job and verdict, and a model this job trains."""
    bad: list[str] = []
    a = tj.after
    if a is not None:
        if not a.job.strip() or not a.verdict.strip():
            bad.append("after: the previous stage's job and the verdict it must hold")
        if a.model not in names:
            bad.append(f"after: {a.model} is not trained by this job (it resumes the previous stage's checkpoint)")
    return bad
