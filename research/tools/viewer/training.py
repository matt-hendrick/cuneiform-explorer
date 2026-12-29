"""The Training page's data (#training; IDEAS I-246, I-305; split from dash.py 2026-12-02): a model's whole chain of
training stages, its epochs against a control, the recipe difference, and what its init carried over (a heads-only
init, I-081's ConvNeXt trunk, is a boundary of the chain), from the registry's models, epochs, lineage and
comparisons tables (dash.STORE). The default control is the first comparison a job made with the model (a traced
reg.py diff, an epoch gate, a spec's curve_vs), else its parent."""
from __future__ import annotations

import json
from typing import Any, cast

import dash as D
import dash_reports as DR
import dash_tablets as DT

from cuneiform import ondisk_files as ODF
from cuneiform.registry import model_state as MS
from cuneiform.registry import database as RG
from cuneiform.registry import recipe_diff as RDIF

STAGE_COLS = ("kind", "data_dirs", "n_train", "val_pids_n", "init", "init_kind", "seed", "epochs", "lr_scale", "keep",
              "kept_epoch", "averaged_epochs", "best_ser", "kept_ser", "job", "trained", "encoder", "encoder_init",
              "init_carries", "unfinished")


def curve_models() -> dict[str, Any]:
    reg = D.STORE.need(*D.TRAINING)
    df = reg.df("SELECT model, count(*) AS epochs, min(val_ser) AS best FROM epochs GROUP BY 1 ORDER BY 1")
    return {"models": DT.records(df)}


def _epochs(reg, models: list[str]) -> dict[str, list[dict[str, Any]]]:
    df = reg.df("SELECT model, epoch, loss, val_ser, train_s, steps, s_per_step, source, val_by_period FROM epochs "
                "WHERE model IN (SELECT unnest(?)) ORDER BY model, epoch", [models])
    rows = DT.records(df)
    for r in rows:
        r["val_by_period"] = json.loads(r["val_by_period"]) if r["val_by_period"] else None
    return {m: [r for r in rows if r["model"] == m] for m in models}


REPLICATE = {"seed", "init"}    # a reg.py diff allowing only these (or nothing): a replicate, the run-to-run spread


def ancestors(reg, model: str) -> tuple[list[tuple[str, Any]], str, list[str]]:
    """([(ancestor, how it initialised the next stage)] root first, where they come from, the merged models where the
    walk stopped). The lineage table, one depth at a time: a depth with several ancestors is a weight-space merge
    (merge_models.py: its lineage holds every merged model's chain), where the single chain ends (its parents are
    returned instead). A model with no lineage rows (one still training: meta.json, which records the lineage, is
    written at the end) starts from its init in the models table (the traced training command)."""
    rows = reg.rows("SELECT depth, ancestor, via FROM lineage WHERE model = ? ORDER BY depth, ancestor", [model])
    src = "the lineage table"
    pre: list[tuple[str, Any]] = []
    if not rows:
        r = reg.rows("SELECT init, init_kind, recipe_source FROM models WHERE model = ?", [model])
        p = str(r[0][0]).removeprefix("data/models/") if r and r[0][0] and str(r[0][0]).startswith("data/models/") \
            else None
        if not (p is not None and reg.rows("SELECT 1 FROM models WHERE model = ?", [p])):
            return [], "no ancestors in the lineage table", []
        src, pre = f"no lineage rows yet: the init {p} from the models table ({r[0][2]}), then {p}'s lineage", [(p, r[0][1])]
        rows = [(d + 1, a, v) for d, a, v in reg.rows("SELECT depth, ancestor, via FROM lineage WHERE model = ? "
                                                         "ORDER BY depth, ancestor", [p])]
    path = list(pre)
    merged: list[str] = []
    for d in sorted({r[0] for r in rows}):
        at: list[tuple[str, Any]] = [(a, v) for dd, a, v in rows if dd == d]
        if len(at) > 1:
            merged = [a for a, _ in at]
            src += f"; {path[-1][0] if path else model} is a merge of {', '.join(merged)}: the chain stops there"
            break
        path += at
    return path[::-1], src, merged


def gate_verdict(detail) -> str | None:
    """An epoch gate's verdict file (comparisons detail: epoch_gate.py --json) in a few words, read now (a gate
    that has not run yet has no file: None)."""
    if not detail:
        return None
    f = D.ROOT / str(detail)
    if not f.is_file():
        return None
    g = ODF.EpochGate.read(f)                          # checked (I-418)
    eps = ", ".join(map(str, g.epochs))
    return (f"{g.verdict}: {g.ahead} of {len(g.periods)} periods ahead, {g.behind} behind, over epochs {eps}"
            f" (need {g.need}; {detail})")


def default_control(reg, model: str) -> dict[str, Any]:
    """The control a model is compared with when none is named (IDEAS I-305), and why: the first control a job
    compared it with (the comparisons table: a traced `reg.py diff CONTROL MODEL`, a traced epoch gate, or a spec's
    curve_vs; its own training job's first), else its parent (ancestors(): the model it was initialised from; for a
    heads-only init, said: its trunk is not the parent's), else none. A diff allowing only seed / init is a
    replicate (the run-to-run spread), never the default. The other candidates come along as alternatives."""
    own, carries, init, enc_init = (reg.rows("SELECT job, init_carries, init, encoder_init FROM models WHERE model = ?",
                                             [model]) or [(None, None, None, None)])[0]
    pairs, reps, seen = [], [], set()
    for ctl, allow, log, line, job, kind, detail in reg.rows(
            "SELECT control, allow, log, line, job, kind, detail FROM comparisons WHERE arm = ? AND control <> arm "
            "ORDER BY log, line", [model]):
        if ctl in seen:
            continue
        seen.add(ctl)
        whose = "its own job" if job == own else "a job"
        rep = kind == "diff" and set(filter(None, (allow or "").split(","))) <= REPLICATE
        if kind == "gate":
            v = gate_verdict(detail)
            why = (f"{whose}'s epoch gate compared its val curve with {ctl}'s (epoch_gate.py {ctl} {model}, {log}:{line}, "
                   f"{job})" + (f"; verdict {v}" if v is not None else ""))
        elif kind == "curve_vs":
            why = f"{whose}'s spec compares its val curve with {ctl}'s (curve_vs; {log}:{line}, {job})"
        elif rep:
            why = (f"a replicate: {job}{' (its own job)' if job == own else ''} compared it with {ctl} allowing only "
                   f"{allow or 'nothing'} (reg.py diff {ctl} {model}, {log}:{line}): the run-to-run spread")
        else:
            why = f"{whose} compared it with {ctl}: reg.py diff {ctl} {model} --allow {allow} ({log}:{line}, {job})"
        c = {"model": ctl, "how": "replicate" if rep else "job", "why": why}
        (reps if rep else pairs).append((job != own, c))
    cands = [c for _, c in sorted(pairs, key=lambda t: t[0])]       # its own job's pairs first, then log order
    anc, src, merged = ancestors(reg, model)
    gave = MS.carried_label(carries, init, enc_init)
    for a, via in anc[-1:]:
        took = f": {model} took {gave}" if gave is not None and carries != "all" else ""
        hit = [c for c in cands if c["model"] == a]
        if hit:
            hit[0]["why"] += f"; also its parent ({via}{took})"
        else:
            reps = [(o, c) for o, c in reps if c["model"] != a]       # a parent compared as a replicate: the parent
            cands.append({"model": a, "how": "parent", "why": f"its parent: {model} was initialised from {a} "
                          f"({via}; {src}){took}" + ("" if cands else "; no job log traces a comparison (reg.py diff, "
                                                     f"an epoch gate, a curve_vs) with {model} as the arm that is not "
                                                     "a replicate")})
    alts = [c for _, c in reps] + [{"model": m, "how": "merged", "why": f"one of the models {model} merges"}
                                   for m in merged if m not in seen]
    if not cands:
        return {"model": None, "how": "none", "alternatives": alts,
                "why": f"no job log traces a comparison (reg.py diff, an epoch gate, a curve_vs) with {model} as the "
                       f"arm that is not a replicate, and no single parent is known ({src}): name a control"}
    return {**cands[0], "alternatives": cands[1:] + alts}


def chain(reg, model: str) -> dict[str, Any]:
    """The model's whole training chain (IDEAS I-305): its ancestors (ancestors(): the lineage table), root first, then the
    model, each stage with its recipe (the models table; epochs: the planned count) and its epoch rows (rows: the
    epochs table). A stage's length is its last recorded epoch, else its planned epochs (values not recorded), else
    unknown (0 wide, said). Each stage says what its init gave it ("carried": models init_carries in words); a stage
    that took only the heads of the stage before (a new encoder, I-081) is a boundary: the stages before it are the
    ancestry of the heads, not of the trunk ("heads_only": True on them; the trunk's start is that stage's
    encoder_init), so the page never draws them as the model's trunk."""
    anc, src, _merged = ancestors(reg, model)
    names = [a for a, _ in anc] + [model]
    via = dict(anc)        # ancestor -> how it initialised the next stage (face_init / crnn_init)
    info = {r["model"]: r for r in DT.records(reg.df(f"SELECT model, {', '.join(STAGE_COLS)} FROM models "
                                                   "WHERE model IN (SELECT unnest(?))", [names]))}
    eps = _epochs(reg, names)
    stages, at = [], 0
    for i, m in enumerate(names):
        rows, inf = eps[m], info.get(m, {})
        last = max((r["epoch"] for r in rows), default=None)
        n, how = (last, "recorded") if last else (inf.get("epochs"), "planned (no epoch values recorded)") \
            if inf.get("epochs") else (0, "unknown (no epochs recorded or planned)")
        data = json.loads(inf["data_dirs"]) if inf.get("data_dirs") else []
        stages.append({"model": m, "from": names[i - 1] if i else None, "via": via.get(names[i - 1]) if i else None,
                       "start": at, "n": n, "n_how": how, "rows": rows, "data": data,
                       **{k: inf.get(k) for k in STAGE_COLS if k != "data_dirs"},
                       "carried": MS.carried_label(inf.get("init_carries"), inf.get("init"), inf.get("encoder_init"))
                       if i else None})
        at += n or 0
    cut = max((i for i, s in enumerate(stages) if i and s.get("init_carries") == "heads"), default=0)
    for s in stages[:cut]:
        s["heads_only"] = True                  # the heads' ancestry only: the trunk of the stage at `cut` is new
    boundary = None
    if cut:
        b = stages[cut]
        boundary = {"model": b["model"], "from": b["from"], "encoder": b.get("encoder"),
                    "encoder_from": MS.encoder_label(b.get("encoder_init")) or "an unrecorded start"}
    return {"model": model, "stages": stages, "total": at, "lineage": src, "heads_boundary": boundary}


def curves(models: list[str]) -> dict[str, Any]:
    """The epochs table of these models (reg.py epochs / watch), the recipe difference of the first two (registry.diff:
    reg.py diff CONTROL MODEL), and the first model's whole chain. With one model named, the control is
    default_control's (IDEAS I-305); `control` says which and why. `status`: each model's state (models
    "unfinished": where a model with no meta.json yet stands, its recipe read from state.pt; what its init gave it);
    `gates`: the epoch gates its jobs ran against a control (comparisons kind gate), with their verdicts."""
    if not models:
        raise ValueError("curves: name a model (models=a,b)")
    reg = D.STORE.need(*D.TRAINING)
    if len(models) >= 2:
        ctl = {"model": models[1], "how": "given", "why": "named on the page", "alternatives": []}
        dc = default_control(reg, models[0])
        ctl["alternatives"] = [c for c in [dc] + dc["alternatives"] if c.get("model") and c["model"] != models[1]]
    else:
        ctl = default_control(reg, models[0])
        if ctl["model"]:
            models = [models[0], ctl["model"]]
    diff = None
    if len(models) >= 2:
        try:
            lines, status = RDIF.diff(cast("RG.Registry", reg), models[1], models[0])   # a Reader: its rows / df
            diff = {"lines": lines, "status": status, "control": models[1], "arm": models[0]}
        except (KeyError, ValueError) as e:
            diff = {"lines": [str(e)], "status": 1, "control": models[1], "arm": models[0]}
    series = _epochs(reg, models)
    ch = chain(reg, models[0])
    status = {r["model"]: {"unfinished": r["unfinished"], "lineage_source": r["lineage_source"],
                           "carried": MS.carried_label(r["init_carries"], r["init"], r["encoder_init"])}
              for r in DT.records(reg.df("SELECT model, unfinished, lineage_source, init_carries, init, encoder_init "
                                       "FROM models WHERE model IN (SELECT unnest(?))", [models]))}
    gates = [{"control": c, "log": lg, "line": ln, "verdict": gate_verdict(d)}
             for c, lg, ln, d in reg.rows("SELECT control, log, line, detail FROM comparisons WHERE arm = ? AND "
                                          "kind = 'gate' ORDER BY log, line", [models[0]])]
    _, nb = DR.notebook()
    fb = DR.findings_by(nb)
    return {"series": series, "diff": diff, "control": ctl, "chain": ch, "status": status, "gates": gates,
            "findings": {m: [{"id": i, "title": nb.findings[i]["title"]} for i in fb["model"].get(m, [])] for m in models}}


