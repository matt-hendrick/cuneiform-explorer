"""reg.py diff allow lists derived from the spec (IDEAS I-285), so a comparison allows exactly what the spec says
differs, and a recipe setting adopted after a parent model trained is named once (by the recipe's adoption date), not
forgotten in each job's --allow (2026-11-29: channels_last against nb-face-02, a job stopped after training).

Three kinds of pair:
  question  control -> arm, one seed: the data fields when the arms' data differ (data_dirs, data_fingerprints,
            n_train, vocab), val_split when Train.val_split is "subset", and the fields of each arm-only deviation
  stage     BASE -> a model this job trains: init, seed, epochs, lr_scale (the continuation itself), the data fields,
            the fields of the job's deviations, and every recipe setting the base predates (adoption_allow: a key the
            base recorded with another value and trained before the recipe adopted it); a key the base recorded
            otherwise AFTER the adoption is not allowed: the spec names it (Spec.stage_allow) or the job stops
  spread    one arm, two seeds: seed
predict() runs reg.py diff's own field logic (registry._field) on the base's registry row and the row the job's
command will produce, before anything trains: a field that would fail the diff after training stops at the start."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from cuneiform.settings import feature_flags as FF
from .spec import DATA_FIELDS, Spec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any

    from .spec import Arm, Deviation

# train recipe KEY -> reg.py diff field (registry.RECIPE_ENV restricted to the recipe's train keys)
KEY_FIELD = {"KEEP": "keep", "BLANK_INIT": "blank_init", "TRAIN_SEED": "seed"}
BEHAVIOUR_FIELD = {"channels_last": "channels_last"}   # featureflags.BEHAVIOURS -> its registry field (I-338)
# fields only training makes (unknown in a prediction)
AFTER_TRAINING = ("data_fingerprints", "n_train", "vocab", "val_split", "encoder", "arch", "env_other")


def field_of_var(var: str) -> str:
    """The reg.py diff field an environment variable lands in (registry.RECIPE_ENV, else env_other; a speed option
    that changes no number, registry.NOT_RECIPE_ENV, in none: '')."""
    from cuneiform.registry import model_history as RMOD
    if var in RMOD.NOT_RECIPE_ENV:
        return ""
    if var == "VAL_SPLIT_FROM":
        return "val_split"
    return RMOD.RECIPE_ENV.get(var, "env_other")


def _dev_fields(devs: Iterable[Deviation]) -> dict[str, str]:
    return {f: f"deviation {d.var}: {d.reason}" for d in devs if (f := field_of_var(d.var))}


def question_allow(spec: Spec) -> dict[str, str]:
    """{field: reason} for control -> arm."""
    out = {}
    if tuple(spec.control.data) != tuple(spec.arm.data):
        out.update(dict.fromkeys(DATA_FIELDS, "the arms' data differ (the question)"))
    if spec.train.val_split == "subset":
        out["val_split"] = "Train.val_split subset: the rebuilt data drops some of BASE's val tablets"
    if spec.train.val_split == "period" and periods_of(spec.control) != periods_of(spec.arm):
        out["val_split"] = "Train.val_split period: PERIODS adds the other periods' own val splits (I-272)"
    if spec.train.match_steps:
        out["epochs"] = "Train.match_steps: the control trains the arm's optimiser steps on its own data (more epochs)"
    ca = {(d.var, d.value) for d in spec.control.deviations}
    aa = {(d.var, d.value) for d in spec.arm.deviations}
    for d in [*spec.control.deviations, *spec.arm.deviations]:
        if (d.var, d.value) not in ca & aa and (f := field_of_var(d.var)):
            out[f] = f"arm-only deviation {d.var}: {d.reason}"
    return out


def stage_allow(spec: Spec, role: str) -> dict[str, str]:
    """{field: reason} for BASE -> the ROLE arm's model, before adoption_allow adds the recipe's later settings."""
    arm = spec.control if role == "control" else spec.arm
    out = {"init": f"the continuation of {spec.base}", "seed": "the job's seed",
           "epochs": "the stage's epochs", "lr_scale": "the stage's LR_SCALE"}
    out.update(dict.fromkeys(DATA_FIELDS, "the stage's data"))
    out.update(_dev_fields(spec.train.deviations))
    out.update(_dev_fields(arm.deviations))
    if spec.train.val_split == "subset":
        out["val_split"] = "Train.val_split subset"
    if spec.train.val_split == "period" and periods_of(arm) not in (None, ""):
        out["val_split"] = "Train.val_split period: PERIODS adds the other periods' own val splits (I-272)"
    out.update(dict(spec.stage_allow))
    return out


def periods_of(arm: Arm) -> str | None:
    """The arm's PERIODS deviation (one period per data dir), None without one."""
    return next((d.value for d in arm.deviations if d.var == "PERIODS"), None)


def spread_allow() -> dict[str, str]:
    return {"seed": "two seeds of one arm"}


def adoption_allow(rec: dict[str, Any], period: str, base_row: dict[str, Any],
                   planned: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """({field: reason}, problems): recipe train keys the base holds otherwise. The base recorded value V, the job
    passes the recipe's W != V: allowed when the base trained before the key's adoption date ("since"); otherwise a
    problem (the base trained after the adoption, off the recipe: the spec must name it in stage_allow)."""
    from .. import recipe as RP
    from cuneiform.registry import recipe_diff as RDIF
    ent = RP.resolved(rec, period, "train")
    # the behaviour that always runs since I-338 and that a registry field records: adopted like a recipe key
    ent = {**ent, **{f"behaviour {b}": {"since": FF.BEHAVIOURS[b].since,
                                        "finding": f"{FF.BEHAVIOURS[b].finding}; {FF.BEHAVIOURS[b].card}"}
                     for b in BEHAVIOUR_FIELD}}
    trained = str(base_row.get("trained") or "")[:10]
    out, probs = dict[str, str](), list[str]()
    for k, f in [*KEY_FIELD.items(), *((f"behaviour {b}", f) for b, f in BEHAVIOUR_FIELD.items())]:
        if k == "TRAIN_SEED":
            continue                                 # the stage allows its own seed
        va, vb = RDIF._field(base_row, f), RDIF._field(planned, f)
        if va is None or vb is None or va == vb:
            continue
        since = ent[k]["since"]
        if trained and trained < since:
            out[f] = (f"recipe {k} adopted {since} ({ent[k]['finding']}), after {base_row['model']} trained "
                      f"{trained}: {va} -> {vb}")
        else:
            probs.append(f"{f}: {base_row['model']} has {va}, the job passes {vb}, and {base_row['model']} trained "
                         f"{trained or '(date unknown)'}, not before {k}'s adoption ({since}): name it in "
                         "Spec.stage_allow with a reason, or hold the base's setting")
    return out, probs


def planned_row(model: str, data: tuple[str, ...], base: str, env: dict[str, str], _unset: tuple[str, ...],
                epochs: int) -> dict[str, Any]:
    """The registry models row (the fields reg.py diff reads) a train_face model trained with ENV will have, as far
    as it is known before training (AFTER_TRAINING fields: None). An option train_face no longer has stops here, at
    plan time, as train_face would (cuneiform.settings.removed_options)."""
    from cuneiform.reader import face_ctc as F
    from cuneiform.registry import model_history as RMOD
    from cuneiform.settings import removed_options as RM

    RM.check(env, RM.TRAIN_FACE, "train_face.py")

    def num(k: str, cast: Callable[[str], float]) -> float | None:
        return cast(env[k]) if k in env else None
    other = {k: v for k, v in env.items() if k not in RMOD.RECIPE_ENV and k not in RMOD.NOT_RECIPE_ENV}
    return {"model": model, "data_dirs": json.dumps(list(data)), "data_fingerprints": None, "n_train": None,
            "val_pids_n": None, "val_pids_sha1": None, "vocab_size": None, "vocab_sha1": None,
            "init": f"data/models/{base}", "encoder": None, "arch": None, "encoder_init": env.get("ENCODER_INIT"),
            "exclude_pids": None, "seed": num("TRAIN_SEED", int), "epochs": epochs,
            "lr_scale": num("LR_SCALE", float), "keep": env.get("KEEP"), "keep_epochs": num("KEEP_EPOCHS", int),
            "averaged_epochs": None,            # train_face writes a run's own weights, never an average (I-462)
            "val_from": env.get("VAL_FROM") or "val", "max_cells": num("MAX_CELLS", int),
            "train_frac": num("TRAIN_FRAC", float), "exclude_faces": env.get("EXCLUDE_FACES"),
            "cr_ctc": num("CR_CTC", float), "scale_blank": env.get("SCALE_BLANK"),
            "channels_last": FF.on("channels_last", env), "blank_init": env.get("BLANK_INIT") or "none",
            "ctc_prior": num("CTC_PRIOR", float), "dctc": env.get("DCTC"), "production": env.get("PRODUCTION"),
            "masking": F.parse_masking(env["MASKING"])["spec"] if "MASKING" in env else None,
            "ctc_shortcut": None,               # I-322's CTC_SHORTCUT: removed (RM.check above stops on it)
            "wildcard_ctc": None,               # I-421's WILDCARD_CTC: removed (I-632; RM.check above stops on it)
            "env_other": json.dumps(other, sort_keys=True), "lineage_source": "meta.json",   # names a source, writes none (cuneiform.ondisk)
            "recipe_source": "meta.json recipe", "_exclude_pids": "EXCLUDE_PIDS" in env}


def predict(base_row: dict[str, Any], planned: dict[str, Any], allow: dict[str, str]) -> list[tuple[str, str]]:
    """[(status, line)] of reg.py diff BASE -> the planned model, field by field (registry.diff's rules: a field
    unknown on one side fails only if strict). status: ok | allowed | after (known after training) | STOP."""
    from cuneiform.registry import recipe_diff as RDIF
    out = []
    for f in RDIF.RECIPE_FIELDS:
        if f in AFTER_TRAINING or (f == "exclude_pids" and planned.get("_exclude_pids")):
            out.append(("after", f"{f}: known after training" + (f" (allowed: {allow[f]})" if f in allow else "")))
            continue
        va, vb = RDIF._field(base_row, f), RDIF._field(planned, f)
        if va == vb:
            continue
        if (va is None) != (vb is None) and f not in RDIF.STRICT_FIELDS:
            out.append(("ok", f"{f}: {va} -> {vb} (recorded on one side only: reg.py diff does not fail it)"))
            continue
        if f in allow:
            out.append(("allowed", f"{f}: {va} -> {vb} ({allow[f]})"))
        else:
            out.append(("STOP", f"{f}: {va} -> {vb}: not allowed (reg.py diff would fail after training)"))
    return out


def allow_arg(allow: dict[str, str]) -> str:
    from cuneiform.registry import recipe_diff as RDIF
    return ",".join(f for f in RDIF.RECIPE_FIELDS if f in allow)
