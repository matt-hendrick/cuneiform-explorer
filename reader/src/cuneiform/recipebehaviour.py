"""What a read or a model ran of each behaviour (IDEAS I-338, I-340; cuneiform.settings.feature_flags.BEHAVIOURS): the
behaviour settings a run's config.json or a model's meta.json and data dirs record (behaviour_settings,
build_behaviour_of_dirs), and their rows against the versions that run today (compare_behaviour). cuneiform.recipe
reads them beside the recipe's keys and re-exports these names."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import ondisk as OD, ondisk_files as ODF

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from cuneiform.settings.feature_flags import Behaviour
from .recipefile import UNKNOWN, load, period_of_set, training_dir


# ---- behaviour of the training face builder, read from a model's data dirs (I-338) ----------------------------------
# build_face_dataset.py stamps its behaviour in drops.json "pipeline" (I-338). Two of them postdate most face sets:
# the view filter (in the builder since 2026-12-01; every set built before was cut with the bare layout rule) and the
# lone column-1 routing (I-206, applied from the I-207 rebuild on, 2026-11-26; drops.json "lone_column1" since then).
# The sets built before are not rebuilt (a rebuild changes training data: a separate decision, I-330's census
# benchmark/reports/view_filter_train_census_v0.json), so a model trained on them shows the train-side row "off" as
# info, printed and not counted (TRAIN_DATA_BEFORE: the explicit exception, with its reason).
TRAIN_DATA_BEFORE = {
    "view_filter": "its face sets were cut before the face builder applied the view filter (2026-12-01); they are not "
                   "rebuilt: a rebuild changes training data, a separate decision (I-330)",
    "lone_column1": "its face sets were built before the lone column-1 routing (I-206, 2026-11-26); they are not "
                    "rebuilt: a rebuild changes training data, a separate decision",
    "frozen_relatives": "its face sets were built before the frozen sets' relatives left training (I-474, "
                        "2026-12-05); the models trained on them keep their numbers, their reads of the affected "
                        "tablets are reported apart, and they never read mc-ob-test1 (sealedsets.RELATIVES_REQUIRED)"}


def _built_before(name: str, drops: dict[str, Any] | None) -> str:
    """The behaviour NAME a face set built before its stamp ran: view_filter off (the bare layout rule); lone_column1
    from drops.json "lone_column1" (single: v0; multi, or not recorded, i.e. before I-206: off)."""
    from cuneiform.settings import feature_flags as FF
    if name == "lone_column1" and (drops or {}).get("lone_column1") == "single":
        return FF.BEHAVIOURS[name].version
    return FF.OFF


def build_behaviour_of_dirs(name: str, dirs: Iterable[str], data_root: Path | None,
                            root: Path | str | None = None) -> tuple[Any, str]:
    """(version | "off" | UNKNOWN, how) of face-builder behaviour NAME (TRAIN_DATA_BEFORE) over a model's data dirs:
    each dir's drops.json "pipeline" stamp, else what it was built with before the stamp (_built_before; a dir with no
    drops.json was built before any record); UNKNOWN for a missing dir, without DATA_ROOT, or when the dirs differ."""
    if data_root is None:
        return UNKNOWN, "data dirs not read (no data root)"
    got, before = [], False
    for d in dirs:
        base = training_dir(d, data_root, root)
        if not base.is_dir():
            return UNKNOWN, f"{d}: missing"
        f = base / "drops.json"
        drops = ODF.FaceSetDrops.read(f).as_dict() if f.exists() else None
        pipe = (drops or {}).get("pipeline")
        v = ((pipe.get("behaviour") or {}).get(name)) if isinstance(pipe, dict) else None
        if v is None:
            v, before = _built_before(name, drops), True
        got.append((d, v))
    vals = {v for _d, v in got}
    if len(vals) != 1:
        return UNKNOWN, "data dirs differ: " + "; ".join(f"{d} {v}" for d, v in got)
    return vals.pop(), ("every data dir's drops.json" + (" (built before the stamp)" if before else " pipeline stamp"))


def decode_witness_before_stamp(cfg: dict[str, Any]) -> tuple[str, str]:
    """(version | "off", how) of decode_witness (I-604) for a read whose pipeline block lacks it: v1 under the experiment
    flag (pipeline.flags DECODE_WITNESS=1, the card's reads), else off (the frozen-snapshot confidences and frames)."""
    from cuneiform.settings import feature_flags as FF
    flags = ((cfg.get("pipeline") or {}).get("flags") or {})
    if flags.get("DECODE_WITNESS") == "1":
        return FF.BEHAVIOURS["decode_witness"].version, "before the stamp: the experiment flag DECODE_WITNESS=1"
    return FF.OFF, "before the stamp: the decoder's frozen-snapshot confidences and frames"


def decode_witness_of(cfg: dict[str, Any] | None) -> str:
    """The decode_witness version of a read's config.json CFG (None: no config, a read before any record): its
    pipeline stamp, else decode_witness_before_stamp's. The release builder compares drafts and calibration by it."""
    beh = (((cfg or {}).get("pipeline") or {}).get("behaviour") or {})
    return str(beh["decode_witness"]) if "decode_witness" in beh else decode_witness_before_stamp(cfg or {})[0]


def calibration_input(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Confidence-producing inputs shared by the public and portable readers. File names are not identities."""
    import math

    mode, lm = cfg.get("decoding"), cfg.get("lm")
    result = {"model_sha1": cfg.get("model_sha1"), "weights_vocab_sha1": cfg.get("weights_vocab_sha1"),
              "decoding": mode, "decode_witness": decode_witness_of(cfg)}
    if mode == "beam + sign LM" and isinstance(lm, dict):
        result["lm_sha1"] = lm.get("sha1")
        for key in ("alpha", "beta", "blank"):
            value = lm.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                return None
            result[key] = value
    elif mode != "greedy" or lm is not None:
        return None
    for key, value in result.items():
        if key.endswith("sha1") and (not isinstance(value, str) or len(value) != 40
                                      or not set(value) <= set("0123456789abcdef")):
            return None
    return result


def behaviour_settings(side: str, *, cfg: dict[str, Any] | None = None, meta: dict[str, Any] | None = None,
                       long_bands: tuple[Any, str] = (UNKNOWN, "not read"), built: dict[str, tuple[Any, str]] | None = None) -> dict[str, tuple[Any, str]]:
    """{behaviour: (version | "off" | UNKNOWN, how)} of a read (CFG, side read) or a model (META, side train): the
    behaviour that always runs since I-338 (cuneiform.settings.feature_flags.BEHAVIOURS), from the output's "pipeline" block, or
    for an output made before the stamp from what it recorded then. ("legacy", ids) lists the legacy overrides."""
    from . import cropbehaviour as CB
    from cuneiform.settings import feature_flags as FF
    doc = cfg if side == "read" else meta
    pipe = (doc or {}).get("pipeline") or None
    out: dict[str, tuple[Any, str]] = {}
    for b in behaviours_of(side):
        if pipe and b.name in (pipe.get("behaviour") or {}):
            out[b.name] = (pipe["behaviour"][b.name], "pipeline block")
            if b.name == "edges" and side == "read":   # an earlier table version with this period's row (I-361)
                out[b.name] = _edges_stamped(cfg or {}, pipe["behaviour"][b.name], b.version)
            continue
        if side == "read":
            env = (cfg or {}).get("env") or {}
            if b.name == "view_filter":
                builder = str(((cfg or {}).get("crop_route") or {}).get("builder") or "")
                v = env.get("VIEW_FILTER") or next((x for x in ("v0",) if f"VIEW_FILTER={x}" in builder), None)
                live = ((cfg or {}).get("crop_route") or {}).get("view_filter")
                v = v if v not in (None, "none") else (live or {}).get("version")
                out[b.name] = (v or FF.OFF, "before the stamp: config env VIEW_FILTER / the crops' builder")
            elif b.name == "envelope":
                e = (cfg or {}).get("envelope")
                out[b.name] = ((e or {}).get("version") or FF.OFF, "before the stamp: config envelope")
            elif b.name in ("edges", "decode_witness"):
                out[b.name] = (_edges_before_stamp(cfg or {}, b.version) if b.name == "edges"
                               else decode_witness_before_stamp(cfg or {}))
            elif b.name == "sparse_redetect":       # the rule every comparison of two reads takes (ondisk)
                di = (cfg or {}).get("detr_inputs")
                out[b.name] = (OD.sparse_redetect_before_stamp(di) or UNKNOWN,
                               "before the stamp: config detr_inputs.sparse_redetect" if isinstance(di, dict) else
                               "before the stamp: no detr_inputs record (before I-118, or no detector scale)")
        else:
            m = meta or {}
            if b.name == "channels_last":
                out[b.name] = (b.version if m.get("channels_last") else FF.OFF if m.get("recipe") else UNKNOWN,
                               "before the stamp: meta.json channels_last")
            elif b.name in ("pin_memory", "one_sync"):
                sp = m.get("speed")
                out[b.name] = ((b.version if sp[b.name] else FF.OFF) if isinstance(sp, dict) and b.name in sp
                               else UNKNOWN, "before the stamp: meta.json speed")
            elif b.name == "long_bands":
                out[b.name] = long_bands
            elif b.name in TRAIN_DATA_BEFORE:             # the face builder's (I-338): from its data dirs
                out[b.name] = (built or {}).get(b.name, (UNKNOWN, "data dirs not read"))
            else:
                out[b.name] = (UNKNOWN, "before the stamp: not recorded")
    out.update(CB.observed_all(cfg or {}, FF.BEHAVIOURS) if side == "read" else {})   # the crops' builder stamp
    out["legacy"] = (tuple((pipe or {}).get("legacy") or ()), "pipeline block")
    return out


def _edges_stamped(cfg: dict[str, Any], stamped: str, version: str) -> tuple[str, str]:
    """A read stamped edges STAMPED: VERSION (today's) when the two table versions read the same on its period and set
    (edges.same_reading: v0 and v1 differ only on MB and NB; v2's strip guard where a period reads edges, except on
    a set whose strips it leaves unchanged), else STAMPED as recorded."""
    from cuneiform.settings import edge_versions as EDV
    if stamped == version or stamped == "off":
        return (stamped, "pipeline block")
    per = (cfg.get("edges") or {}).get("period")
    if per and EDV.same_reading(per, stamped, version, cfg.get("set_code")):
        return (version, f"pipeline block {stamped}: its {per} row is {version}'s")
    return (stamped, "pipeline block" + (f" ({per}: edges {version} reads another row)" if per else ""))


def _edges_before_stamp(cfg: dict[str, Any], version: str) -> tuple[Any, str]:
    """The edge reading of a read made before the "edges" stamp (I-340): VERSION when the edges it read (config
    "edges" surfaces, none without the record) are its period's row of cuneiform.edges.TABLE (the period from its
    set_code), "off" when it read none where the row reads some, "other: <surfaces>" otherwise; UNKNOWN without a
    set (the period cannot be told)."""
    from cuneiform.settings import edge_versions as EDV
    got = tuple(((cfg.get("edges") or {}).get("surfaces")) or ())
    code = cfg.get("set_code")
    try:
        want = EDV.surfaces(period_of_set(load(), code), version) if code else None
    except (KeyError, EDV.EdgeError):
        want = None
    how = f"before the stamp: config edges {','.join(got) or 'none'}"
    if want is None:
        return (UNKNOWN, how + " (no set: the period's row cannot be told)")
    if got == want:
        return (version, how + f", the {','.join(want) or 'no-edges'} row of edges {version}")
    return ("off" if not got else f"other: {','.join(got)}", how)


def behaviours_of(side: str) -> list[Behaviour]:
    """The behaviours a read (face_infer, and the crop-set builder's its saved crops carry: cropbehaviour.READ_CROPS)
    or a model (train_face and its data builder) runs."""
    from . import cropbehaviour as CB
    from cuneiform.settings import feature_flags as FF
    scripts = {"read": ("scripts/recog/face_infer.py",),
               "train": ("scripts/recog/train_face.py", "scripts/data/build_face_dataset.py")}[side]
    return [b for b in FF.BEHAVIOURS.values()
            if set(b.scripts) & set(scripts) or (side == "read" and b.name in CB.READ_CROPS)]


def compare_behaviour(side: str, observed: dict[str, tuple[Any, str]], made: str | None = None) -> list[dict[str, Any]]:
    """One row per behaviour of SIDE, as compare's rows: ok (the version that runs today) | XX (another, or off) |
    except (off under a declared legacy override, recorded) | exact / info (a numerically identical behaviour differs
    or is unknown: printed, not counted) | ? (unknown)."""
    from . import cropbehaviour as CB
    from cuneiform.settings import feature_flags as FF
    rows = []
    held = [x for i in sorted(set(observed.get("legacy", ((), ""))[0])) if (x := FF.recorded_legacy(i))]   # retired too (I-419)
    for b in behaviours_of(side):
        obs, how = observed.get(b.name, (UNKNOWN, "not read"))
        want = b.version_of(FF.BFD if side == "train" else FF.FI)
        row = {"key": f"behaviour {b.name}", "observed": _shown_value(obs), "want": want, "how": how,
               "finding": f"{b.finding}; {b.card}", "since": b.since, "note": b.what, "when": None, "exception": None}
        if obs is UNKNOWN:
            row["status"] = "info" if b.exact else "?"
        elif obs == want:
            row["status"] = "ok"
        elif (obs == FF.OFF and any(b.name in x.off for x in held)) or any((b.name, obs) in x.pin for x in held):
            row.update(status="except", exception=", ".join(x.id for x in held),
                       note="legacy override (cuneiform.settings.feature_flags.LEGACY)")
        elif side == "train" and obs == FF.OFF and b.name in TRAIN_DATA_BEFORE:
            row.update(status="info", note=TRAIN_DATA_BEFORE[b.name])   # printed, not counted (TRAIN_DATA_BEFORE)
        else:                                          # cropbehaviour: n/a (info) or a set built before it (older)
            row["status"], row["note"] = CB.status(obs) or ("exact" if b.exact else "XX", row["note"])
        if row["status"] in ("XX", "exact", "older") and made:
            row["when"] = "predates" if made < b.since else "same day" if made == b.since else "after"
        rows.append(row)
    return rows


def _same(kind: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if kind == "float":
        return abs(float(a) - float(b)) < 1e-9
    if kind == "bool":
        return bool(a) == bool(b)
    return str(a) == str(b)


def _shown_value(v: object) -> str:
    if v is UNKNOWN:
        return "unknown"
    if v is None:
        return "unset"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)
