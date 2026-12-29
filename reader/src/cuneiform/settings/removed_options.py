"""Options removed from the pipeline (IDEAS I-259; the ledger is notebook/REMOVED.md: what was removed, the last commit
that had it and the finding that closed it). A script stops when a removed option is set to anything but a value its
old code read as off, so a job written for the old option never runs silently without it (AGENTS.md rule 4). An off
value is accepted, so a read or a training run replayed from an older config.json / meta.json env (which records the
off value as it was given) still runs, along the one path that is left."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

LEDGER = "notebook/REMOVED.md"

Off = Callable[[str, Mapping[str, str]], bool]   # (value, the whole environment) -> the old code read it as off


def never(_v: str, _env: Mapping[str, str]) -> bool:
    """An option with no off value but unset (the old code stopped on anything but its on values)."""
    return False


def number_zero(v: str, _env: Mapping[str, str]) -> bool:
    """A number the old code read as 0 (off): "0", "0.0", " 0 "."""
    try:
        return math.isfinite(float(v)) and float(v) == 0
    except ValueError:
        return False


def equals(*values: str) -> Off:
    """One of these exact values (stripped) is off."""
    return lambda v, _env: v.strip() in values


def ignored_unless(name: str, off: Off) -> Off:
    """An option the old code read only when NAME was on: any value is off while NAME is unset or off."""
    return lambda _v, env: name not in env or off(env[name], env)


# scripts/recog/face_infer.py: FACE_PRIOR (I-194), DETR_FILL_PEN / DETR_FILL_SCORE (I-166), FACE_PAD_L / FACE_PAD_R
# (I-196), ORIENT (I-253), LINE_RECOVER (I-247's re-scale arm), DETR_FALLBACK=nsel (I-095), several FACE_CLAHE clips
# averaged (§77; one clip stays an option), BAND_LINES > 0 (§86 item 25), FACE_PREP (I-041(c), F-0148: no read-time
# preprocessing variant passed its screen), and with I-419: FUSE_MODEL / FUSE_WEIGHT / FUSE_MODE / FUSE_LOGP_CACHE
# (I-359's frame-level posterior fusion, F-0165: failed its gate) and EDGE_MEASURE (I-340 / I-361: every period's
# edge row is measured, edges v2); with I-493: RESCORE_MODEL / RESCORE_WEIGHT / RESCORE_LIST / RESCORE_LOGP_CACHE
# (I-386's n-best rescoring, F-0168: none adopted) and COLUMN_FINDER (I-349's column finder, F-0152: failed its gate;
# COLUMNS=finder stops as a value the flag no longer has); with I-599: OBJECT_ROUTE / OBJECT_DETR_DIR (I-323's reading
# by catalogue object type, F-0134, F-0260: rejected twice)
FACE_INFER: dict[str, Off] = {
    "FACE_PRIOR": equals("off"), "DETR_FILL_PEN": number_zero,
    "DETR_FILL_SCORE": ignored_unless("DETR_FILL_PEN", number_zero),
    "FACE_PAD_L": number_zero, "FACE_PAD_R": number_zero, "ORIENT": never, "LINE_RECOVER": never,
    "DETR_FALLBACK": equals("est"), "FACE_CLAHE": lambda v, _env: "," not in v, "BAND_LINES": number_zero,
    "FACE_PREP": equals(""),
    "FUSE_MODEL": equals(""), "FUSE_WEIGHT": ignored_unless("FUSE_MODEL", equals("")),
    "FUSE_MODE": ignored_unless("FUSE_MODEL", equals("")),
    "FUSE_LOGP_CACHE": ignored_unless("FUSE_MODEL", equals("")), "EDGE_MEASURE": equals(""),
    "RESCORE_MODEL": equals(""), "RESCORE_WEIGHT": ignored_unless("RESCORE_MODEL", equals("")),
    "RESCORE_LIST": ignored_unless("RESCORE_MODEL", equals("")),
    "RESCORE_LOGP_CACHE": ignored_unless("RESCORE_MODEL", equals("")), "COLUMN_FINDER": equals(""),
    "OBJECT_ROUTE": equals(""), "OBJECT_DETR_DIR": equals(""),
}
# scripts/recog/train_face.py: CTC_PRIOR (I-194), DCTC (I-195), SCALE_BLANK (I-209), FUSED_ADAMW and CUDNN_BENCHMARK
# (I-186), and with I-419: CR_CTC (I-080 / I-192, F-0040: a settled null) and I-085's FACE_ARCH, FACE_INIT_WIDEN and
# CNN_CKPT (the wider CNN superseded by the encoder trunk, I-081 / I-404), and with I-322: CTC_SHORTCUT (its
# training-only CTC head on the CNN trunk; dropped, owner 2026-12-12; the old code read only empty as off, as unset: 0 stopped),
# and with I-632: WILDCARD_CTC and MOMENTUM_PL (I-421's wildcard + star CTC and online momentum pseudo-labelling, F-0222:
# parked; the old code read only empty as off), INPUT (I-041(c)'s chroma input, never trained; grey was its off value)
TRAIN_FACE: dict[str, Off] = {
    "CTC_PRIOR": equals("0"), "DCTC": equals("0"), "SCALE_BLANK": never, "FUSED_ADAMW": never,
    "CUDNN_BENCHMARK": never, "CR_CTC": number_zero, "FACE_ARCH": equals(""), "FACE_INIT_WIDEN": equals(""),
    "CNN_CKPT": equals(""), "CTC_SHORTCUT": equals(""), "WILDCARD_CTC": equals(""), "MOMENTUM_PL": equals(""),
    "INPUT": equals("", "grey"),
}
# scripts/data/build_face_dataset.py, with I-493: TEXT_MATCH (I-120's training views paired with the gold by text match;
# F-0142: +.000-.003 at most, the card's proposed kill); UNREAD_TARGET (I-537's unread x as a target class; F-0205:
# a null, nothing adopted); with I-632: INPUT (I-041(c)'s chroma face sets; grey was its off value)
BUILD_FACE_DATASET: dict[str, Off] = {"TEXT_MATCH": equals(""), "UNREAD_TARGET": equals(""), "INPUT": equals("", "grey")}
# python -m cuneiform.crop_set_build, with I-632: FACE_CUT (I-592's face cut v1, F-0280: not adopted; the old code read only
# empty as off, as unset)
BUILD_CROPS: dict[str, Off] = {"FACE_CUT": equals("")}
# each script's table (an option two scripts read is in each of their tables)
BY_SCRIPT: dict[str, dict[str, Off]] = {"scripts/recog/face_infer.py": FACE_INFER, "scripts/recog/train_face.py": TRAIN_FACE,
                                        "scripts/data/build_face_dataset.py": BUILD_FACE_DATASET,
                                        "src/cuneiform/crop_set_build.py": BUILD_CROPS}
TABLES: tuple[dict[str, Off], ...] = tuple(BY_SCRIPT.values())


def check(env: Mapping[str, str], removed: Mapping[str, Off], script: str) -> None:
    """Stop (SystemExit) when an option of REMOVED is set in ENV to a value its old code did not read as off."""
    bad = [f"{k}={env[k]!r}" for k, off in removed.items() if k in env and not off(env[k], env)]
    if bad:
        from cuneiform.errors import ConfigError
        raise ConfigError(subject=script, reason=f"{', '.join(bad)}: removed (IDEAS I-259); {LEDGER} names the finding "
                                                 "that closed it and the last commit that had it (run that commit to "
                                                 "reproduce); unset it")


# train_face.py's state.pt keys of removed options (RESUME stops on any set): I-322's head; with I-632, I-421's loss
# and teacher
TRAIN_STATE: dict[str, str] = {"ctc_shortcut": "CTC_SHORTCUT", "wildcard_ctc": "WILDCARD_CTC",
                               "momentum_pl": "MOMENTUM_PL"}


def removed_state(st: Mapping[str, object]) -> list[str]:
    """The removed options a train_face state.pt was written with (TRAIN_STATE keys whose value is set)."""
    return [v for k, v in TRAIN_STATE.items() if st.get(k)]
