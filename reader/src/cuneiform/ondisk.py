"""The on-disk records, typed (IDEAS I-370): one pydantic model per record, read by one reader and written by one
writer, its shape checked on write and on read.

  ModelMeta      data/models/<model>/meta.json            scripts/recog/train_face.py, average_checkpoints.py,
                                                          merge_models.py write it; the registry and the job library
                                                          read it
  RunConfig      runs/<run>/config.json                   a read's settings (face_infer.py and the other readers)
  RunAbout       runs/<run>/about.json                    a run's hand-written row of runs/README.md
  ReadsOfRecord  benchmark/records/reads_of_record.json   cuneiform.records (its rules: records.records)
  Recipe         benchmark/current_recipe.json            cuneiform.recipe (its rules: recipe.validate); defined in
                                                          cuneiform.ondisk_files, re-exported here
  JobVerdict     logs/<job>.verdict.json                  the job library's flows (job, trunk, catch-up, first read,
                                                          test read, column detector)

Model.read(path) returns the record, frozen; Model.write(path, data) checks DATA and writes it. A model types the
fields its readers depend on and keeps every other field as the file holds it (extra="allow"): .as_dict() is the JSON
as read, and a record written back is the same JSON (tests/repo/test_ondisk.py runs every tracked record through both).
Values are checked strictly: no coercion, so an int stays an int, a string never becomes a number and a dict is never
read as a list. The one conversion is of numpy scalars, to their Python value, wherever they sit in the data, before
the check: a numpy bool from a comparison stopped I-321's verdict file after its result (2026-12-01), and every
writer here had the same exposure. Anything else json cannot write stops the write, naming the field.

The code state (IDEAS I-393): RunConfig, ModelMeta and LibraryVerdict are stamped on write with
cuneiform.paths.code_state.state() (commit, dirty, the diff's SHA-1), or the writer's own (write(..., code_state=)), so every
writer through here records whether its code was committed, with nothing to remember; a state copied from a base
record moves to "code_state_inherited" (codestate.stamped).

The base (Record, RecordError, plain) is cuneiform.ondisk_base; the other records (a run's summary.json, a data
folder's about.json, a list's sidecar) are cuneiform.ondisk_files (IDEAS I-418).

What the models do not hold: the rules between fields (a pending read of record names no run; a recipe entry cites a
finding). Those stay where they were (records.records, recipe.validate), which now read through these models."""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, ClassVar, Self

from pydantic import ConfigDict, Field, model_validator

from cuneiform.paths import code_state as CS
from cuneiform.settings import edge_versions as EDV
from . import nearcopyflip as NCF
from .ondisk_base import Num, Record, RecordError, plain
from .ondisk_files import Recipe as Recipe                    # re-exported: OD.Recipe (benchmark/current_recipe.json)

__all__ = ["Num", "Recipe", "Record", "RecordError", "plain"]


# ---- data/models/<model>/meta.json --------------------------------------------------------------------------------
class ModelMeta(Record):
    """A trained model's meta.json. Every field is optional: the file has grown since the first face models (the
    oldest hold a handful of fields; a merged or averaged model has no training curve), and other model kinds (the
    column detector) write their own fields. What is typed is checked wherever it is present."""
    NAME: ClassVar[str] = "meta.json"
    INDENT: ClassVar[int | None] = None                # train_face's layout: one line, ASCII
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    STAMP_CODE: ClassVar[bool] = True

    val_pids: list[str] | None = None
    sel_pids: list[str] | None = None
    n_train: int | None = None
    seed: int | None = None
    keep: str | None = None
    kept_epoch: int | str | None = None                # an epoch, or "average" / "merge" (average_checkpoints, merges)
    kept_ser: Num | None = None
    best_ser: Num | None = None
    epoch_ser: dict[str, Num | None] | None = None     # {"1": SER, ...}: keyed by epoch, as JSON writes int keys;
    #                                                    None for an epoch with no val pass (PRODUCTION, I-212)
    epoch_train_s: dict[str, Num] | None = None
    host_memory: dict[str, Num] | None = None          # the trainer's peak host memory, GB (cuneiform.hostmem, I-081)
    # the fields that measure the machine or the code's state (I-393), not the training: two runs of the same training
    # differ in them, so a comparison of trainings leaves them out (the old-tree identity tests,
    # tests/test_multi_period._meta)
    MEASURED: ClassVar[frozenset[str]] = frozenset({"epoch_train_s", "host_memory", "code_state",
                                                    "code_state_inherited"})
    val_from: str | None = None
    lineage: dict[str, Any] | str | None = None         # a JSON string in some older records
    recipe: dict[str, Any] | None = None
    period_ser: dict[str, dict[str, Num | None]] | None = None
    code_state: dict[str, Any] | None = None           # codestate.state() (I-393); absent before
    code_state_inherited: list[dict[str, Any]] | None = None   # copied base records' states (codestate.INHERITED)

    def curve(self) -> list[tuple[int, float | None]]:
        """The val SER by epoch, in epoch order: [(epoch, SER or None: no val pass), ...] (empty without a curve)."""
        return sorted(((int(e), None if v is None else float(v)) for e, v in (self.epoch_ser or {}).items()),
                      key=lambda t: t[0])

    def epochs(self) -> int:
        """How many epochs the curve records."""
        return len(self.epoch_ser or {})


# ---- runs/<run>/config.json -----------------------------------------------------------------------------------------
class RunConfig(Record):
    """A read's config.json: the settings it was read with. Older reads lack the later records (pipeline, edges,
    crop_route, ...): all optional, typed where present."""
    NAME: ClassVar[str] = "config.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # face_infer's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True
    STAMP_CODE: ClassVar[bool] = True

    script: str | None = None
    model: str | None = None
    model_sha1: str | None = None
    weights_vocab_sha1: str | None = None              # the reader's weights + vocabulary digest (I-705); absent before
    env: dict[str, str] | None = None
    commit: str | None = None
    written: str | None = None
    set_code: str | None = None
    edges: dict[str, Any] | None = None
    pipeline: dict[str, Any] | None = None
    code_state: dict[str, Any] | None = None           # codestate.state() (I-393); absent before
    code_state_inherited: list[dict[str, Any]] | None = None   # copied base records' states (codestate.INHERITED)

    # what is written into a read's config.json after the read, never a setting of it: the words of record
    # (python -m cuneiform.word_layer, IDEAS I-306; they never change a score). 2026-12-02 (I-401, F-0170): a words block
    # on one side only kept the trunk flow's repro from running (its words step runs after the repro check)
    POST_READ: ClassVar[tuple[str, ...]] = ("words",)

    def canonical(self) -> dict:
        """The settings as compared (edges.canonical_config): an equivalent edges version is the same read, and the
        set-naming text of the edges record (edges.SET_NAMING) and what is added after the read (POST_READ) are not
        settings. What a later version records that an older read lacks, where the absence says which setting it
        read, is filled in as that setting (canonical_env, canonical_pipeline, canonical_detr_inputs): the one rule
        set of every comparison of two reads (comparable: differences(), resumes(), read_diff.py)."""
        out = {k: v for k, v in EDV.canonical_config(self.as_dict()).items() if k not in self.POST_READ}
        if isinstance(out.get("env"), dict):
            out["env"] = canonical_env(out["env"], out.get("lm"))
        if isinstance(out.get("pipeline"), dict):
            out["pipeline"] = canonical_pipeline(out["pipeline"], out)
        if isinstance(out.get("detr_inputs"), dict):
            out["detr_inputs"] = canonical_detr_inputs(out["detr_inputs"])
        return out

    def differences(self, other: RunConfig, ignore: tuple[str, ...] = (), raw_accuracy: bool = False) -> list[str]:
        """The fields (sorted) in which this read's settings differ from OTHER's, as comparable() puts both, but
        IGNORE. RAW_ACCURACY: the comparison is of signs, text, sign F1 or SER only, so the behaviours that change none
        of these (RAW_ACCURACY_NEUTRAL) are not settings for it."""
        a, b = comparable(self.as_dict(), other.as_dict())
        if raw_accuracy:
            a, b = without_neutral(a), without_neutral(b)
        return sorted(k for k in set(a) | set(b) if k not in ignore and a.get(k) != b.get(k))

    @classmethod
    def set_post_read(cls, path: Path | str, key: str, value: Any) -> Path:
        """Rewrite the read's config.json PATH with its POST_READ record KEY set to VALUE (add_words.py's words),
        checked, in the layout the file has: its indent (1 by face_infer, none for one line) and final newline, UTF-8
        written as it is, the platform's line ending (add_words.py's layout since I-306); nothing else changes."""
        import json
        if key not in cls.POST_READ:
            raise RecordError(f"{path}: {key!r} is not written into a config.json after the read ({cls.POST_READ})")
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        cfg = cls.loads(raw, str(p)).as_dict()
        cfg[key] = value
        cls.from_dict(json.loads(json.dumps(plain(cfg))), f"{p} (being written)")
        lines = raw.splitlines()
        indent = None if len(lines) < 2 else len(lines[1]) - len(lines[1].lstrip(" "))
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=indent, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""),
                       encoding="utf-8")
        tmp.replace(p)
        return p


# ---- what a later version records that an older read lacks (rule 8 of I-389, 2026-12-03) ---------------------------
# Each rule says what the absence means, and the comparison takes it so; nothing else is let through. resumes() and
# RunConfig.differences() (every same-config and repro check: config_differences) take them from here, through
# comparable(); a rule known to one only is how I-428 stopped twice on 2026-12-03 (the detector checkpoint, then the
# featureflags registry's version). A record whose absence does not say what was read stays a difference:
#   pipeline     absent before I-338 (2026-11-30): the behaviours of the read are not recorded (the envelope, view
#                filter and edge reads were not always on then); recipe.py check infers them, a comparison does not
#   pipeline.behaviour.edges   absent before 2026-12-01 03:12 (I-340): the edge read was an option then
#   crop_route   absent before I-269 (2026-11-29): facecrops.crop_route_of infers saved / live, but not the JPEG
#                quality, the manifest or the view filter of a live cut
#   detr_inputs  absent before I-118: the box folder is not summarised (scales, re-detection)
#   crop_route.edges_sha1   absent before I-705 (2026-12-17): the edge set beside the saved crops was not hash-bound
#   crop_route.input_sha256 absent before I-705 (2026-12-17): the predictions record no hashes of the files read
# resumes() alone admits these three blocks' absence in the read it resumes (RESUME_ONLY_LATE) and the LM guard's env
# (LM_GUARD_ENV): it continues one read begun before, never pairs two.
# ondisk imports none of the modules these name (they lead back here): tests/test_late_records.py holds each to its source
LM_GUARD_ENV = ("LM_UNRECORDED", "NEAR_COPIES", "LM_SAME_OBJECT")   # they let a read run or stop it, never change a line
LM_FLOAT_ENV = ("LM_ALPHA", "LM_BETA", "LM_BLANK")   # floats (featureflags kind), also recorded in "lm" as numbers
SPARSE_REDETECT_FIRST = "v0"   # the sparse re-detection's version when its stamp began (I-338, 2026-12-01 10:38)
BEHAVIOUR_OFF = "off"          # featureflags.OFF: a behaviour a read ran without
WSL_BACKEND = "mmdet-wsl"      # detr_inputs.WSL_BACKEND: what wrote a box file without "backend" (before I-334)


def canonical_env(env: dict, lm: dict | None) -> dict:
    """A read's config env as compared: (1) an LM read without NEAR_COPIES or LM_SAME_OBJECT was guarded under v1 /
    none (nearcopyflip, I-309, I-506); (2) without LM_BLANK (required since 2026-11-28, I-261) the read decoded at the old default 0, which "lm" records
    (blank 0.0; a greedy read has no blank penalty): LM_BLANK 0; (3) LM_ALPHA, LM_BETA and LM_BLANK are the numbers
    face_infer parses ("1" and "1.0" are one setting; "lm" records the parsed value): written as float() writes them.
    A value float() cannot read is left as written (it differs from any number)."""
    lm = lm if isinstance(lm, dict) else None
    out = NCF.canonical_env(env, bool((lm or {}).get("path")))
    if "LM_BLANK" not in out and (lm is None or lm.get("blank") == 0.0):
        out = {**out, "LM_BLANK": "0"}
    for k in LM_FLOAT_ENV:
        if k in out:
            with contextlib.suppress(ValueError):
                out = {**out, k: str(float(out[k]))}
    return out


def sparse_redetect_before_stamp(detr_inputs: dict | None) -> str | None:
    """The sparse re-detection's behaviour version of a read made before its stamp (I-338), from what its detector
    inputs record: SPARSE_REDETECT_FIRST where the boxes were re-detected, "off" where they were plain (face_infer has
    stopped on plain boxes with the behaviour on, and on re-detected ones with it off, since the stamp), None when the
    read recorded no detector inputs (before I-118, or no detector scale). recipe.behaviour_settings reads it too."""
    if not (isinstance(detr_inputs, dict) and "sparse_redetect" in detr_inputs):
        return None
    return SPARSE_REDETECT_FIRST if detr_inputs["sparse_redetect"] else BEHAVIOUR_OFF


def canonical_pipeline(pipe: dict, cfg: dict) -> dict:
    """The "pipeline" block PIPE of the read whose config is CFG, as compared: the behaviours, the experiment flags and
    the legacy overrides. The registry's version is a stamp, not a setting (2026-12-03: featureflags v2, I-419,
    stopped I-428's RESUME of its own read from an hour before, and set every read of record apart from a fresh read
    of the same settings): what a version changes is in the behaviours and the flags, each versioned itself (v2 only
    moved training's flags, PERIODS and PERIOD_*, out of "flags": no read sets them; registry.diff reads a model's
    flags through featureflags.stamp_flags). A behaviour map without
    sparse_redetect (stamped since 2026-12-01 10:38) takes it from the detector inputs (sparse_redetect_before_stamp);
    a read without a detector scale (detr_inputs None) has no box for it to act on: the first version."""
    out = {k: v for k, v in pipe.items() if k != "registry"}
    beh = pipe.get("behaviour")
    if isinstance(beh, dict) and "sparse_redetect" not in beh:
        no_boxes = "detr_inputs" in cfg and cfg["detr_inputs"] is None and cfg.get("scale") != "detr"
        v = SPARSE_REDETECT_FIRST if no_boxes else sparse_redetect_before_stamp(cfg.get("detr_inputs"))
        if v is not None:
            out["behaviour"] = {**beh, "sparse_redetect": v}
    return out


def canonical_detr_inputs(di: dict) -> dict:
    """A read's "detr_inputs" as compared: a summary without "backends" (recorded since I-334, 2026-11-30) was of box
    files all written by the WSL detector (WSL_BACKEND: a box file without "backend" was; detr_inputs.kind reads such
    a summary so)."""
    if "backends" not in di and isinstance(di.get("files"), int):
        return {**di, "backends": {WSL_BACKEND: di["files"]}}
    return di


def comparable(a: dict, b: dict) -> tuple[dict, dict]:
    """Two reads' config.json dicts as compared: each canonical (RunConfig.canonical), and what one records and the
    other, written before, lacks taken away where the absence is the same read (without_late_ckpt)."""
    ca, cb = RunConfig.from_dict(a).canonical(), RunConfig.from_dict(b).canonical()
    if LATE_MODEL_KEY not in ca or LATE_MODEL_KEY not in cb:   # a read before I-705 lacks it: model_sha1 still compares
        ca, cb = ({k: v for k, v in c.items() if k != LATE_MODEL_KEY} for c in (ca, cb))
    for key in LATE_ROUTE_KEYS:
        ra, rb = ca.get("crop_route"), cb.get("crop_route")
        if isinstance(ra, dict) and isinstance(rb, dict) and (key in ra) != (key in rb):
            # a read before I-705 lacks it: the crop set's manifest_sha1 (and the rest of the route) still compares
            ca, cb = ({**c, "crop_route": {k: v for k, v in r.items() if k != key}} for c, r in ((ca, ra), (cb, rb)))
    return without_late_ckpt(ca, cb), without_late_ckpt(cb, ca)


LATE_MODEL_KEY = "weights_vocab_sha1"
LATE_EDGES_KEY = "edges_sha1"          # photo_identity.EDGES_SHA1_KEY: crop_route's edges.json SHA-1 (I-705)
LATE_INPUTS_KEY = "input_sha256"       # photo_identity.INPUTS_KEY: crop_route's input record version (I-705)
LATE_ROUTE_KEYS = (LATE_EDGES_KEY, LATE_INPUTS_KEY)


READ_STAMP = ("written", "commit", "code_state", "code_state_inherited")   # when and from which code: never a setting
MODEL_AND_STAMP = ("model", "model_sha1", LATE_MODEL_KEY, "set_report_apart", *READ_STAMP)   # ... the model (and what its lineage sets apart)


# Behaviours that change no recognised sign, no line of decoded text and no n-best score, only what is reported beside
# them (owner 2026-12-13, I-604): decode_witness changes sign confidences and frames, proven sign- and score-identical
# by tests/recog/test_decode_beam_lines_equiv.py. A comparison of raw accuracy (sign F1, SER, decoded text) pairs reads
# across them (config_differences raw_accuracy=True); a comparison of confidence calibration, sign positions or
# published accuracy at a confidence cutoff (line inclusion moves with line confidence) does not, nor does a resume.
# Only the versions proven equivalent are exempt (owner 2026-12-13): a later version stays a difference until it is
# proven sign- and score-identical too and added here. A read without the stamp predates it ("off").
RAW_ACCURACY_NEUTRAL: dict[str, tuple[str, ...]] = {"decode_witness": (BEHAVIOUR_OFF, "v1")}


def without_neutral(cfg: dict) -> dict:
    """CFG (as comparable() puts it) without the RAW_ACCURACY_NEUTRAL behaviours in its pipeline block."""
    pipe = cfg.get("pipeline")
    if not isinstance(pipe, dict):
        return cfg
    beh = pipe.get("behaviour")
    if not isinstance(beh, dict):
        return cfg
    kept = {k: v for k, v in beh.items() if str(v) not in RAW_ACCURACY_NEUTRAL.get(k, ())}
    return {**cfg, "pipeline": {**pipe, "behaviour": kept}}


def config_differences(a: Path | str, b: Path | str, ignore: tuple[str, ...], raw_accuracy: bool = False) -> list[str]:
    """The settings in which the read whose config.json is A differs from B's, IGNORE apart: the one comparison of
    two reads' settings (the trunk flow's same_config and repro, pairjob's pj_same_config and pj_repro). 2026-12-01:
    four hand-written comparisons, one of which did not know an equivalent edges version is the same read.
    A read made from uncommitted code (codestate.unreproducible, I-393) is no read to compare like with like: it adds
    "code_state (<run> made from uncommitted code ...)" unless the run is declared (codestate.DECLARED)."""
    ra, rb = RunConfig.read(a), RunConfig.read(b)
    return ra.differences(rb, ignore, raw_accuracy) + [
        f"code_state ({Path(p).parent.name}: {why})" for p, r in ((a, ra), (b, rb))
        if (why := CS.unreproducible(r.as_dict())) not in (None, "") and Path(p).parent.name not in CS.DECLARED]


# where a read records the detector checkpoint (I-389): detr_inputs.CKPT_FIELD and UNKNOWN in "detr_inputs", and the
# object and envelope folders' (tests/test_detr_checkpoint.py holds the first to detr_inputs)
DETR_CKPT_KEYS = (("detr_inputs", ("checkpoint_sha1", "checkpoint_unknown")),
                  ("object_route", ("detr_checkpoint_sha1", "detr_checkpoint_unknown")),
                  ("envelope", ("detr_checkpoint_sha1", "detr_checkpoint_unknown")))


def without_late_ckpt(cfg: dict, other: dict) -> dict:
    """CFG without its detector-checkpoint records where OTHER's same block, written before I-389, has none: every box
    file is now checked to be the pinned checkpoint's, and every older box folder carries a backfilled stamp
    (fee9c038fc:scripts/ext/detr_ckpt_backfill.py; the files unchanged), so the rest of the detector records say whether two reads saw the
    same boxes. A pairwise rule of comparable(): the absence names no one value to fill in (2026-12-03: differences()
    lacked it and I-428's same-config check stopped on a record read of 2026-11 that only predates the stamp)."""
    for blk, keys in DETR_CKPT_KEYS:
        old, new = other.get(blk), cfg.get(blk)
        if isinstance(old, dict) and keys[0] not in old and keys[1] not in old and isinstance(new, dict):
            cfg = {**cfg, blk: {k: v for k, v in new.items() if k not in keys}}
    return without_late_backends(cfg, other)


BOX_BACKENDS = "detr_backends"     # the envelope's and object folder's box backends (detr_inputs.config_record, I-334)


def without_late_backends(cfg: dict, other: dict) -> dict:
    """CFG without the "detr_backends" of its envelope / object_route block where OTHER's same block, written before
    I-334's dispatch, has none and CFG's says WSL alone (or no folder): every box folder before it was made in WSL
    but the I-334 val job's transformers arms, whose record is then kept and differs (a pairwise rule of
    comparable(), as without_late_ckpt)."""
    for blk in ("object_route", "envelope"):
        old, new = other.get(blk), cfg.get(blk)
        if (isinstance(old, dict) and BOX_BACKENDS not in old and isinstance(new, dict) and BOX_BACKENDS in new
                and set(new[BOX_BACKENDS] or {}) <= {WSL_BACKEND}):
            cfg = {**cfg, blk: {k: v for k, v in new.items() if k != BOX_BACKENDS}}
    return cfg


RESUME_ONLY_LATE = ("detr_inputs", "crop_route", "pipeline")   # recorded since I-118, I-269, I-338 (see above)


def resumes(prev: dict, cfg: dict) -> bool:
    """Whether a read whose config.json says PREV may be resumed (face_infer.py RESUME=1) with the settings CFG: the
    model, device, source run, scale, decoding, LM, env and every record an option writes are the same, as comparable()
    puts both (the rules of every comparison of two reads: an equivalent edges version, the stamps, what an older read
    lacks that says what it read). Two allowances are the resume's own, for a read begun before they were recorded:
    a block of RESUME_ONLY_LATE absent from PREV is not compared, and an LM guard setting (LM_GUARD_ENV) absent from
    PREV's env is not compared (the guard runs on the whole LM before any tablet is read, and stops or passes: the
    tablets read before are the same lines whichever list it read)."""
    same = ("model", "model_sha1", "device", "source_run", "scale", "decoding", "lm", "env")
    same += tuple(k for k in RESUME_ONLY_LATE if k in prev)
    pc, cc = comparable(prev, cfg)
    same += (LATE_MODEL_KEY,) if LATE_MODEL_KEY in pc and LATE_MODEL_KEY in cc else ()   # recorded by both (I-705)
    late = {k for k in LM_GUARD_ENV if k not in (prev.get("env") or {})}
    if late:
        pc, cc = ({**c, "env": {k: v for k, v in (c.get("env") or {}).items() if k not in late}} for c in (pc, cc))
    # the records an option writes; those of the options removed by I-259 stay compared, so a run read with one
    # (its config holds the record) is never resumed without it
    return not any(pc.get(k) != cc[k] for k in same) and not any(pc.get(k) != cc.get(k) for k in (
        "edges", "face_pad", "ctc_prior", "detr_fill", "line_recover", "orient", "object_route", "envelope"))


# ---- runs/<run>/about.json ------------------------------------------------------------------------------------------
def _one_line(v: str) -> bool:
    return "|" not in v and "\n" not in v


class RunAbout(Record):
    """A run's about.json: the hand-written cells of its row in runs/README.md (scripts/docs/build_runs_index.py).
    Exactly these fields; each text is one line without '|' (a table cell)."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    NAME: ClassVar[str] = "about.json"

    section: str
    what: str
    findings: str
    role: str
    notes: str
    order: int | None = None
    metric_as_written: str = ""                        # absent: none; never null

    @model_validator(mode="after")
    def _cells(self) -> Self:
        bad = [k for k, v in self if isinstance(v, str) and not _one_line(v)]
        if bad:
            raise ValueError(f"{', '.join(bad)}: one line of text without '|' (a table cell)")
        return self


# ---- benchmark/records/reads_of_record.json -------------------------------------------------------------------------
# The types of the fields only: which fields an entry must name (a pending read names no run; next_version names
# exactly set, since, from, finding) are records.records' rules, with their messages.
class NextVersion(Record):
    """A set's forward version (records.next_version)."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "next_version"
    set: str | None = None
    since: str | None = None
    from_: str | None = Field(default=None, alias="from")
    finding: str | None = None


class ApartBy(Record):
    """A val read of record's clean F1 by a set label (cuneiform.recordapart: e.g. mb-kassite-val's photo source)."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    NAME: ClassVar[str] = "report_apart by"
    label: str
    values: dict[str, dict[str, Num]]


class RecordApart(Record):
    """A val read of record on its clean tablets (cuneiform.recordapart, IDEAS I-448 (d): the fields)."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    NAME: ClassVar[str] = "report_apart"
    list: str | None
    tablets: int
    n: int
    f1: Num
    n_all: int
    f1_all: Num
    unknown: list[str]
    by: ApartBy | None = None
    from_: str = Field(alias="from")


class RecordEntry(Record):
    """One set's read of record (cuneiform.records: the fields and their rules)."""
    NAME: ClassVar[str] = "reads_of_record entry"
    run: str | None = None
    model: str | None = None
    lm: str | None = None
    decode: str | None = None
    since: str | None = None
    finding: str | None = None
    role: str | None = None
    note: str | None = None
    status: str | None = None
    readme_row: str | None = None
    readme_tablets: str | None = None
    next_version: NextVersion | None = None
    also_reported: list[dict[str, Any]] | None = None
    headline: dict[str, Any] | None = None
    report_apart: RecordApart | None = None


class ReadsOfRecord(Record):
    NAME: ClassVar[str] = "reads_of_record.json"
    sets: dict[str, RecordEntry]


# ---- logs/<job>.verdict.json ----------------------------------------------------------------------------------------
class VerdictPair(Record):
    """One compared pair of a comparison job's verdict (cuneiform.jobs.rule.Pair.as_dict)."""
    NAME: ClassVar[str] = "verdict pair"
    set: str
    a: str
    b: str
    d: Num
    half: Num
    sigma: Num
    equiv: Num | None = None
    seed: int | None = None
    below: bool
    above: bool
    equivalent: bool


class JobVerdict(Record):
    """A job's verdict file, as its readers take it (the runner, nb.py finding --verdict, a later stage's start
    check): typed where present; which fields a reader needs is its own check (the runner reads only the line).
    A verdict is one string or one per row (the test-read flow). Bash jobs write their own; the library's flows
    write LibraryVerdict."""
    NAME: ClassVar[str] = "verdict.json"
    verdict: str | dict[str, str] | None = None
    line: str | None = None
    card: str | None = None
    job: str | None = None
    spec: str | None = None
    written: str | None = None
    commit: str | None = None
    question: dict[str, list[VerdictPair]] | None = None
    record: dict[str, list[VerdictPair]] | None = None
    mean: VerdictPair | None = None
    code_state: dict[str, Any] | None = None           # codestate.state() (I-393)
    code_state_inherited: list[dict[str, Any]] | None = None   # copied base records' states (codestate.INHERITED)


class LibraryVerdict(JobVerdict):
    """What every flow of the job library writes (job, trunk, catch-up, first read, test read, column detector):
    the card, the job, its spec, the verdict and its line, and when (the commit, where a flow records it, is None
    when git gave none; the first-read flow records its code state instead), and the code state (I-393)."""
    STAMP_CODE: ClassVar[bool] = True
    verdict: str | dict[str, str]
    card: str
    job: str
    spec: str
    line: str
    written: str
