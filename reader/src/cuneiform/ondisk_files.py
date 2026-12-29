"""More on-disk records, typed (IDEAS I-418, the cuneiform.ondisk style: one pydantic model per record, one reader
and one writer, the shape checked both ways; the base, Record, is ondisk's).

  RunSummary     runs/<run>/summary.json      cuneiform.runs.score_run writes it; the registry, the job library,
                                              goldcheck, ser, the viewer and the studies read it
  DataAbout      data/<set>/about.json        a training data folder's own record (scripts/data/na_train.py writes
                                              it; texts_meta.py reads its converter): not a run's about.json
  ListSidecar    <list>.meta.json             a SWAP_FILE / DROP_FILE's sidecar (view_filter_rebuild.py writes it,
                                              build_face_dataset.py reads it, IDEAS I-330)
  TextsSidecar   <texts>.meta.json            a texts file's converter record (atf.write_texts_meta writes it,
                                              atf.texts_converter reads it, IDEAS I-298)
  TabletDropsMeta  <face set>/tablet_drops.meta.json   how a backfilled tablet_drops.jsonl was reconstructed
                                              (9d1c3c36fa:scripts/data/tablet_drops_backfill.py writes it, IDEAS I-402)
  WordModelMeta  <word model>.meta.json       a word model's training record (train_reading_tagger.py and a release's
                                              slim copy write it, reading.word_model_meta reads it)
  EpochGate      epoch_gate.py --json         an epoch gate's verdict (trunkgates.run_rules reads it)
  PseudoGates    <out>/gates.json             select_pseudo.py's gates, one entry per gate with its "pass"
  ResumedFrom    logs/<job>.resumed-from.json the checkpoint a trunk stage resumed (trunk.py writes and reads it)
  Correction     corrections/<run>/<pid>.json the viewer's line decisions on one tablet (tools/viewer/viewer_edits.py)
  ModelArch      data/models/<model>/arch.json  a face model's architecture (train_face.py; reader.face_ctc reads it)

Kept apart from cuneiform.ondisk so neither module outgrows its size limit; ondisk imports nothing from here."""
from __future__ import annotations

from typing import Any, ClassVar

from pydantic import ConfigDict, Field, model_validator

from .ondisk_base import Num, Record


# ---- runs/<run>/summary.json ----------------------------------------------------------------------------------------
class LevelScores(Record):
    """One level's pooled scores (score.aggregate and what score_run adds): "sign", "reading" (and any other level
    score_run was asked for). Every summary on disk has the typed fields (2026-12-03: 1,485 levels in 803 summaries);
    they are optional, typed where present, so a reader's own check says what it needs (a test's summary holds only
    the fields its reader takes); the rest kept as written."""
    NAME: ClassVar[str] = "summary level"
    n_tablets: int | None = None
    pred_signs: int | None = None
    gold_visible: int | None = None
    precision: Num | None = None
    recall: Num | None = None
    f1: Num | None = None
    per_tablet: dict[str, dict[str, Any]] | None = None
    fabrication_rate: Num | None = None                # an int 0 in some older summaries
    calibration: list[Any] | None = None


class RunCoverage(Record):
    """Which tablets were read and scored (runs.coverage): the frozen set's fields only when the run named one."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "summary coverage"
    read_: int | None = Field(default=None, alias="read")   # "read" would shadow Record.read
    no_gold: list[str] | None = None
    n_no_gold: int | None = None
    unread: list[str] | None = None
    n_unread: int | None = None
    frozen_set: str | None = None
    frozen: int | None = None
    missing: list[str] | None = None
    n_missing: int | None = None
    extra: list[str] | None = None
    n_extra: int | None = None


class RunSummary(Record):
    """A read's summary.json (cuneiform.runs.score_run): per level its pooled scores, the coverage, and the gold it was
    scored on (gold_parse, gold_revision: absent in a summary scored before they were recorded, read as v0 by
    runs.gold_parse_of and runs.summary_gold_revision; gold_set only for a corrected gold version)."""
    NAME: ClassVar[str] = "summary.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # score_run's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True
    sign: LevelScores | None = None
    reading: LevelScores | None = None
    coverage: RunCoverage | None = None
    scored_at: str | None = None
    gold_parse: str | None = None
    gold_revision: str | None = None
    gold_set: str | None = None
    gold_without_text_lines: list[str] | None = None
    sign_conf_mismatch_lines: int | None = None


# ---- data/<set>/about.json ------------------------------------------------------------------------------------------
class DataAbout(Record):
    """A training data folder's about.json: what it holds and how it was built (free text where a person reads it),
    and the eBL converter its texts went through (atf.ebl_to_cdli; texts_meta.py reads it). Not RunAbout, which is a
    run's row of runs/README.md."""
    NAME: ClassVar[str] = "data about.json"
    what: str
    date: str | None = None
    build: str | None = None
    ebl_converter: str | None = None


# ---- <list>.meta.json beside a SWAP_FILE / DROP_FILE ---------------------------------------------------------------
class ListSidecar(Record):
    """The sidecar of a swap or drop list (build_face_dataset.read_list_remade): the view-filter version its lines were
    decided under and, per remade tablet, the views ({face: box}) they were decided on."""
    NAME: ClassVar[str] = "list sidecar .meta.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # view_filter_rebuild's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True
    view_filter: str | None
    remade: dict[str, dict[str, list[Num]]]


# ---- benchmark/current_recipe.json ----------------------------------------------------------------------------------
# The containers only: the keys of each side, the value types, the dates and the citations are recipe.validate's
# rules, with their messages.
class Recipe(Record):
    NAME: ClassVar[str] = "current_recipe.json"
    updated: str | None = None
    sets: dict[str, list[str] | None] | None = None
    periods: dict[str, dict[str, Any]] | None = None
    exceptions: dict[str, dict[str, Any]] | None = None


# ---- data/<face set>/drops.json -------------------------------------------------------------------------------------
class FaceSetDrops(Record):
    """A face set's build record (scripts/data/build_face_dataset.py drops_record): how many faces and tablets, what
    was dropped and why, and the build's settings (gold source, museum-key rule, columns, long bands, gold parse,
    same-object rule, pipeline, view filter, lists, tablet drops). The fields came in one by one (2026-12-03: 70 sets,
    the oldest without gold_parse, long_bands or pipeline): all optional, typed where present; which a reader needs
    is its own check (recipe.behaviour_settings, the long-bands provenance)."""
    NAME: ClassVar[str] = "drops.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # build_face_dataset's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True
    faces: int | None = None
    tablets: int | None = None
    dropped: dict[str, int] | None = None
    error_ids: list[str] | None = None
    columns: bool | None = None
    long_bands: bool | None = None
    gold_parse: str | None = None
    same_object: str | None = None
    museum_key_rule: str | None = None
    lone_column1: str | None = None
    input: str | None = None
    dry_run: bool | None = None
    gold_source: dict[str, Any] | None = None
    pipeline: dict[str, Any] | None = None
    lists: dict[str, Any] | None = None
    view_filter: dict[str, Any] | None = None
    text_match: dict[str, Any] | None = None
    tablet_drops: dict[str, Any] | None = None
    photo_gold_warnings: list[Any] | None = None
    # IDEAS I-537's retired experiment sets only (faces_nb3_unread, faces_nb3_cdlip_unread: an unread x targeted as
    # <x>, derived from a built set; cuneiform.facetarget): read, never written; training on them stops
    unread_target: str | None = None
    derived_from: dict[str, Any] | None = None


# ---- <texts>.meta.json beside a texts file --------------------------------------------------------------------------
class TextsSidecar(Record):
    """Which eBL converter wrote a texts file (atf.write_texts_meta, IDEAS I-298): the converter, the texts file it
    belongs to, when and from what; a backfilled sidecar's evidence, a pseudo-label writer's labels (sealedsets), a
    re-converted file's origin (scripts/data/texts_reconvert.py, IDEAS I-549)."""
    NAME: ClassVar[str] = "texts sidecar .meta.json"
    INDENT: ClassVar[int | None] = None                # write_texts_meta's layout: one line, UTF-8, a newline
    ebl_converter: str
    texts: str
    date: str | None = None
    source: str | None = None
    backfilled: dict[str, Any] | None = None
    labels: dict[str, Any] | None = None
    oracc_converter: str | None = None
    reconverted: dict[str, Any] | None = None          # texts_reconvert.py: the file and converter it came from


# ---- <face set>/tablet_drops.meta.json ------------------------------------------------------------------------------
class TabletDropsMeta(Record):
    """How a face set's tablet_drops.jsonl was reconstructed after the build (tablet_drops_backfill.py, IDEAS I-402):
    the method, date, commit and settings, what was offered, indexed and left out, and what it could not reproduce.
    A builder-written tablet_drops.jsonl has none (tabletdrops.source_of)."""
    NAME: ClassVar[str] = "tablet_drops.meta.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # the backfill's layout: indent 1, UTF-8
    method: str
    date: str
    commit: str | None = None
    input_dir: str | None = None
    settings: dict[str, str] | None = None
    offered: int | None = None
    indexed_tablets: int | None = None
    selection_today: int | None = None
    recorded_tablets: int | None = None
    indexed_but_left_out_by_todays_selection: dict[str, Any] | None = None
    not_reproduced: int | None = None
    partial: str | None = None
    file: str | None = None
    left_out: int | None = None
    left_out_by_first_reason: dict[str, int] | None = None


# ---- <word model>.meta.json -----------------------------------------------------------------------------------------
class WordModelMeta(Record):
    """A word model's record (python -m cuneiform.word_model_train; a release's slim copy adds "slimmed"): what it is,
    the pairs it trained on with their sidecar and SHA-1s, and the SHA-1 of the model bytes it belongs to (the one
    field every reader needs: reading.word_model_meta checks it against the model). The rest typed where present."""
    NAME: ClassVar[str] = "word model .meta.json"
    model_sha1: str
    kind: str | None = None
    code: str | None = None
    period: str | None = None
    script: str | None = None
    pairs: str | None = None
    sidecar: str | None = None          # a release's copy since I-753: the sidecar's install path under the data root
    pairs_sha1: str | None = None
    sources: str | None = None
    sources_ids_sha1: str | None = None
    guarded_sha1: str | None = None
    n_texts: int | None = None
    gold_parse: str | None = None       # the pairs' gold parse (wordpairs.RECIPES; None: built before the stamp, I-548)
    source: str | None = None           # trained on the pairs of one source only (cdli or ebl), I-548
    segmentation: dict[str, Any] | None = None   # the decode the model file carries (reading.segment), I-548
    args: dict[str, Any] | None = None
    commit: str | None = None
    model: str | None = None
    written: str | None = None
    trained_on: str | None = None
    epochs: list[Any] | None = None
    chosen_epoch: int | None = None
    heldout_pids_sha1: str | None = None
    n_heldout_texts: int | None = None
    heldout_sign_acc: Num | None = None
    n_signs: int | None = None
    n_labels: int | None = None
    slimmed: Any = None


# ---- epoch_gate.py --json -------------------------------------------------------------------------------------------
class GatePeriod(Record):
    """One period's row of an epoch gate: the mean val SER of each side, their difference, the threshold (and the
    control's jitter under a z rule) and whether the arm is ahead, level or behind."""
    NAME: ClassVar[str] = "epoch gate period"
    control: Num
    arm: Num
    d: Num
    threshold: Num
    state: str
    sigma: Num | None = None
    sd: Num | None = None


class EpochGate(Record):
    """An epoch gate's verdict (python -m cuneiform.epoch_gate --json; trunkgates.run_rules reads it): the rule, the
    epochs and periods it compared, how many periods are ahead and behind, the verdict, the two models and, asked for,
    the curve. A z rule records z, a margin rule its margin; a non-inferiority rule its behind_max."""
    NAME: ClassVar[str] = "epoch gate"
    TRAILING_NEWLINE: ClassVar[bool] = False           # epoch_gate.py's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True
    rule: str
    epochs: list[int]
    need: int
    periods: dict[str, GatePeriod]
    ahead: int
    behind: int
    verdict: str
    z: Num | None = None
    margin: Num | None = None
    behind_max: int | None = None
    control_model: str | None = None
    arm_model: str | None = None
    curve: dict[str, dict[str, dict[str, Num]]] | None = None


# ---- select_pseudo.py's <out>/gates.json ----------------------------------------------------------------------------
class PseudoGate(Record):
    """One gate of select_pseudo.py: whether it passed, and the facts it was decided on (kept as written)."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "gates.json gate"
    pass_: bool = Field(alias="pass")                  # "pass" is a keyword


class PseudoGates(Record):
    """select_pseudo.py's gates.json: {gate name: PseudoGate}, each gate added as it is decided."""
    NAME: ClassVar[str] = "gates.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # select_pseudo's layout: indent 1, ASCII
    ENSURE_ASCII: ClassVar[bool] = True

    @model_validator(mode="after")
    def _gates(self) -> PseudoGates:
        for k, v in (self.model_extra or {}).items():
            PseudoGate.from_dict(v, f"gates.json {k}")
        return self


# ---- logs/<job>.resumed-from.json -----------------------------------------------------------------------------------
class ResumedFrom(Record):
    """A trunk stage's record that it resumed the checkpoint the previous stage left (trunk.py): the job, the stage it
    came after and that stage's verdict, the checkpoint ({epoch, sha256, ...}) and when."""
    NAME: ClassVar[str] = "resumed-from.json"
    ENSURE_ASCII: ClassVar[bool] = True                # trunk.py's layout: indent 1, ASCII, a newline
    job: str
    after: str
    verdict: str
    checkpoint: dict[str, Any]
    written: str


# ---- corrections/<run>/<pid>.json -----------------------------------------------------------------------------------
class CorrectionLine(Record):
    """One line decision of the viewer (viewer_edits.save_line): its key (p<idx> a predicted line, a<n> an added one),
    the action, the original prediction (a predicted line's), the corrected text (an edit's or an addition's), when
    and by whom; an added line's place (after, surface)."""
    NAME: ClassVar[str] = "correction line"
    key: str
    action: str
    original: dict[str, Any] | None = None
    corrected: str | None = None
    timestamp: str | None = None
    reviewer: str | None = None
    after: int | None = None
    surface: str | None = None


class Correction(Record):
    """The viewer's corrections of one tablet of one run (tools/viewer/viewer_edits.py, its only writes): the run, the
    tablet, its line decisions by key, how many lines the prediction had and when it was last changed."""
    NAME: ClassVar[str] = "correction"
    TRAILING_NEWLINE: ClassVar[bool] = False           # viewer_edits' layout: indent 1, UTF-8
    run: str
    pid: str
    lines: dict[str, CorrectionLine]
    n_pred_lines: int | None = None
    updated: str | None = None


# ---- data/models/<model>/arch.json ----------------------------------------------------------------------------------
class ModelArch(Record):
    """A face model's architecture (scripts/recog/train_face.py writes it; reader.face_ctc and convnext_trunk, the
    registry read it): the encoder (IDEAS I-081), a ConvNeXt size other than t (I-403), an input other than grey
    (I-041(c)); the capacity keys of I-085's FACE_ARCH models (all of them or none: face_ctc.model_arch)."""
    NAME: ClassVar[str] = "arch.json"
    INDENT: ClassVar[int | None] = None                # train_face.py's layout: one line, ASCII, no newline
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    encoder: str
    encoder_size: str | None = None
    input: str | None = None
    w: int | None = None
    hid: int | None = None
    vhid: int | None = None
    hlayers: int | None = None
    vlayers: int | None = None

    @classmethod
    def of(cls, mdir: Any) -> dict[str, Any]:
        """Model dir MDIR's arch.json as written ({} when it has none: every model before I-081)."""
        from pathlib import Path
        rec = cls.read_if(Path(mdir) / "arch.json")
        return rec.as_dict() if rec is not None else {}
