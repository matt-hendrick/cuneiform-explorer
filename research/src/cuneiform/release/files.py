"""The files of a drafts release (IDEAS I-529), typed: one pydantic model per file (a Parquet file's model is its
row), one writer and one reader each, the shape checked both ways, in the style of cuneiform.ondisk (I-418).

  release.json           ReleaseInfo     what the release is: id, date; per period the model, word model, measured
                                         numbers (figures.Measure), calibration, doubt rule, line threshold,
                                         coverage; source snapshots
  tablets.parquet        TabletRow       one row per photographed tablet considered, withheld ones too (with the reason)
  lines.parquet          LineRow         signs in reading order, calibrated P(right) per sign, '?' per sign, positions
                                         in photo pixels
  words.parquet          WordRow         the words layer: each word's reading and the signs it spans
  editions.parquet       EditionRow      each drafted tablet's draft edition in C-ATF, '?' on its doubtful signs
                                         (cuneiform.edition, IDEAS I-239 and I-540)
  facts.parquet          FactRow         Ur III year, month and commodity facts (cuneiform.facts) with their confidence
  catalogue-views.json                   optional list of credited CDLI tablet IDs and additional view kinds
  edited.parquet         EditedRow       the edited tablets indexed, one row each (a CDLI text and the eBL fragments
                                         carrying its number are one): catalogue facts and links, no edition text
  edited_lines.parquet   EditedLineRow   their lines: surface, column, label and sign count, no text
  signkeys.parquet       SignKeyRow      every reading of the sign list the gold parser uses, to the sign it names
  signgrams/<n>/<hh>.bin ShardHeader     the JSON head of a posting shard (grams.py writes and reads the shard)
  signgrams-alt/<n>/<hh>.bin             only when a period's config sets edited_parse "v7": its editions' lines in
                                         a second spelling of sign names, where it differs, at the same line and
                                         positions, in signgrams' shard format; searched on its own, never pooled
                                         with signgrams/ (spellings.py)
  signgrams-alt/info.json                with it: the periods, per period the lines that differ, are indexed, stay in
                                         the first spelling only, and the texts left unaligned; n-gram, posting and
                                         byte counts (spellings.Spelled.write; not in schema.json, which a release
                                         without the option writes unchanged)
  signgrams-alt/same-lines.json          with it: per text of the family, the lines aligned as reading the same in
                                         both spellings ({tid: [line, ...]}), which search reads in both
  schema.json                            the JSON Schema of every model above (schema())
  NOTICE.md                              the sources, credits and terms (cuneiform.release.notices), listed and
                                         hashed in release.json files like every other file
  NOTICES.json                           the same notices, machine-readable, from the same records; listed and
                                         hashed the same way

and, beside the folder, <release>.provenance.json (Provenance): what the release was built from, for this repository
only: the commit, the config, the research names of the models, sets and runs behind each number and their versions,
the matching record, the source files' local paths.

The release is public (IDEAS I-540): it names nothing of this repository (no run, set or model code, commit, path,
card or finding id, version tag of ours) and none of its jargon. Models and sets go by the public labels the config
gives them ("the Ur III reading model, version 2026-11-22"). The models' docstrings are schema.json's descriptions, so
they say what a field holds in plain words; the research notes go in # comments.

Every model forbids unknown fields, so nothing the models do not name reaches a file; display settings (colours,
legends, labels) are the site's. The release holds no image (check_no_images: photos load from their sources). Text ids: `tid` numbers every text
of a release, drafts (tablets.parquet) and edited texts (edited.parquet) in one sequence, so a posting names its text
by one integer; `line` is the line's index in its text's reading order.

Readings (WordRow.reading, SignKeyRow.reading) are C-ATF ASCII: sz, s, and t, for š, ṣ and ṭ, h for ḫ, j for ŋ, and an
index as plain digits (du3, not du₃), a compound's 'times' as x (|GA2xAN|); SignKeyRow.reading_unicode gives the sign
list's own spelling. Sign names are C-ATF ASCII in upper case, but for a compound's 'times', OSL's × (|GA2×AN|, the
class the gold parser names). How readings are displayed is the site's."""
from __future__ import annotations

import json
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Union, get_args, get_origin

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cuneiform.ondisk_base import Record, RecordError
from cuneiform.ondisk_reads import ReaderParse
from . import credits as CR
from . import figures as FG
from . import notices as NT
from . import parquet_groups
from .rows import (EnvelopePhoto, EditionRow, Face, Strict, SurfaceAdvisory, SurfaceCoverage, is_envelope,
                   surface_fault)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

FORMAT = "cuneiform-explorer-release-12"  # 6: positions_withheld; 7: surface_coverage, 8: envelope_photo,
# 9: a measure's status, reader, decoder, lines, numerals, languages, scripts, sources and missing, exclusions apart
# from refusals, and its gold parse and source (I-692; release/__init__.py says what changed before any release);
# 10: a measure's tablets as set_tablets / excluded / eligible / unavailable / scored, and numerals by kind with
# predicted and precision nullable (I-692; release/__init__.py, "Release format 10"); 11: each photograph's display
# (inline or link), its basis and caption licence, and release.json overlay_credit (I-689; "Release format 11"); 12:
# each tablet's per-surface review advisories, repeat and missing_text (I-712; "Release format 12")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".tif", ".tiff", ".bmp", ".avif"})
# release.json overlay_credit: what the marks drawn over a photograph are (I-689), apart from the photograph's own credit
OVERLAY_CREDIT = ("Sign positions, line traces and face boxes drawn over a photograph are this release's machine-read "
                  "output, added by this project. They are not part of the photograph or of its source's record.")
# why a tablet considered has no draft in the release (TabletRow.withheld)
WITHHELD = {
    "photo_identity": "The same view appears under different catalogue numbers. "
                      "We cannot verify its attribution to this record.",
    "shared_plate": "Several records share this photograph. We cannot isolate the reading for this record.",
    "unsupported_script": "The reader cannot transcribe the script documented for this photograph.",
    "no_tablet_view": "The photograph shows no visible tablet surface.",
    "no_supported_lines": "No text remains after excluding a scale or printed matter from the draft.",
    "photo_small": "The photo is small (under half a megapixel), and the reader produced no line of text from it.",
    "few_signs_detected": "Fewer than three signs were detected on each view read, and the reader produced no line "
                          "of text from them.",
    "no_lines": "The reader produced no line of text from this photo.",
    "no_photo": "The photo the draft was read from is not available here, so it cannot be checked.",
    "photo_changed": "The photo has changed since the draft was read from it.",
    "no_source_url": "The photo has no public address, so the browser could not load it.",
}
# why words.parquet holds no words of a tablet (TabletRow.words_withheld)
WORDS_TRAINED = ("This tablet's ID appears in the pool of texts used to train or select the word reader. "
                 "We omit the words because the reader may have memorized them.")
# why a drafted tablet carries no face regions and no sign positions (TabletRow.positions_withheld, I-544)
POSITIONS_UNVERIFIED = ("No record shows that this is the photo the draft was read from, so its face regions and sign "
                        "positions are left out.")


class TabletRow(Strict):
    """A photographed tablet the release considered. status drafted: its lines are in lines.parquet; withheld: no line
    is, and `withheld` names the reason (a key of WITHHELD). Catalogue fields are the CDLI catalogue's, None when it
    has none. The photo: where the browser loads it (photo_url), whether its source lets the browser read its bytes
    (photo_cors: then it checks photo_sha256, the SHA-256 as served; otherwise only the size), photo_bytes (the
    served file's size, None when unknown: CDLI photos can be tens of MB), the pixel size of the photo the model read
    (photo_read_width, photo_read_height) and the long side the photo was kept at for reading (photo_max_side; None:
    the photo was read as served, at full size), so overlays use only that photo and lines with position_frame 'photo'. faces: the face regions
    the reading recorded; None when it recorded none. edition: the key of the tablet's row in edited.parquet when it
    is edited (cdli_url, ebl_url link its editions), else None. words_withheld: why words.parquet holds no words of
    the tablet (its ID is in the word reader's training or selection pool, or the period provides signs only),
    else None. positions_withheld:
    why faces is None and its lines carry no positions although they were read (POSITIONS_UNVERIFIED: no record
    identifies the photo read with this one), else None. surface_coverage: the draft's recorded surface roles,
    omitted for withheld tablets and unavailable in earlier releases. Only envelope_photo identifies the
    photograph of envelope surfaces. When absent, their photo is unavailable or unverified. advisories: review cues
    per surface read, one per surface and kind (repeat, missing_text), flagged, clear or unchecked with their
    evidence; on drafted tablets and on tablets withheld because the read produced no line (photo_small, few_signs_detected,
    no_lines), None
    otherwise and in earlier releases. An advisory never changes the reading and never says a surface is blank."""
    # The photo fields come from tools/viewer's browser mode (IDEAS I-495); reads before 2026-11-30 recorded no faces.
    tid: int
    id: str
    period: str
    status: Literal["drafted", "withheld"]
    withheld: str | None
    release: str
    model: str
    designation: str | None
    museum_no: str | None
    catalogue_period: str | None
    provenience: str | None
    genre: str | None
    collection: str | None
    object_type: str | None
    dates_referenced: str | None
    photo_url: str | None
    photo_page_url: str | None
    photo_source: str | None
    photo_credit: str | None
    photo_cors: bool | None
    photo_sha256: str | None
    photo_bytes: int | None
    photo_read_width: int | None
    photo_read_height: int | None
    photo_max_side: int | None
    photo_display: Literal["inline", "link"] | None
    photo_display_basis: str | None
    photo_licence: str | None
    photo_licence_url: str | None
    faces: list[Face] | None
    edited: bool
    edition: str | None
    cdli_url: str | None
    ebl_url: str | None
    n_lines: int
    n_lines_included: int
    n_signs: int
    mean_sign_p: float | None
    words_withheld: str | None
    positions_withheld: str | None = None
    surface_coverage: SurfaceCoverage | None = None
    envelope_photo: EnvelopePhoto | None = None
    advisories: list[SurfaceAdvisory] | None = None

    @model_validator(mode="after")
    def _display(self) -> TabletRow:
        if (self.photo_url is None) != (self.photo_display is None) or (self.photo_display is None) != (
                self.photo_display_basis is None) or (self.photo_url is None and self.photo_licence is not None):
            raise ValueError(f"{self.id}: a photograph names its display and basis, and only a photograph a licence")
        if self.photo_display is not None and self.photo_display_basis is not None and (fault := CR.display_fault(
                self.photo_display, self.photo_display_basis, self.photo_licence, self.photo_licence_url,
                cdli_bytes=self.photo_source == "CDLI" and self.photo_sha256 not in (None, ""))) is not None:
            raise ValueError(f"{self.id}: {fault}")
        return self

    @model_validator(mode="after")
    def _status(self) -> TabletRow:
        if (self.status == "withheld") != (self.withheld is not None):
            raise ValueError(f"{self.id}: status {self.status} with withheld={self.withheld!r} (a withheld tablet "
                             "names its reason, a drafted one none)")
        if self.withheld is not None and self.withheld not in WITHHELD:
            raise ValueError(f"{self.id}: unknown withheld reason {self.withheld!r} (known: {sorted(WITHHELD)})")
        if self.edited != (self.edition is not None):
            raise ValueError(f"{self.id}: edited={self.edited} with edition={self.edition!r}")
        if self.envelope_photo is not None:
            self.envelope_photo.check(self.id)
            if self.withheld is not None or self.envelope_photo.url == self.photo_url:
                raise ValueError(f"{self.id}: unexpected envelope photo")
        if self.positions_withheld is not None and self.faces is not None:
            raise ValueError(f"{self.id}: positions withheld with face regions")
        if (fault := surface_fault(self.withheld, self.n_lines, self.surface_coverage, self.advisories)) is not None:
            raise ValueError(f"{self.id}: {fault}")
        if self.status == "withheld" and self.n_lines:
            raise ValueError(f"{self.id}: withheld with {self.n_lines} lines")
        return self


# ---- lines.parquet ------------------------------------------------------------------------------------------------
class LineRow(Strict):
    """A drafted line. signs: sign names in reading order; sign_p: each sign's calibrated P(right); sign_doubt: the
    signs the draft edition marks '?' (the period's doubt rule, release.json); line_p: the mean of sign_p; line_conf:
    the reader's own mean sign confidence, before calibration; included: line_conf is at least the period's line
    threshold (release.json, line_threshold); sign_x and sign_y give one pair per sign in pixels of the photo as read.
    position_frame 'photo' means calibrated estimates suitable for photo overlays. 'raw' means approximate reader
    outputs that may be displaced from the signs. Do not overlay raw points. All three fields are null when positions
    are unavailable or local to a crop. In sign-only periods sign_p, sign_doubt and line_p are null and every line
    is included without filtering."""
    tid: int
    line: int
    surface: str
    column: str
    label: str
    signs: list[str]
    sign_p: list[float] | None
    sign_doubt: list[bool] | None
    line_p: float | None
    line_conf: float
    included: bool
    position_frame: Literal["raw", "photo"] | None
    sign_x: list[float] | None
    sign_y: list[float] | None

    @model_validator(mode="after")
    def _lengths(self) -> LineRow:
        if is_envelope(self.surface) and self.position_frame is not None:
            raise ValueError("envelope positions cannot refer to the tablet photo")
        missing = (self.sign_p is None, self.sign_doubt is None, self.line_p is None)
        if any(missing) and (not all(missing) or not self.included):
            raise ValueError("uncalibrated lines require null sign_p, sign_doubt and line_p and included=true")
        n = len(self.signs)
        bad = [k for k in ("sign_p", "sign_doubt", "sign_x", "sign_y") if getattr(self, k) is not None and len(getattr(self, k)) != n]
        if bad or (self.sign_x is None) != (self.sign_y is None):
            raise ValueError(f"text {self.tid} line {self.line}: {n} signs, but {bad or 'one position axis only'}")
        if (self.position_frame is None) != (self.sign_x is None):
            raise ValueError(f"text {self.tid} line {self.line}: position_frame and coordinates must agree")
        return self


# ---- words.parquet ------------------------------------------------------------------------------------------------
class WordRow(Strict):
    """A word of a drafted line, as the period's word model reads its signs: reading (C-ATF; a value whose bare
    reading names another sign than the one read carries that sign, as the editions write it: mu-kux(DU)) and the
    indices of the line's signs it spans."""
    tid: int
    line: int
    word: int
    reading: str
    signs: list[int]


# ---- facts.parquet ------------------------------------------------------------------------------------------------
class FactRow(Strict):
    """A fact of an included line (an Ur III year, month or commodity formula): its kind, quantity and value as sign names, the span of the line's
    signs it covers [start, end), and p, the mean calibrated P(right) of those signs."""
    tid: int
    line: int
    kind: Literal["year", "month", "commodity"]
    quantity: list[str]
    value: list[str]
    start: int
    end: int
    p: float


# ---- edited.parquet, edited_lines.parquet -------------------------------------------------------------------------
class EditedRow(Strict):
    """An edited tablet indexed (no edition text), one row per tablet: edition, its key ("cdli:<P-number>" when it
    has a CDLI number, else "ebl:<fragment number>"); its CDLI text (cdli_id, cdli_url) and the eBL fragments that
    carry its number (ebl_ids, ebl_urls), either may be absent; lines_from, the text ("cdli:<id>" or "ebl:<id>") its
    lines and n-grams come from: of its texts, the one with the most signs. Catalogue facts are the CDLI catalogue's,
    else the eBL fragment's."""
    tid: int
    edition: str
    cdli_id: str | None
    cdli_url: str | None
    ebl_ids: list[str]
    ebl_urls: list[str]
    lines_from: str
    designation: str | None
    museum_no: str | None
    period: str | None
    provenience: str | None
    genre: str | None
    collection: str | None
    n_lines: int
    n_signs: int

    @model_validator(mode="after")
    def _ids(self) -> EditedRow:
        if (self.cdli_id is None) != (self.cdli_url is None) or len(self.ebl_ids) != len(self.ebl_urls):
            raise ValueError(f"{self.edition}: every id has its link")
        if self.cdli_id is None and not self.ebl_ids:
            raise ValueError(f"{self.edition}: no text")
        return self


class EditedLineRow(Strict):
    """A line of an edited text: where it stands and how many signs its n-grams were cut from; no text."""
    tid: int
    line: int
    surface: str
    column: str
    label: str
    n_signs: int


# ---- signkeys.parquet ---------------------------------------------------------------------------------------------
class SignKeyRow(Strict):
    # OGSL, through cuneiform.atf.sign_name
    """A reading of the sign list the transliteration parser uses, and the sign it names: reading
    in C-ATF ASCII, reading_unicode in the sign list's spelling (š, ḫ, subscript index), sign the sign name as the
    release's lines and n-grams write it."""
    reading: str
    reading_unicode: str
    sign: str


# ---- signgrams/<n>/<hh>.bin: the shard's JSON head ----------------------------------------------------------------
class ShardHeader(Strict):
    """The head of a posting shard: grams maps each n-gram (sign names joined by one space) to [first posting,
    postings] in the shard's posting block (schema.json's shard_layout)."""
    format: str
    n: int
    shard: str
    postings: int
    grams: dict[str, list[int]]


# ---- release.json -------------------------------------------------------------------------------------------------
class FileEntry(Strict):
    bytes: int
    sha256: str
    rows: int | None


class SourceFile(Strict):
    """A file of a source snapshot: its name, size and SHA-256."""
    name: str
    bytes: int
    sha256: str


class SourceSnapshot(Strict):
    """A local copy of a source the release read (the CDLI catalogue and ATF, the eBL export): when it was taken and
    the hash of each file."""
    name: str
    kind: Literal["cdli", "ebl"]
    date: str
    files: list[SourceFile]
    texts: int


class Precision(Strict):
    """A precision measured on the test tablets: value, its 95% CI (tablet bootstrap), the items counted, and what it
    measures in plain words."""
    value: float
    ci: list[float]
    n: int
    what: str


class Calibration(Strict):
    """The isotonic map from a sign's confidence to its chance of being right: bin upper edges and P(right) per bin,
    fitted on n_signs scored signs of the same model (why says which)."""
    # cuneiform.calibration, FINDINGS §65; its version and the read it was fitted on are in the provenance file.
    method: str
    why: str
    n_signs: int
    edges: list[float]
    p: list[float]


class Doubt(Strict):
    """When the draft edition marks a sign '?': its confidence is at or below `below`, the confidence of the lowest
    `share` of the n_signs scored signs the calibration was fitted on."""
    # cuneiform.edition's rule (FINDINGS §65's 20% review flag, IDEAS I-239), on the calibration read.
    below: float
    share: float
    n_signs: int


class Threshold(Strict):
    """The line threshold: a line is included when its applies_to (lines.parquet's line_conf, the reader's own mean
    sign confidence before calibration) is at least value; source says so in plain words."""
    value: float
    applies_to: Literal["line_conf"]
    source: str


class WordsInfo(Strict):
    """The word model: its name for readers (with its version date), the SHA-1 of its file and when it wrote the
    words."""
    model: str
    model_sha1: str
    written: str


class SampleInfo(Strict):
    """A sample of the tablets read: how many, by which seed, from which proveniences."""
    n: int
    seed: str
    proveniences: list[str]
    of: int


class Coverage(Strict):
    considered: int
    drafted: int
    withheld: dict[str, int]
    edited_since: int
    sample: SampleInfo | None


class Rate(Strict):
    """A share with its 95% CI (tablet bootstrap)."""
    value: float
    ci: list[float]


class PoolRecall(Strict):
    """The release's drafts whose tablet has an edition in a pool of edited texts: how often the draft finds that
    edition as the best match (recall_at_1) and among the best five, and the ceiling (the edition's own text as the
    query)."""
    pool_texts: int
    tablets: int
    recall_at_1: Rate
    recall_at_5: Rate
    ceiling_at_1: Rate


class LengthRecall(Strict):
    """Recall at 1 for drafts of one length (distinct sign 3-grams), and the share of the release's drafts that long."""
    length: str
    share_of_drafts: float
    tablets: int
    recall_at_1: Rate


class Difference(Strict):
    """A recall-at-1 difference of two reads of the same tablets (the first minus the second), with its 95% paired
    tablet-bootstrap interval; cause says what differs between the reads."""
    cause: str
    tablets: int
    recall_at_1_diff: Rate


class Matching(Strict):
    """How well a draft finds its own edition, measured on the release's own drafts whose
    tablet has an edition: in every edited text of the period (every_provenience) and in the release's own scope
    (shipped); by draft length; on validation tablets read by another model (val); the difference between the two
    models on the same test tablets (paired); the spread between reads that differ only by a named cause; and whether
    a score alone can tell a tablet with an edition from one without (no_edition: at the score that finds found of
    the editions, false_match of the drafts would match some other text when their own edition is removed). summary
    says it in plain words."""
    # From match-eval's record (cuneiform.release.matching); the record and its runs are in the provenance file.
    excluded: dict[str, str]
    every_provenience: PoolRecall
    shipped: PoolRecall
    by_length: list[LengthRecall]
    val_tablets: int
    val_recall_at_1: Rate
    paired: Difference
    spread: list[Difference]
    no_edition_threshold: float
    no_edition_found: float
    no_edition_false_match: float
    summary: str


class FactsInfo(Strict):
    """How the facts were judged: the year measure's settings (support, purity, distance) and why they were chosen, the year lexicon's values and those it names a year for,
    and the year facts left unjudged (their tablet's catalogue names no year)."""
    # cuneiform.facts VERSION, cuneiform.release.years: the versions and the read the settings were tuned on are in
    # the provenance file.
    support: int
    purity: float
    distance: float
    why: str
    lexicon_values: int
    labelled_values: int
    unjudged_year_facts: int


class PeriodInfo(Strict):
    """A period's drafts: the model that read them (its name for readers, with its version date) and when (drafts_read,
    None when not recorded), the word model, the measured numbers, the calibration, the doubt rule, the line threshold,
    the precisions, the facts, the matching and the coverage. A full period lacking threshold precision states why. Its measured holds its test figure under
    "test". A nonblank sign_only_reason identifies drafts with uncalibrated signs only. These periods have no word
    model, calibration, thresholds, facts or matching; their measured figures (often none, or validation ones) carry
    no character error rate."""
    period: str
    model: str
    drafts_read: str | None
    sign_only_reason: str | None
    words: WordsInfo | None
    measured: dict[str, FG.Measure]
    calibration: Calibration | None
    doubt: Doubt | None
    line_threshold: Threshold | None
    sign_precision: Precision | None
    sign_precision_unavailable: str | None = Field(default=None, exclude_if=lambda v: v is None)
    facts: dict[str, Precision] | None
    facts_info: FactsInfo | None
    matching: Matching | None
    coverage: Coverage

    @model_validator(mode="after")
    def _support(self) -> PeriodInfo:
        FG.check_support(self)
        return self


class EditedScope(Strict):
    """Which edited texts the index holds for a period: CDLI catalogue periods and proveniences, eBL script periods
    and sites (an empty provenience list: all)."""
    cdli_periods: list[str]
    cdli_proveniences: list[str]
    ebl_periods: list[str]
    ebl_sites: list[str]


class EditedInfo(Strict):
    """The edited index: texts read per source, the edited tablets they make (edited.parquet's rows), and per
    period the scope; the editions of the drafted tablets are indexed too, whatever their period or place."""
    # The parse's version is in the provenance file.
    texts: dict[str, int]
    tablets: int
    scope: dict[str, EditedScope]


class GramsInfo(Strict):
    format: str
    shard_hash: str
    shards: int
    sizes: list[int]
    grams: dict[str, int]
    postings: dict[str, int]


class ReleaseInfo(Record):
    """release.json. Written last, so a folder with one is complete; files lists every other file with its hash."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    NAME: ClassVar[str] = "release.json"

    format: Literal["cuneiform-explorer-release-12"]
    release: str
    built: str
    periods: dict[str, PeriodInfo]
    sources: list[SourceSnapshot]
    edited: EditedInfo
    signgrams: GramsInfo
    files: dict[str, FileEntry]
    withheld_reasons: dict[str, str]
    overlay_credit: str
    inline_licences: list[str]   # the caption licence labels this release shows inline (config; I-689)


# ---- <release>.provenance.json: for this repository only, beside the folder -----------------------------------------
class ConfigRef(Strict):
    path: str
    sha256: str


class MatchingProvenance(Strict):
    record: str
    run: str
    val_run: str
    paired: list[str]
    spread: list[list[str]]


class PeriodProvenance(Strict):
    """A period's research names behind its public labels: the model, the drafts' run and the reader string of its
    predictions, the word model's file and kind, the transliteration parse, each measure's research names
    (MeasureProvenance), the calibration's version and read (the doubt rule's too), the facts' versions and the read
    their settings were tuned on, the matching's record and runs."""
    model: str
    run: str
    reader: str
    words_model: str | None
    words_kind: str | None
    gold_parse: str
    reader_parse: ReaderParse | None = Field(default=None, exclude_if=lambda v: v is None)
    measured: dict[str, FG.MeasureProvenance | FG.ConfirmationSource]
    calibration_version: str | None
    calibration_run: str | None
    facts: dict[str, str] | None
    positions: str = "emissions"  # older provenance predates display calibration
    matching: MatchingProvenance | None
    # a live cohort read's prepared edge set (cohorts.prepared_edges, I-689 gap 3): its data/... path and the SHA-256
    # of the bytes the build parsed (a record of the set used, for comparison across builds: the read pins none);
    # omitted when there is none, so other builds are unchanged
    edge_set: ConfigRef | None = Field(default=None, exclude_if=lambda v: v is None)


class Provenance(Record):
    """What a release was built from (never served: the release folder holds only release.json's public account)."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    NAME: ClassVar[str] = "provenance.json"

    format: Literal["cuneiform-explorer-release-12"]
    release: str
    built: str
    code_state: dict[str, Any]
    config: ConfigRef
    periods: dict[str, PeriodProvenance]
    edited_parse: str
    sources: dict[str, list[str]]
    notices: NT.NoticesProvenance                 # the notice records' private evidence (I-687)


def provenance_path(folder: Path) -> Path:
    """The provenance file of the release in FOLDER: <release>.provenance.json beside it."""
    return folder.with_name(f"{folder.name}.provenance.json")


# ---- the tables: one writer, one reader -----------------------------------------------------------------------------
TABLES: dict[str, type[Strict]] = {
    "tablets.parquet": TabletRow, "lines.parquet": LineRow, "words.parquet": WordRow,
    "editions.parquet": EditionRow, "facts.parquet": FactRow, "edited.parquet": EditedRow, "edited_lines.parquet": EditedLineRow, "signkeys.parquet": SignKeyRow,
}
META_KEY = b"cuneiform_release"


def _arrow(tp: Any) -> pa.DataType:
    """The Arrow type of a model field's annotation (every field is stored nullable; the model checks None)."""
    origin, args = get_origin(tp), get_args(tp)
    if origin in (Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        if len(inner) != 1:
            raise TypeError(f"no Arrow type for {tp}")
        return _arrow(inner[0])
    if origin is Literal or tp is str:
        return pa.string()
    if origin is list:
        return pa.list_(_arrow(args[0]))
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return pa.struct([pa.field(n, _arrow(f.annotation)) for n, f in tp.model_fields.items()])
    simple = {int: pa.int64(), float: pa.float64(), bool: pa.bool_()}
    if tp in simple:
        return simple[tp]
    raise TypeError(f"no Arrow type for {tp}")


def arrow_schema(model: type[Strict]) -> pa.Schema:
    return pa.schema([pa.field(n, _arrow(f.annotation)) for n, f in model.model_fields.items()])


def _name(path: Path, model: type[Strict]) -> str:
    want = [k for k, m in TABLES.items() if m is model]
    if not want or path.name != want[0]:
        raise RecordError(f"{path}: {model.__name__} is written as {want or 'no table'}, not {path.name}")
    return want[0]


def write_table(path: Path | str, model: type[Strict], rows: Iterable[Mapping[str, Any] | Strict]) -> int:
    """Check every row as MODEL and write PATH (its file name must be MODEL's, TABLES), zstd, through a temporary
    file. Returns the row count. A row that fails stops the write, naming it."""
    p = Path(path)
    name = _name(p, model)
    schema = arrow_schema(model).with_metadata({META_KEY: json.dumps({"format": FORMAT, "file": name})})
    return parquet_groups.write(p, model, rows, schema)


def read_table[M: Strict](path: Path | str, model: type[M]) -> list[M]:
    """PATH's rows, each checked as MODEL; a file of another release format, another table or another schema stops."""
    p = Path(path)
    name = _name(p, model)
    t = pq.read_table(p)
    meta = json.loads((t.schema.metadata or {}).get(META_KEY, b"{}"))
    if meta != {"format": FORMAT, "file": name}:
        raise RecordError(f"{p}: written as {meta or 'no release table'}, expected {FORMAT} {name}")
    if not t.schema.remove_metadata().equals(arrow_schema(model)):
        raise RecordError(f"{p}: its columns are not {model.__name__}'s:\n{t.schema.remove_metadata()}")
    try:
        return [model.model_validate(r) for r in t.to_pylist()]
    except ValidationError as e:
        raise RecordError(f"{p}: a row is not a valid {model.__name__}:\n{e}") from None


# ---- schema.json and the image guard ---------------------------------------------------------------------------------
def all_models() -> dict[str, type[BaseModel]]:
    return {"release.json": ReleaseInfo, **TABLES, "signgrams/<n>/<hh>.bin (head)": ShardHeader}


def schema() -> dict[str, Any]:
    """schema.json: the JSON Schema of each file's model (a table's: one row), under the release format."""
    return {"format": FORMAT, "files": {k: m.model_json_schema() for k, m in all_models().items()},
            "withheld_reasons": WITHHELD,
            "readings": ("C-ATF ASCII: sz, s, and t, for š, ṣ and ṭ, h for ḫ, j for ŋ, an index as plain digits "
                         "(du3 for du₃), a compound's 'times' as x; sign names likewise, in upper case, but for a "
                         "compound's 'times', OSL's × (|GA2×AN|). signkeys.parquet maps each reading, in "
                         "both spellings, to its sign"),
            "shard_layout": ("signgrams/<n>/<hh>.bin, n = 1, 2 or 3, hh = the first byte of SHA-1 of the gram's UTF-8 "
                             "(sign names joined by one space) in lower-case hex: a little-endian uint32 head length "
                             "L, L bytes of UTF-8 JSON (the head), then the postings, 8 bytes each: uint32 tid, "
                             "uint16 line, uint16 position of the gram's first sign in the line, sorted by (tid, line, "
                             "position) within each gram")}


def check_no_images(folder: Path) -> None:
    """Stop when FOLDER holds an image file: the release hosts no photo, crop or thumbnail (they load from CDLI / eBL)."""
    imgs = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if imgs:
        raise RecordError(f"{folder}: a release holds no image, found {imgs[:5]}")
