"""A release measure's figures, typed (IDEAS I-529, I-692): the public Measure of release.json (PeriodInfo.measured)
with its line, numeral and language counts, and MeasureProvenance, its research names in <release>.provenance.json
(PeriodProvenance.measured). files.py holds every other release model; schema.json takes these through PeriodInfo.

A measure's status keeps validation and confirmation apart: final_test, validation or historical (measures.measure
checks it against the set's frozen role). Every figure is given, with the plain source it was read from (sources), or
None and named in missing with the reason (missing): never zero, never left out."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import model_validator

from .rows import Strict

Status = Literal["historical", "validation", "final_test"]
ALWAYS_SOURCED = ("sign", "model")      # a measure's sources always name these; the others when given
# parts of a sourced figure (numerals, decoder): named in missing when None, never in sources
UNSOURCED = ("numerals.predicted", "numerals.precision", "same_decoder_as_drafts")
NumeralKind = Literal["glyphs_at_reference_numerals", "numeral_signs"]
GLYPH_NUMERALS: NumeralKind = "glyphs_at_reference_numerals"


class LineCounts(Strict):
    """Whole lines of the scored tablets, over every line the reader wrote: reference, the lines of the published
    transliterations; omitted, those the reader wrote no line for; eligible, the reference lines of at least four
    signs, all visible and none unreadable; exact, the eligible lines read sign for sign."""
    # cuneiform.line_tally (I-612, F-0270) through the read's scorecard.parquet (cuneiform.scorecard), arm "all":
    # refs, omitted, eligible, exact.
    reference: int
    omitted: int
    eligible: int
    exact: int

    @model_validator(mode="after")
    def _counts(self) -> LineCounts:
        if not (0 <= self.exact <= self.eligible <= self.reference and 0 <= self.omitted <= self.reference):
            raise ValueError(f"inconsistent line counts {self.model_dump()}")
        return self


class NumeralCounts(Strict):
    """Numeral signs of the scored tablets, counted as the transliteration parse names them (kind).
    glyphs_at_reference_numerals: glyph recovery at reference numeric positions. The parse names a numeral by its
    glyph (1(disz) and disz are one glyph), so references are the positions where the published transliterations read
    a numeral and matches those where the reader wrote that glyph; whether the reader meant a number there, and which
    count and unit, is not known, so predicted and precision are None (the measure's missing says why).
    numeral_signs: the parse names a numeral by its count and unit as one sign (5(disz); a count of 10-59 disz as its
    tens and units, 3(u) 5(disz)); references are the visible numeral signs of the published transliterations,
    matches those the reader wrote at their place, predicted the numeral signs the reader wrote, and precision the
    share of those that match a sign of the transliteration (None when it wrote none, the measure's missing saying
    so). Either way they count signs, not whole amounts."""
    # cuneiform.line_tally through scorecard.parquet, arm "all": matches / references are recovered_explicit_num /
    # explicit_num (the gold's numeric readings, matched by the scorer's sign key); predicted is pred_num and precision
    # 1 - false_num / pred_num, which find a predicted numeral by its key's N(UNIT) form: meaningful only where the
    # parse keys numerals so (numeral_signs: atf.GOLD_PARSES numeral_v7 off).
    kind: NumeralKind
    references: int
    matches: int
    predicted: int | None
    precision: float | None

    @model_validator(mode="after")
    def _counts(self) -> NumeralCounts:
        if not (0 <= self.matches <= self.references and (self.predicted is None or self.predicted >= 0)):
            raise ValueError(f"inconsistent numeral counts {self.model_dump()}")
        if self.kind == GLYPH_NUMERALS:
            if self.predicted is not None or self.precision is not None:
                raise ValueError("glyph recovery at reference numeric positions gives no predicted numerals or "
                                 "numeral precision")
        elif self.predicted is None or (self.precision is None) != (self.predicted == 0):
            raise ValueError("numeral signs give the predicted count, and a precision exactly when some were predicted")
        return self


class LanguageCounts(Strict):
    """The scored tablets by the language their CDLI catalogue entry gives (counts, as the catalogue writes it; a
    tablet whose entries give different languages counts under them joined by "; "); no_language, the tablets whose
    entry gives none; not_in_catalogue, the tablets with no entry in the catalogue (under any number they carry)."""
    # A tablet is looked up under every id of its object (cuneiform.idaliases: an eBL fragment and the P-number it
    # carries).
    counts: dict[str, int]
    no_language: int
    not_in_catalogue: int


class Measure(Strict):
    """A reader scored on a set of tablets with published transliterations (label says which, in plain words).
    status says what kind of figure it is: final_test (held-out test tablets: the confirmation), validation (tablets
    used to choose among readers or settings: never a test figure) or historical (an earlier figure kept for
    reference). frozen_set: whether the tablets are a frozen benchmark set; only a historical figure may come from
    tablets that are not. The tablets: set_tablets, the frozen set's (None: not a frozen set); excluded, the set's
    tablets left out by rule before any reading (a held-out benchmark tablet, a tablet screened out for links to the
    reader's training material), counted by the stated reason in excluded_reasons; eligible, set_tablets less
    excluded: the comparison's denominator; unavailable, the eligible tablets not scored (e.g. no photo or no
    published transliteration to score against), counted by the stated reason in unavailable_reasons; scored, the
    tablets the figures are computed on. scored + excluded + unavailable = set_tablets, so a part of a set is never
    shown as the whole: the figures are on the scored tablets, their coverage scored / eligible. A measure of tablets
    outside a frozen set has set_tablets and eligible None and nothing excluded or unavailable. model and decoder name
    the reader that made the scored readings (decoder None when the reading records no decoding);
    same_model_as_drafts and same_decoder_as_drafts say whether they are the period's drafts' own (the decoder's None
    when either reading records no decoding; a final test may be decoded otherwise than the drafts, and says so
    here). The numbers: sign precision, recall and F1, the sign error rate with its 95% CI and the wrong-tablet
    control (the same readings scored against another tablet's transliteration), the character error rate of the
    words with its CI and control, whole lines, numeral signs (NumeralCounts: their kind says how they are counted),
    and the languages and scripts of the tablets. A figure with no source is None and named in missing with the
    reason (a part of one too: numerals.predicted, numerals.precision); sources says in plain words where each figure
    given comes from. why: what these numbers stand for, when they are not the set's reference numbers."""
    # From the run's ser.json and scorecard.parquet and the release's CDLI catalogue; the set code, run, finding,
    # files and versions behind each source are in the provenance file (MeasureProvenance.sources, the same keys).
    label: str
    role: str
    status: Status
    frozen_set: bool
    why: str | None
    model: str
    decoder: str | None
    same_model_as_drafts: bool
    same_decoder_as_drafts: bool | None
    set_tablets: int | None
    excluded: int
    excluded_reasons: dict[str, int]
    eligible: int | None
    unavailable: int
    unavailable_reasons: dict[str, int]
    scored: int
    sign_p: float
    sign_r: float
    sign_f1: float
    ser: float
    ser_ci: list[float]
    ser_control: float
    cer: float | None
    cer_ci: list[float] | None
    cer_control: float | None
    lines: LineCounts | None
    numerals: NumeralCounts | None
    languages: LanguageCounts | None
    scripts: dict[str, int] | None
    sources: dict[str, str]
    missing: dict[str, str]

    @model_validator(mode="after")
    def _explicit(self) -> Measure:
        if self.role == "test" and self.status != "final_test":
            raise ValueError(f"{self.label}: the test measure is a final_test figure, not {self.status}")
        self._whole_set()
        if (self.cer is None) != (self.cer_ci is None) or (self.cer is None) != (self.cer_control is None):
            raise ValueError(f"{self.label}: a CER with its CI and control, or none of them")
        given: dict[str, object] = {"decoder": self.decoder, "cer": self.cer, "lines": self.lines,
                                    "numerals": self.numerals, "languages": self.languages, "scripts": self.scripts,
                                    "same_decoder_as_drafts": self.same_decoder_as_drafts}
        if self.numerals is not None:
            given["numerals.predicted"] = self.numerals.predicted
            given["numerals.precision"] = self.numerals.precision
        absent = {k for k, v in given.items() if v is None}
        if set(self.missing) != absent or not all(r.strip() for r in self.missing.values()):
            raise ValueError(f"{self.label}: missing must name exactly the figures without a value "
                             f"({sorted(absent)}), each with its reason; got {sorted(self.missing)}")
        sourced = {*ALWAYS_SOURCED, *(k for k, v in given.items() if v is not None and k not in UNSOURCED)}
        if set(self.sources) != sourced or not all(r.strip() for r in self.sources.values()):
            raise ValueError(f"{self.label}: sources must name exactly the figures given ({sorted(sourced)}); "
                             f"got {sorted(self.sources)}")
        lang = self.languages
        if lang is not None and sum(lang.counts.values()) + lang.no_language + lang.not_in_catalogue != self.scored:
            raise ValueError(f"{self.label}: the languages must count the {self.scored} scored tablets")
        return self

    def _whole_set(self) -> None:
        """The tablets scored, excluded and unavailable make the frozen set, each count its reasons' sum; eligible is
        the set less the excluded; only a historical figure comes from another set."""
        if not self.frozen_set:
            if self.status != "historical":
                raise ValueError(f"{self.label}: only a historical figure may come from tablets outside a frozen set")
            if (self.set_tablets is not None or self.eligible is not None or self.excluded or self.unavailable
                    or self.excluded_reasons or self.unavailable_reasons):
                raise ValueError(f"{self.label}: tablets outside a frozen set have no set count, eligible count, "
                                 "exclusions or unavailable tablets")
            return
        for n, reasons, what in ((self.excluded, self.excluded_reasons, "excluded"),
                                 (self.unavailable, self.unavailable_reasons, "unavailable")):
            if n != sum(reasons.values()):
                raise ValueError(f"{self.label}: {n} {what} tablets, but their reasons count {sum(reasons.values())}")
            if not all(r.strip() and c > 0 for r, c in reasons.items()):
                raise ValueError(f"{self.label}: each {what} count needs its reason")
        if self.set_tablets is None or self.scored + self.excluded + self.unavailable != self.set_tablets:
            raise ValueError(f"{self.label}: {self.scored} tablets scored, {self.excluded} excluded and "
                             f"{self.unavailable} unavailable must make the set's {self.set_tablets}")
        if self.eligible != self.set_tablets - self.excluded:
            raise ValueError(f"{self.label}: eligible must be the set's {self.set_tablets} less the {self.excluded} "
                             f"excluded, not {self.eligible}")


class ConfirmationSource(Strict):
    """Private provenance for a frozen aggregate. No fabricated legacy per-run gold receipt."""
    report_sha256: str
    scoring_commit: str
    receipt: dict[str, str]
    set: str
    run: str
    config_sha256: str
    predictions_sha256: str
    objects_sha256: str
    roster_sha256: str


class MeasureProvenance(Strict):
    """A measure's research names: its set's code and frozen role (None: not a frozen set), the status the config
    gives it, the run scored and the runs root it was read from (of_record: the set's read of record, with its
    finding), the model and reader string of that run, its decoder settings (decoding, scale, decode_witness, the
    sign LM's SHA-1 and weights), the score versions, and per figure the exact record it was read from (sources: the
    keys of the public Measure.sources). The tablets: how the read's set was found (records.read_set_code, e.g.
    "subset: 147 of 150"), the SHA-1 of the scored tablet ids (sorted, one per line; the roster, predictions, ser.json
    and scorecard agree on them) and of the frozen set's, the excluded and the unavailable ids with their reasons, the
    screen the non-held-out exclusions are exactly (its version, measures.SCREENS; None: none screened), and the
    predictions' SHA-1 both ser.json and the scorecard were computed from. The gold: the gold parse and gold revision
    the read was scored under (its ser.json's inputs), the gold it was scored on ({"source": "data root"} or the
    validation-only folder's {"source": "validation sets", "dir" (its name), "manifest_sha256", "version"},
    release.valgold), the SHA-256 of each scored tablet's actual gold bytes (a forward version's corrected file where it
    corrects one) and their digest with the parse, revision and parser (release.receipt.gold_digest), and the regen
    receipt that binds them to ser.json and the scorecard ({"sha256", "origin"}; None for a read not regenerated)."""
    set: str
    set_role: str | None
    status: Status
    run: str
    runs_root: str
    of_record: bool
    set_how: str
    tablets_sha1: str
    set_sha1: str | None
    excluded: dict[str, str]
    unavailable: dict[str, str]
    screen: str | None
    preds_sha1: str
    finding: str | None
    model: str
    model_identity: dict[str, str | None]
    reader: str
    decoder: dict[str, str | int | float | None]
    gold_parse: str
    gold_revision: str
    gold: dict[str, str]
    gold_files: dict[str, str]
    gold_digest: str
    receipt: dict[str, str] | None
    ser_version: str
    cer_version: str | None
    cer_word_model: str | None
    sources: dict[str, str]


if TYPE_CHECKING:
    from .files import PeriodInfo


def check_support(period: PeriodInfo) -> None:
    """Keep calibrated and sign-only evidence distinct, including absent threshold measurements."""
    required = (period.words, period.calibration, period.doubt, period.line_threshold, period.sign_precision)
    if period.sign_precision_unavailable is not None and (not period.sign_precision_unavailable.strip() or period.sign_only_reason is not None
                or period.sign_precision is not None or period.facts is not None or period.facts_info is not None):
        raise ValueError("unavailable threshold precision requires a full period without precision or facts")
    if period.sign_only_reason is None:
        if any(field is None for field in required[:-1]) or (period.sign_precision is None
                                                             and period.sign_precision_unavailable is None):
            raise ValueError("full periods require words, calibration, doubt, line threshold and precision")
        if "test" not in period.measured:
            raise ValueError("full periods require their test figure (measured.test)")
    elif (not period.sign_only_reason.strip() or
          any(field is not None for field in (*required, period.facts, period.facts_info, period.matching))):
        raise ValueError("sign-only periods require a reason and no unsupported layers")
    elif any(m.cer is not None for m in period.measured.values()):
        raise ValueError("sign-only periods publish no words, so their measures carry no character error rate")
