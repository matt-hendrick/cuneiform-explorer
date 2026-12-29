"""A read's word-layer records, typed (IDEAS I-418, the cuneiform.ondisk style: one pydantic model per record, one
reader and one writer, the shape checked both ways; the base, Record, is ondisk_base's).

  RunWords       runs/<run>/words.json         the run's words (python -m cuneiform.word_layer writes it; runwords,
                                               runlines, ser, edition_atf.py, release.build and the portable read
                                               read it)
  RunSer         runs/<run>/ser.json           the run's SER and CER (cuneiform.ser.write; ser.read)
  RunWordScores  runs/<run>/word_scores.json   the run's word P / R / F1 and its words' record, kept where words.json
                                               is not (wordscores.write_scores; wordscores.word_scores reads them)
  EditionRecord  <out>/atf.json                an edition's record (python -m cuneiform.edition_write; the portable read)
  WordModels     benchmark/word_models.json    the word model of record per period (kept by hand; runwords reads
                                               it)"""
from __future__ import annotations

from typing import Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from .ondisk_base import Num, Record

# WordsRecord.pairs_checked of a portable read whose word model came with a release's public sidecar (wordpairs.
# read_portable_sources, IDEAS I-725); "sidecar against meta.json" is a research sidecar's, "pair file" the research path
PUBLIC_SIDECAR_CHECK = "sidecar (public form) against meta.json"


class ReaderParse(Record):
    """How to tokenize the predictions of this reader, independently of the word model or evaluation gold."""
    NAME: ClassVar[str] = "word input reader"
    version: Literal["v5", "v7"]
    model_sha1: str = Field(pattern=r"^[0-9a-f]{40}$")
    weights_vocab_sha1: str = Field(pattern=r"^[0-9a-f]{40}$")


class WordsRecord(Record):
    """add_words.py's record of a run's words (words.json's "record", and config.json's "words"): the word model, its
    SHA-1, kind and period code, the SHA-1 of its pairs, how many tablets, whether every tablet was guarded, which
    trained the model (and how that was checked), the script, commit and when. all_guarded is there exactly when the
    sidecar checked was not a release's public copy (pairs_checked PUBLIC_SIDECAR_CHECK, IDEAS I-725): the copy holds
    no guarded ids, and the field would test membership of the evaluation side. Every earlier record has it."""
    NAME: ClassVar[str] = "words record"
    model: str
    model_sha1: str
    kind: str
    code: str
    pairs_sha1: str
    file: str
    tablets: int
    all_guarded: bool | None = None
    script: str
    commit: str
    written: str
    trained: list[str] | None = None                   # words written before the portable read's marks have none
    pairs_checked: str | None = None
    reader_parse: ReaderParse | None = None  # absent on historical words
    engine: dict[str, Any] | None = None                # IDEAS I-546: the tagger's ONNX engine (engines.record); None:
    #                                                     PyTorch, or a backoff model (no network)

    @model_validator(mode="after")
    def _guarded_unless_public(self) -> Self:
        public = self.pairs_checked == PUBLIC_SIDECAR_CHECK
        if public == (self.all_guarded is not None):
            raise ValueError("all_guarded is recorded unless the public sidecar was checked, and never then "
                             f"(pairs_checked {self.pairs_checked!r}, all_guarded {self.all_guarded!r})")
        return self


class RunWords(Record):
    """runs/<run>/words.json: the word model and its SHA-1, add_words.py's record, each tablet's lines of words (one
    per predicted line: edition.py and runlines read them) and the tablets marked as having trained the model, with
    the reason."""
    NAME: ClassVar[str] = "words.json"
    INDENT: ClassVar[int | None] = None                # add_words.py's layout: one line, UTF-8, a newline, the
    NEWLINE: ClassVar[str | None] = None               # platform's line ending
    model: str
    model_sha1: str
    record: WordsRecord
    tablets: dict[str, list[dict[str, Any]]]
    trained: dict[str, str] | None = None


class SerInputs(Record):
    """What a ser.json was computed from (ser.inputs): its definitions' versions, the predictions' and the words'
    SHA-1s, the gold parse and revision."""
    NAME: ClassVar[str] = "ser.json inputs"
    ser_version: str
    cer_version: str
    preds_sha1: str
    words_sha1: str | None
    gold_parse: str
    gold_revision: str


class RunSer(Record):
    """runs/<run>/ser.json (cuneiform.ser.compute): its inputs, the tablets without gold, the sign P / R / F1 and
    counts, the SER block (rate, interval, edits, the wrong-tablet control, the bootstrap, per tablet), the CER block
    when the run has words, and the named subsets."""
    NAME: ClassVar[str] = "ser.json"                   # ser.write's layout: indent 1, UTF-8, a newline
    inputs: SerInputs
    no_gold: int
    sign: dict[str, Num]
    ser: dict[str, Any]
    cer: dict[str, Any] | None = None
    subsets: dict[str, dict[str, Any]]


class RunWordScores(Record):
    """runs/<run>/word_scores.json (cuneiform.wordscores.compute_scores; IDEAS I-603): the scores of a run's words.json,
    committed for every finished run while words.json is committed for the runs of record only. The words' model, its
    SHA-1 and add_words.py's record (words.json's provenance), the words' file SHA-1; scored False with not_scored the
    reason (a run never scored: a backlog read has no gold), else the gold parse, revision and gold words version, the
    run's period, the tablets scored and those without gold, the strict word P / R / F1 with their counts, the
    wrong-tablet control, the fragment-aware score, the named subsets (cuneiform.ser.SUBSETS) and the strict counts per
    tablet (any other stratum regroups them)."""
    NAME: ClassVar[str] = "word_scores.json"
    version: str
    model: str
    model_sha1: str
    record: WordsRecord
    words_sha1: str
    scored: bool
    not_scored: str | None
    gold_parse: str | None = None
    gold_revision: str | None = None
    gold_words: str | None = None
    period: str | None = None
    tablets: int | None = None
    no_gold: int | None = None
    strict: dict[str, Num] | None = None
    wrong_tablet: dict[str, Num] | None = None
    fragment: dict[str, Num] | None = None
    subsets: dict[str, dict[str, Any]] | None = None
    per_tablet: dict[str, list[int]] | None = None


class EditionRecord(Record):
    """<out>/atf.json (python -m cuneiform.edition_write): the writer and its version, the run, how many tablets, lines,
    signs and doubtful signs, the doubt rule (edition.Doubt.as_dict) or why none, the words' model, the script and
    commit that wrote it (a public model version's read: the release version instead, IDEAS I-753) and when."""
    NAME: ClassVar[str] = "atf.json"
    NEWLINE: ClassVar[str | None] = None               # edition_atf.py's layout: indent 1, UTF-8, a newline, the
    writer: str                                        # platform's line ending
    version: str
    run: str
    tablets: int
    lines: int
    signs: int
    doubtful: int
    doubt: dict[str, Any] | None
    no_doubt: str | None
    words: dict[str, str]
    reader_parse: ReaderParse | None = None
    script: str | None = None
    commit: str | None = None
    release: str | None = None                         # a public model version's read: its release, no script/commit
    written: str
    rows_not_read: int | None = None                   # rows decoded empty marked (IDEAS I-240; None: before it)
    catalogue: str | None = None                       # where the seals and object types marked came from

    @model_validator(mode="after")
    def _written_by(self) -> Self:
        """Either the script and commit that wrote it, or (a public model version's read) its release alone."""
        by_code = self.release is None and self.script is not None and self.commit is not None
        by_release = self.release is not None and self.script is None and self.commit is None
        if not (by_code or by_release):
            raise ValueError("atf.json names the script and commit that wrote it, or a public release only")
        return self


class WordModel(Record):
    """One period's word model of record: the model, its SHA-1, kind, the finding that adopted it and since when."""
    NAME: ClassVar[str] = "word model of record"
    model: str
    model_sha1: str
    kind: str
    finding: str | None = None
    since: str | None = None
    note: str | None = None


class WordModels(Record):
    """benchmark/word_models.json: {"periods": {period code: WordModel}} (a note and the date it was updated)."""
    NAME: ClassVar[str] = "word_models.json"
    updated: str | None = None
    periods: dict[str, WordModel]
