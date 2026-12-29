"""Typed rows of the data files the scripts read that are not a run's or a model's records (IDEAS I-416, I-418): the
eBL fragment records (the export, data/ext/ebl_api/retrieve_all_*.json "fragments", and the fragments fetched one by
one since) and a study's scan rows as TypedDicts (each checked against every file of its shape when written), a face
set's replay.json as a Record, and the one reader of a CSV file's rows, checked: every row has every header field and
no more, so each row is a
dict[str, str] (csv.DictReader leaves a short row's missing fields None and keeps a long row's extra fields under the
key None; such a row stops here, rule 4).

  MuseumNumber   an eBL museum number {prefix, number, suffix}
  EblFragment    the fields the scripts read of an eBL fragment record (unknown fields are kept as they are)
  ScanRecord     a row of near_copies_v6's scan; LabelledPair, one of its hand-labelled pairs
  FaceReplay     a replay subset's replay.json (a Record: one reader, one writer)
  file_lines     a UTF-8 text file's lines, read in a with block
  csv_rows       a CSV (or TSV) file's rows, checked"""
from __future__ import annotations

import csv
from typing import TYPE_CHECKING, Any, ClassVar, NotRequired, TypedDict

from .ondisk_base import Record

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from os import PathLike


class MuseumNumber(TypedDict):
    """An eBL museum number: "K.2249" is {prefix "K", number "2249", suffix ""}."""
    prefix: str
    number: str
    suffix: str


class EblExternal(TypedDict):
    """An eBL fragment's external numbers: the CDLI number (a few fragments lack it), the Oracc project texts, and the
    other catalogues' numbers (strings, kept as they are)."""
    cdliNumber: NotRequired[str]
    oraccNumbers: NotRequired[list[str]]   # strict-ok: unused-member a key of the eBL export, kept as read


class EblScript(TypedDict):
    period: str


class EblArchaeology(TypedDict):
    site: NotRequired[str | None]


class EblGenre(TypedDict):
    category: list[str]


class EblNotes(TypedDict):
    text: str


class EblFragment(TypedDict):
    """An eBL fragment record: its id (a fragment fetched by number may lack it), museum number, external numbers
    (cdliNumber), script period, ATF, whether it has a photo, its site, genres, notes and museum."""
    _id: NotRequired[str]
    museumNumber: MuseumNumber
    externalNumbers: EblExternal
    script: EblScript
    atf: str
    hasPhoto: bool
    archaeology: NotRequired[EblArchaeology]
    genres: NotRequired[list[EblGenre]]
    notes: NotRequired[EblNotes]
    museum: str


class ScanRecord(TypedDict):
    """One row of near_copies_v6's scan (data/derived/near_copies_v6_scan.jsonl: an evaluation text and a pool text,
    pd_numbers' numbers and the copy's sources; the frozen benchmark/records/lm_near_copies_v6.json's "pairs" are these
    rows annotated); annotate() adds the composition and ruler guards' inputs and each text's kind."""
    eval: str
    copy: str
    coverage: float
    n_eval_line_grams: int
    eval_line_positions: int
    lines_hit: int
    rare_25: int
    comp_eval: NotRequired[list[str] | None]
    comp_copy: NotRequired[list[str] | None]
    ruler_eval: NotRequired[list[str] | None]
    ruler_copy: NotRequired[list[str] | None]
    kind_eval: NotRequired[str]
    kind_copy: NotRequired[str]


class LabelledPair(TypedDict):
    """One hand-labelled pair of lm_near_copies_v6.json's "labelled_sample": its label and why, its numbers (None when
    the pair is not in the scan) and what the rule says of it."""
    eval: str
    copy: str
    label: str
    why: str
    coverage: float | None
    rare_25: int | None
    rule: bool
    not_in_scan: NotRequired[str]
    left_out_by_name: NotRequired[bool]


class FaceReplay(Record):
    """<face set>/replay.json: a replay subset's record (scripts/data/mb_round.py's OB replay pool, na_train.py's NB
    replay set): what it is, its faces and tablets (and the NA training faces it matches), its pid list, the tablets
    left out by reason, the rule and the date. Both writers' layout: indent 1, a newline, the platform's line ending
    (na_train.py wrote ASCII escapes, mb_round.py UTF-8: every record so far is ASCII, the same bytes either way)."""
    NAME: ClassVar[str] = "replay.json"
    ENSURE_ASCII: ClassVar[bool] = False
    NEWLINE: ClassVar[str | None] = None
    what: str
    faces: int
    tablets: int
    pids: str
    left_out: dict[str, int]
    na_train_faces: int | None = None
    rule: Any = None
    date: str | None = None


def file_lines(path: str | PathLike[str]) -> Iterator[str]:
    """A UTF-8 text file's lines as iterating `open(path, encoding="utf-8")` yields them (newline kept), read lazily in
    a with block: the file closes when the last line is read or the iterator is dropped."""
    with open(path, encoding="utf-8") as fh:
        yield from fh


def csv_rows(lines: Iterable[str], delimiter: str = ",", where: str = "CSV") -> Iterator[dict[str, str]]:
    """The rows of LINES (an open file, or its lines) by its header, each checked: a row with a field missing or one
    too many stops (ValueError naming WHERE and the row's line)."""
    reader = csv.DictReader(lines, delimiter=delimiter)
    for r in reader:
        row = {k: v for k, v in r.items() if isinstance(k, str) and isinstance(v, str)}
        if len(row) != len(r):
            raise ValueError(f"{where} line {reader.line_num}: {len(r)} fields read, not the header's "
                             f"{len(reader.fieldnames or ())} (a field missing or one too many)")
        yield row
