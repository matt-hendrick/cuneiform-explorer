"""A read's lines as one plain table (IDEAS I-383): runs/<run>/read.tsv, one row per predicted line.

lines(run_dir) gives one record per line of every tablet of a run, in the reader's order: the tablet, the surface, the
column ("" when the face was read as one column), the line's label, its signs (the sign names, as the reader wrote
them), its words (from the run's words.json, "" when the run has none) and the mean and lowest confidence of its signs.
write_tsv() writes them to runs/<run>/read.tsv, a file that a spreadsheet or a text editor opens. `cuneiform read`
writes it after every read (cuneiform.portable.read), and `cuneiform export RUN` writes it for a read made before.
An ATF writer (IDEAS I-239) takes the same records from lines().

A words.json whose lines do not match the prediction's (another surface or label at the same place) stops (rule 4):
words are never put on another line's row."""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path

from . import predstore as PS, runwords as RW
from .errors import CuneiformError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Iterable

FILE = "read.tsv"
COLUMNS = ("tablet", "surface", "column", "line", "signs", "words", "mean_confidence", "min_confidence")


class LinesError(Exception):
    pass


def display_words(signs: list[str], words: list[dict[str, Any]], parser: str, period: str | None = None
                  ) -> tuple[list[str], list[str], frozenset[int]]:
    """Return checked word spellings, unmarked sign tokens and the positions that need a literal sign with '?'.
    PERIOD is the read's period, which word_abstention.numeral_rule uses to choose the rule."""
    from . import edition as ED
    if parser == "v7":
        from .word_abstention import abstain_v7, numeral_rule
        view = abstain_v7(signs, words, numeral_rule(period))
        marked = [k in view.withheld_signs for k in range(len(signs))]
        texts, tokens = ED.export_words(signs, view.words, marked, gold_parse=parser)
        return texts, tokens, view.withheld_signs
    if (problem := ED.word_index_problem(words, len(signs))) is not None:
        raise ValueError(problem)
    texts, tokens = ED.export_words(signs, words, [False] * len(signs), gold_parse=parser)
    return texts, tokens, frozenset()


def _text(atf: str, words: list[dict[str, Any]], parser: str | None, where: str, period: str | None = None) -> str:
    """Use checked spellings for bound reads. Older reads may lack parts entirely."""
    if parser is None:
        spellings: list[str] = [x["w"] for x in words]
        return " ".join(spellings)
    from . import edition as ED
    signs = ED.line_signs(atf, gold_parse=parser)
    if not signs and not words:
        return ""
    try:
        return " ".join(display_words(signs, words, parser, period)[0])
    except (KeyError, ValueError, TypeError) as exc:
        raise LinesError(f"{where}: cannot export {parser} words: {exc}") from exc


def _conf(xs: Iterable[float | None] | None) -> tuple[str, str]:
    xs = [float(x) for x in (xs or []) if x is not None]
    return (f"{sum(xs) / len(xs):.2f}", f"{min(xs):.2f}") if xs else ("", "")


def lines(run_dir: Path, *, ref: Path | None = None) -> list[dict[str, Any]]:
    """One record per predicted line of RUN_DIR (keys: COLUMNS), tablets in order, lines in the reader's order."""
    run_dir = Path(run_dir)
    if PS.layout(run_dir) is None:
        raise LinesError(f"{run_dir} holds no prediction")
    try:
        record = RW.checked_words(run_dir)
    except CuneiformError as exc:
        raise LinesError(str(exc)) from exc
    binding = record.record.reader_parse if record else None
    words = record.tablets if record else {}
    if binding is None or ref is None:
        return _rows(run_dir, words, binding.version if binding else None)
    # The portable parent process may serve several homes, unlike its reader subprocesses.
    from . import atf, rootswitch
    previous = atf.REF
    rootswitch.use_ref(ref)
    try:
        return _rows(run_dir, words, binding.version)
    finally:
        rootswitch.use_ref(previous)


def _rows(run_dir: Path, words: dict[str, list[dict[str, Any]]], parser: str | None) -> list[dict[str, Any]]:
    out = []
    period = RW.read_period(run_dir) if parser == "v7" else None
    for pid, pred in PS.preds(run_dir).items():
        wl = words.get(pid)
        if parser is not None and wl is None:
            raise LinesError(f"{run_dir / 'words.json'}: no words for {pid}")
        if wl is not None and len(wl) != len(pred["lines"]):
            raise LinesError(f"{run_dir / 'words.json'}: {pid} has {len(wl)} lines of words, the prediction "
                             f"{len(pred['lines'])} lines")
        for i, ln in enumerate(pred["lines"]):
            w = None if wl is None else wl[i]
            if w is not None and (w["surface"], w["label"]) != (ln["surface"], ln.get("label")):
                raise LinesError(f"{run_dir / 'words.json'}: {pid} line {i} is {w['surface']} {w['label']}, the "
                                 f"prediction's is {ln['surface']} {ln.get('label')}")
            mean, low = _conf(ln.get("sign_conf"))
            col = ln.get("column")
            out.append({"tablet": pid, "surface": ln["surface"], "column": "" if col in (None, "", "0") else str(col),
                        "line": ln.get("label") or "", "signs": ln.get("atf") or "",
                        "words": _text(ln.get("atf") or "", w.get("words") or [], parser,
                                       f"{run_dir / 'words.json'}: {pid} line {i}", period)
                        if w is not None else "",
                        "mean_confidence": mean, "min_confidence": low})
    return out


def write_tsv(run_dir: Path, *, ref: Path | None = None) -> Path:
    """RUN_DIR/read.tsv from lines(): tab-separated, a header row, UTF-8; written whole or not at all."""
    run_dir = Path(run_dir)
    rows = lines(run_dir, ref=ref)
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    f = run_dir / FILE
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    os.replace(tmp, f)
    return f
