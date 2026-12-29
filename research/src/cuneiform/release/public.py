"""The release's public records (IDEAS I-540, I-560): its editions' header, the plain sentences of its config, the
staged words of each tablet and its fact rows. The plain wording of a '#' line and its leak check (REWRITES, LEAKS,
UNREAD, decode, atf) are cuneiform.edition_public's, shared with the portable writer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field as data_field
from typing import TYPE_CHECKING, Any, Literal, cast

from cuneiform.errors import CheckFailedError, GuardError, StaleArtifactError
from cuneiform import edition as EDN, edition_public as EP, facts as FX
from . import files as F, rows as R

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


def edition_header(names: tuple[str, str], words: Mapping[str, Any], read: tuple[str, str | None], written: str,
                   doubt: F.Doubt) -> EDN.Header:
    """The public header of a release's editions: NAMES (the reader's and the word model's public names, model_names),
    READ (the decode, as
    measures.public_decoder gives it, and the day the drafts were read), WRITTEN (the release and its date), the doubt rule in
    plain words. What is marked not read is the period's: dataclasses.replace(header, unread=...)."""
    parser = EDN.word_parser(words)
    return EDN.Header(
        reader=names[0], decode=read[0],
        words=f"{names[1]} (SHA-1 {words['model_sha1'][:10]})", gold_parse=parser,
        run=read[1] or "not recorded",
        written=f"{written}, edition writer {EDN.writer_version(parser)}",
        doubt=(f"'?' after a sign of confidence <= {doubt.below:.4g}, the lowest {doubt.share:.0%} of the "
               f"{doubt.n_signs:,} scored signs used for calibration"))


def decode(c: Mapping[str, object] | None) -> str:
    """measures.public_decoder's decode line: edition_public.decode."""
    return EP.decode(c)


def plain(texts: Mapping[str, str | None], where: str, names: Iterable[str]) -> None:
    """The public sentences a release config writes into release.json (TEXTS: field -> text; labels, why, source),
    checked as atf checks a header line: one that holds a research term (LEAKS, or one of NAMES) stops, naming it."""
    names = list(names)
    for field, s in texts.items():
        bad = EP.leak(s or "", names)
        if bad is not None:
            raise GuardError(subject=f"{where} {field}", reason=f"names {bad!r}, not for a public release: say it in "
                                                                f"plain words\n  {s}", guard="public-release")


def _v7_line(i: int, signs: list[str], line: dict[str, Any], row: dict[str, Any], period: str | None) -> dict[str, Any]:
    """Line I's v7 display copy (word_abstention.display_line); a failure stops, named by its check."""
    from cuneiform.word_abstention import NumeralDisplayError, display_line
    try:
        return display_line(signs, line, row, period)
    except NumeralDisplayError as exc:
        raise CheckFailedError(subject=f"words line {i}", reason=str(exc), check="numeral words") from exc
    except ValueError as exc:
        raise CheckFailedError(subject=f"words line {i}", reason=str(exc), check="read-back") from exc


@dataclass
class DraftWords:
    """Stage one tablet privately until all word rows and its ATF pass validation."""
    lines: list[dict[str, Any]]
    words: list[F.WordRow] = data_field(default_factory=list)
    withheld: str | None = None

    def validation_line(self, i: int, signs: list[str], parser: str | None, row: dict[str, Any],
                        period: str | None = None) -> dict[str, Any]:
        """Keep v7 sign-only slots in a display copy. Withhold the whole legacy v5 fraction conflict. PERIOD is the
        release period, which word_abstention.numeral_rule uses to choose the rule."""
        if i >= len(self.lines):
            raise StaleArtifactError(reason=f"words.json lacks line {i}: add the words again")
        line = self.lines[i]
        if parser == "v7":
            self.lines[i] = _v7_line(i, signs, line, row, period)
            return self.lines[i]
        if parser != "v5" or "1/3(DISZ)" not in signs:
            return line
        copy = deepcopy(line)
        for word in copy["words"]:
            for part in word["parts"]:
                _, value, det, k = part
                if value != "sze3" or det is not False:
                    continue
                if type(k) is not int or not 0 <= k < len(signs):
                    raise StaleArtifactError(reason=f"words.json line {i}: invalid sign index: add the words again")
                if signs[k] == "1/3(DISZ)":
                    self.withheld = ("Words and ATF are omitted because the word reading conflicts with a fraction "
                                     "in the sign draft.")
                    part[1] = "1/3(disz)"
                    self.lines[i] = copy
        return self.lines[i]

    def publish(self, tid: int, edition: EDN.Written, words: list[F.WordRow], atf: list[R.EditionRow]) -> None:
        if self.withheld is None:
            words.extend(self.words)
            atf.append(R.EditionRow(tid=tid, atf=edition.atf, lines=edition.lines, doubtful=edition.doubtful))


def word_rows(key: tuple[int, int], signs: list[str], w: dict[str, Any], *,
              gold_parse: str | None) -> list[F.WordRow]:
    """The words add_words.py recorded for one line (its words cover the line's signs once each, or the line stops)."""
    tid, k = key
    if (problem := EDN.word_index_problem(w["words"], len(signs))) is not None:
        raise StaleArtifactError(reason=f"text {tid} line {k}: {problem}: add the words again")
    try:
        spellings = EDN.public_words(signs, w["words"], gold_parse=gold_parse)
    except ValueError as e:
        raise CheckFailedError(subject=f"text {tid} line {k}", reason=str(e), check="read-back") from None
    return [F.WordRow(tid=tid, line=k, word=j, reading=reading, signs=list(x["k"]))
            for j, (x, reading) in enumerate(zip(w["words"], spellings, strict=True))
            if j not in w.get("omitted_words", ())]


Kind = Literal["year", "month", "commodity"]


def fact_rows(key: tuple[int, int], signs: list[str], sp: list[float],
              literal: frozenset[int]) -> Iterable[F.FactRow]:
    """A quantity crossing an unsupported reading is not an attestation."""
    for kind, (q0, q1), (v0, v1) in FX.facts(signs):
        s0 = q0 if q1 > q0 else v0                  # a month or year fact has no quantity
        if any(s0 <= j < v1 for j in literal):
            continue
        yield F.FactRow(tid=key[0], line=key[1], kind=cast("Kind", kind), quantity=signs[q0:q1], value=signs[v0:v1],
                        start=s0, end=v1, p=round(sum(sp[s0:v1]) / (v1 - s0), 4))
