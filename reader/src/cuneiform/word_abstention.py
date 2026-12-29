"""Display-only v7 word abstention (I-710). Never use the result as model output or training data.

The feature flag NUMERAL_WORDS (I-710) turns on an opt-in candidate rule. The flag is off by default, so the display
stays the same. The rule also withholds words that read a v7 numeral sign as a syllable: min for MIN, disz for DISZ,
u for U. Those words pass read-back, so the quantity is lost without a '?'.
NUMERAL_RULES sets the rule for each version and period:
- Ur III and MB: withhold a word with a non-determinative part on a numeral sign whose value is not a numeral.
- OB: also withhold a determinative on such a sign, which is how the invented {disz}X names arise.
- Other periods keep their words. In NA and NB, ana, disz and u are often correct, and there the rule hides more
  correct words than wrong ones.
v1 is the rule chosen on the selection reads. v2, which the independent confirmation tests, is v1 with exemptions
(exempt) for readings that are likely correct:
- ina on ASZ and ana on DISZ (prepositions written with those signs);
- ki-min "ditto": a word whose parts are ki, min, with any determinatives only before them ({disz}ki-min);
- the -kam ordinals: a word of two or more parts whose last part is kam and whose other parts are all
  non-determinative parts on numeral signs (disz-kam, min-kam, esz5-kam).
notebook/reports/word_quality_v1_audit.md ("Candidate display rules") records the choice and its validation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

from . import atf, edition, writing
from .settings import feature_flags as FF

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class NumeralRule:
    """determinatives: a determinative on a numeral sign is withheld too (OB); exempt: the likely correct readings
    (EXEMPT_PARTS, ki-min, the -kam ordinals) are kept (v2)."""
    determinatives: bool = False
    exempt: bool = False


NUMERAL_FLAG = "NUMERAL_WORDS"
# Each version of the candidate maps a period to its rule. A period it does not name keeps its words.
NUMERAL_RULES: dict[str, dict[str, NumeralRule]] = {
    "v1": {"ur3": NumeralRule(), "ob": NumeralRule(determinatives=True), "mb": NumeralRule()},
    "v2": {"ur3": NumeralRule(exempt=True), "ob": NumeralRule(determinatives=True, exempt=True),
           "mb": NumeralRule(exempt=True)}}
EXEMPT_PARTS = frozenset({("ASZ", "ina"), ("DISZ", "ana")})     # (sign, value) kept under exempt
DITTO = ("ki", "min")
ORDINAL = "kam"
# The v7 sign names that gold reads as numerals with no count in the name. Any name with a count, such as 4(DISZ),
# is a numeral sign too.
NUMERAL_SIGNS = frozenset({"DISZ", "MIN", "U", "|U.U|", "|U.U.U|", "ASZ", "MASZ", "ILIMMU", "NIGIDAMIN", "SZUSZANA",
                           "SZANABI", "NIGIDAESZ", "DISZ@T", "ASZ@Z", "KINGUSILI", "U@G", "ASZ@T"})
_COUNTED = re.compile(r"^[\d/]+\(")
_NUMERAL_VALUE = re.compile(r"^[\dn/]+\(")       # a numeral reading: 5(disz), 1/2(disz), n(asz)


class NumeralDisplayError(ValueError):
    """NUMERAL_WORDS cannot be applied: the read's period is unknown, or a withheld numeral sign cannot be written
    literally. Callers that skip a line whose word record fails read-back must not skip this error: it stops."""


def numeral_version() -> str | None:
    """The NUMERAL_WORDS version in force, or None when the flag is off. No output records it yet: the candidate is
    for local evaluation, and its stamp is added when it is adopted (I-710)."""
    version = FF.get(NUMERAL_FLAG)
    return None if version is None else str(version)


def numeral_rule(period: str | None) -> NumeralRule | None:
    """The rule that NUMERAL_WORDS sets for PERIOD's display. None means the flag is off or the period keeps its
    words. With the flag on, a missing period stops, because the rule cannot be chosen without it."""
    version = numeral_version()
    if version is None:
        return None
    if period is None or period == "":
        raise NumeralDisplayError(f"{NUMERAL_FLAG}={version} needs the read's period")
    return NUMERAL_RULES[version].get(period)


def _numeral_sign(sign: str) -> bool:
    return sign in NUMERAL_SIGNS or _COUNTED.match(sign) is not None


def _numeral_reading(sign: str, value: str, rule: NumeralRule, *, det: bool) -> bool:
    """Whether RULE withholds this part: a numeral sign read as something other than a numeral, or, with
    determinatives, read as a determinative. With exempt, ina on ASZ and ana on DISZ are kept."""
    if not _numeral_sign(sign):
        return False
    if det:
        return rule.determinatives
    if rule.exempt and (sign, value) in EXEMPT_PARTS:
        return False
    return _NUMERAL_VALUE.match(value.lower()) is None


def exempt_word(signs: Sequence[str], parts: Sequence[Sequence[Any]]) -> bool:
    """Whether a word is ki-min "ditto" or a -kam ordinal (the module doc), which v2 keeps whole."""
    lead = next((j for j, part in enumerate(parts) if not part[2]), len(parts))    # determinatives before it
    if [part[1] for part in parts[lead:]] == list(DITTO) and not any(part[2] for part in parts[lead:]):
        return True
    return bool(len(parts) >= 2 and not parts[-1][2] and parts[-1][1] == ORDINAL
            and all(not det and _numeral_sign(signs[k]) for _sep, _value, det, k in parts[:-1]))


@dataclass(frozen=True)
class DisplayWords:
    """Withhold whole words from lexical search. Mark only the affected signs in the edition."""
    words: list[dict[str, Any]]
    withheld_words: frozenset[int]
    withheld_signs: frozenset[int]


def _literal(sign: str, value: str) -> str:
    """A single verified class spelling. Never expand a glyph into a guessed number or unit."""
    # Reject markup, damaged input and fragments. A legacy numeral may split into several
    # signs under v7, but it is still one well-formed label in the raw word model.
    # A legacy label can carry ATF sign modifiers (see atf.DETACHED_MODIFIER).
    # They belong to the discarded reading, never to the replacement sign.
    syllable = r"(?:[stST],|[a-zA-Z'])+[0-9]*(?:@(?:[cdfghklnrstvz]|90|180|270))*"
    numeral = r"(?:[1-9][0-9]*(?:/[1-9][0-9]*)?|n)\([a-zA-Z][a-zA-Z0-9]*(?:@[a-zA-Z0-9]+)?\)"
    if not (re.fullmatch(syllable, value) or re.fullmatch(numeral, value)):
        raise ValueError(f"cannot abstain on malformed reading {value!r}")
    return _sign_literal(sign)


def _sign_literal(sign: str) -> str:
    """SIGN written as itself under v7 (its class spelling), which reimports as the same sign."""
    token = writing.catf_sign(sign)
    rows = atf.parse("1. " + token, **atf.gold_parse_options("v7")).lines
    if token.isascii() and len(rows) == 1 and rows[0].raw == token and len(rows[0].tokens) == 1:
        t = rows[0].tokens[0]
        if isinstance(t, atf.Sign) and t == atf.Sign(t.reading, sign):
            return t.reading
    raise ValueError(f"cannot preserve sign {sign!r} literally under v7")


def _copy_words(words: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    copies = []
    for i, word in enumerate(words):
        parts = []
        for sep, value, det, k in word["parts"]:
            if (type(k) is not int or type(det) is not bool or sep not in ("", "-")
                    or not isinstance(value, str) or not value.strip(",") or any(c.isspace() for c in value)):
                raise ValueError(f"invalid part in word {i}")
            parts.append([sep, value, det, k])
        if any(type(k) is not int for k in word["k"]):
            raise ValueError(f"invalid sign index in word {i}")
        copies.append({**deepcopy(word), "parts": parts})
    if (problem := edition.word_index_problem(copies, n)) is not None:
        raise ValueError(problem)
    return copies


def _withhold_numerals(signs: Sequence[str], copies: list[dict[str, Any]], rule: NumeralRule, omitted: set[int],
                       flagged: set[int]) -> bool:
    """Withhold each word RULE names; its numeral sign is written literally and marked '?'. A word read-back already
    withheld gets its numeral signs marked too. Return True if any part changed."""
    changed = False
    for i, word in enumerate(copies):
        if rule.exempt and exempt_word(signs, word["parts"]):
            continue
        for part in word["parts"]:
            _, value, det, k = part
            if _numeral_reading(signs[k], value, rule, det=det):
                if k in flagged:            # read-back already wrote this sign literally and marked it
                    omitted.add(i)
                    continue
                try:                        # the value passed read-back: only the sign must be writable
                    part[1] = _sign_literal(signs[k])
                except ValueError as exc:
                    raise NumeralDisplayError(f"{NUMERAL_FLAG}: {exc}") from exc
                omitted.add(i)
                flagged.add(k)
                changed = True
    return changed


def abstain_v7(signs: Sequence[str], words: Sequence[dict[str, Any]],
               numeral: NumeralRule | None = None) -> DisplayWords:
    """Keep original word and sign offsets. Only incompatible individual readings may be replaced.

    Require exact reimport of the complete display line, including determinatives and word boundaries.
    Return unmarked spellings in w. The caller supplies the doubt flags from withheld_signs.
    NUMERAL (from numeral_rule) also withholds the numeral-sign words it names. None keeps the current display.
    """
    try:
        copies = _copy_words(words, len(signs))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid word record: {exc}") from exc
    omitted: set[int] = set()
    flagged: set[int] = set()
    if signs:
        try:
            texts = edition.public_words(signs, copies, gold_parse="v7")
        except ValueError:
            for i, word in enumerate(copies):
                for part in word["parts"]:
                    _, value, det, k = part
                    single = {"k": [0], "parts": [["", value, det, 0]]}
                    try:
                        edition.public_words([signs[k]], [single], gold_parse="v7")
                    except ValueError:
                        part[1] = _literal(signs[k], value)
                        omitted.add(i)
                        flagged.add(k)
            texts = edition.public_words(signs, copies, gold_parse="v7")
        if numeral is not None and _withhold_numerals(signs, copies, numeral, omitted, flagged):
            texts = edition.public_words(signs, copies, gold_parse="v7")
        for word, text in zip(copies, texts, strict=True):
            word["w"] = text
    return DisplayWords(copies, frozenset(omitted), frozenset(flagged))


def display_line(signs: list[str], line: dict[str, Any], row: dict[str, Any],
                 period: str | None = None) -> dict[str, Any]:
    """A temporary edition input. Keep raw predictions separate from sign-only spellings. PERIOD is the read's period,
    which numeral_rule uses to choose the rule. It is needed only when NUMERAL_WORDS is set."""
    if any(key in line and line[key] != row.get(key) for key in ("surface", "column", "label")):
        raise ValueError("word positions do not match the predicted line")
    view = abstain_v7(signs, line["words"], numeral_rule(period))
    return {**line, "words": view.words, "literal_slots": view.withheld_signs,
            "omitted_words": view.withheld_words}


def display_tablet(pred: dict[str, Any], lines: list[dict[str, Any]], period: str | None = None
                  ) -> list[dict[str, Any]]:
    return [display_line(edition.line_signs(row["atf"], gold_parse="v7"), line, row, period)
            for row, line in zip(pred["lines"], lines, strict=True)]
