"""atf.tokenize's gold parse options (atf.GOLD_PARSES names which versions hold which), gold parse v5's numeral split
(IDEAS I-509), v6's place-value numbers (IDEAS I-541, owner D4) and v7's numeral design (IDEAS I-541 with I-549 and
I-551; notebook/findings/records/2026-12-13_i541-numeral-design.md). Kept apart from atf so the tokenizer's options are
one signature: options() holds them with their defaults, which are the options of the current gold parse,
atf.GOLD_PARSE (tests/scoring/test_gold_parse.py checks they agree). Nothing here reads the sign list: v7's names
(numerals by their glyph, readings by the OSL sign entry that lists them) are atf.sign_name's (with cuneiform.oslentries)."""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

_TENS = re.compile(r"^(\d+)\(disz\)$")
NUMERAL = re.compile(r"^[\dn/]+\(")          # a numeral reading: a count and its unit, 5(disz), 1/2(disz), n(asz)
# Gold parse v7's rules, in the order the record lists them (each one a part of the one option numeral_v7; the record
# counts what each changes by turning them on one at a time, with_rules):
#   sixty  a count of 60-3599 disz (eBL's bare 150) is its two sexagesimal places, as v6 reads 2,30;
#   unit   a count written with the unit PI or GUR (2(pi), 5(gur)) is the count's numeral and the unit's own sign: the
#          first-millennium notation, a count of vertical wedges followed by the sign PI or GUR;
#   glyph  a numeral is named by the glyph OSL's index gives its reading (atf.sign_name: 1(disz), 1(barig) and disz are
#          DISZ; 2(u) and man are |U.U|);
#   entry  a reading OSL's index sends to a sign that does not list it is named by the sign entry that does (hi is HI,
#          not DIN; ku4 is KU4; amar is AMAR: oslentries.entry_names);
#   emend  a bare emendation X! (no written sign in parentheses) names no written sign: it is read as x, out of the
#          sign score and the targets, as an unreadable sign is.
V7_RULES = ("sixty", "unit", "glyph", "entry", "emend")
_RULES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("v7_rules",
                                                                     default=frozenset(V7_RULES))
# I-602 (notebook/reports/I-602_numerals.md). Only explicit PI/GUR split. BARIG and BAN2 count
# graphemes even in first-millennium texts. Expanding them can duplicate a separately written *PI.
UNIT_AFTER_COUNT = ("pi", "gur")
_UNIT = re.compile(r"^(\d+)\((" + "|".join(UNIT_AFTER_COUNT) + r")\)$")


def rule_on(name: str) -> bool:
    """Whether v7 rule NAME is on (all are, except inside with_rules)."""
    if name not in V7_RULES:
        raise ValueError(f"v7 rule {name!r}: not one of {V7_RULES}")
    return name in _RULES.get()


def active_rules() -> frozenset[str]:
    """The v7 rules on now (all, except inside with_rules): part of a cached parse's key (runs.parsed_gold)."""
    return _RULES.get()


@contextlib.contextmanager
def with_rules(names: Iterable[str]) -> Generator[None]:
    """Gold parse v7 with only the rules NAMES on, for a study that counts what each rule changes (the record's
    census); nothing else turns a rule off: numeral_v7 is the one option."""
    names = frozenset(names)
    if names - set(V7_RULES):
        raise ValueError(f"v7 rules {sorted(names - set(V7_RULES))}: not among {V7_RULES}")
    token = _RULES.set(names)
    try:
        yield
    finally:
        _RULES.reset(token)


# a sexagesimal place-value number as tokenize reads it (lower case, flags gone): places of digits or x joined by commas
# (1,40; x,50; 12,20; 1,0,20); a bracket inside one splits it into pieces with a comma at their edge ("[1],40#": the
# bare 1 and ",40"), each still a place-value piece. A reading of letters (s,e, t,a: ASCII ṣ and ṭ) never is one
PLACE_VALUE = re.compile(r"^,?(?:\d+|x)(?:,(?:\d+|x))*,?$")


# tokenize's options with their defaults, the current gold parse's (options())
DEFAULTS = {"punct_v2": True, "notation_v3": True, "modifier_v4": True, "numeral_v5": True, "numeral_v6": False,
            "numeral_v7": False}


def options(**chosen: bool) -> dict[str, bool]:
    """tokenize's options, each defaulting to the current gold parse's (an unknown option stops: TypeError).
    punct_v2 (v2): PUNCT_V2's punctuation is no sign. notation_v3 (v3; IDEAS I-270): alternatives, bracket debris and
    lower-case corrections as tokenize says. modifier_v4 (v4; IDEAS I-400): a modifier after a determinative's brace
    is the determinative's. numeral_v5 (v5, the default since 2026-12-06; IDEAS I-509, I-524): a count of 10-59
    disz is its tens and units (split_tens). numeral_v6 (v6; IDEAS I-541, owner D4; not the default yet): a
    sexagesimal place-value number is its places' numeral signs (split_place_value). numeral_v7 (v7; IDEAS I-541's
    single numeral design; not the default yet, needs numeral_v6): V7_RULES."""
    unknown = set(chosen) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"tokenize options {sorted(unknown)}: not among {list(DEFAULTS)}")
    return {**DEFAULTS, **chosen}


def split_value(v: str) -> list[str]:
    """split_tens on a reading V alone: a count of 10-59 with the unit disz as its tens and units (35(disz) ->
    [3(u), 5(disz)], 30(disz) -> [3(u)]), any other reading [V]. For readings held outside a Sign (a words.json part,
    ser.pred_chars)."""
    m = _TENS.match(v)
    n = int(m.group(1)) if m else 0
    if not 10 <= n <= 59:
        return [v]
    return [f"{n // 10}(u)"] + ([f"{n % 10}(disz)"] if n % 10 else [])


def split_tens(s: Any) -> list[Any]:
    """Gold parse v5 (IDEAS I-509): the sign S (an atf.Sign) when it is a count of 10-59 with the unit disz, as its
    tens and units, each with S's status, determinative flag and confidence: 35(disz) -> 3(u) 5(disz), 30(disz) ->
    3(u). eBL writes a bare `35` (one sign 35(DISZ), which has no OGSL glyph), CDLI `3(u) 5(disz)`, the two signs on
    the clay. Any other sign is [S]. Counts of 60 and more stay one sign: their notation depends on the period
    (1(gesz2), 1(disz) for 60, me for 100). The names are the numerals' own (3(U), 5(DISZ)), as atf.sign_name names
    numbers; an unnamed sign (tokenize named=False) keeps its readings as names."""
    parts = split_value(s.reading)
    if len(parts) == 1 and parts[0] == s.reading:
        return [s]
    named = s.sign != s.reading
    return [dataclasses.replace(s, reading=r, sign=r.upper() if named else r) for r in parts]


def place_values(v: str) -> list[str] | None:
    """Gold parse v6 (IDEAS I-541, owner D4) on a reading V alone: a place-value number (PLACE_VALUE, a comma in it)
    as its places' numeral readings in order, None when V is no such number. A place n of 1-59 is n(disz) read by
    split_value (its tens and units: 1,40 -> [1(disz), 4(u)]; 12,20 -> [1(u), 2(disz), 2(u)]); a place 0 writes no
    sign (0,45 -> [4(u), 5(disz)]); an x place is one x. A place above 59 is no sexagesimal place, so V is no such
    number (None: read as written, as v5 reads it). A whole number of zeros (0,0; I-541's review) writes no place, so
    it is no such number either: it stays the one sign v5 reads, never vanishing (a piece of a bracketed number, ",0"
    of "[1],0", is a place of a number written elsewhere and writes none). For readings held outside a Sign (a
    words.json part, ser.pred_chars)."""
    if "," not in v or not PLACE_VALUE.match(v):
        return None
    places = [p for p in v.split(",") if p]
    whole = not (v.startswith(",") or v.endswith(","))
    if any(p != "x" and int(p) > 59 for p in places) or (whole and all(p != "x" and not int(p) for p in places)):
        return None
    return _places(places)


def _places(places: list[str]) -> list[str]:
    """The numeral readings of sexagesimal PLACES (digits or x), in order: n of 1-59 as split_value reads n(disz), 0
    no sign, x one x."""
    out: list[str] = []
    for p in places:
        if p == "x":
            out.append("x")
        elif int(p):
            out += split_value(f"{int(p)}(disz)")
    return out


def sixty_values(v: str) -> list[str] | None:
    """Gold parse v7 rule sixty on a reading V alone: a count of 60-3599 with the unit disz (eBL's bare `150`, read
    150(disz); one sign with no OSL glyph through v6) as its two sexagesimal places' readings, as v6 reads the same
    number written 2,30: 150(disz) -> [2(disz), 3(u)], 60(disz) -> [1(disz)], 75(disz) -> [1(disz), 1(u), 5(disz)].
    An explicit 1(gesz2) keeps its own OSL sign, as do modified wedges (disz@t).
    None for any other reading. 3600 and more stay one sign: 1,0,0 is the sign SZAR2, not a vertical wedge."""
    m = _TENS.match(v)
    n = int(m.group(1)) if m else 0
    if not 60 <= n <= 3599:
        return None
    return _places([str(n // 60), str(n % 60)])


def unit_values(v: str) -> list[str] | None:
    """Gold parse v7 rule unit on a reading V alone: a count written with a unit of UNIT_AFTER_COUNT (2(pi), 5(gur))
    as the count's numeral and the unit's sign, the two things written: [2(disz), pi]. None for any other reading."""
    m = _UNIT.match(v)
    return None if m is None else [f"{m.group(1)}(disz)", m.group(2)]


def split_place_value(s: Any, named: bool) -> list[Any]:
    """Gold parse v6 (IDEAS I-541, owner D4): the sign S (an atf.Sign) when its reading is a sexagesimal place-value
    number, as its places' numeral signs (place_values), each with S's status (its brackets and flags), determinative
    flag, confidence and word (the number stays one word). An x place is an unreadable X (restored where S is
    restored), as tokenize reads an x. NAMED: whether tokenize names signs (a numeral's name is its reading in upper
    case, as split_tens names them). Any other sign is [S]."""
    parts = place_values(s.reading)
    if parts is None:
        return [s]
    return [dataclasses.replace(s, reading="x", sign="X", status="restored" if s.status == "restored" else "unread")
            if r == "x" else dataclasses.replace(s, reading=r, sign=r.upper() if named else r) for r in parts]


def numeral_names(name: str) -> list[str]:
    """A sign NAME (upper case, as a face target, a frozen set's gold_signs or a sign LM holds it) in v6's numeral
    spelling, whatever parse it was written under (v7's glyph and entry names are not applied: the relabel's, I-541's
    design record section 5): a place-value number as its places' numerals (place_values: 7,30 -> 7(DISZ) 3(U)), a
    count of 10-59 disz as its tens and units (split_value: 35(DISZ) -> 3(U) 5(DISZ)); any other name [NAME]. For comparisons of sign sequences built under different parses (I-541's review:
    formulafree's spelling, the sealed guard's grams): both sides through this compare like with like."""
    if "," not in name and "(" not in name:     # most names: no number to respell
        return [name]
    low = name.lower()
    pv = place_values(low)
    parts = pv if pv is not None else split_value(low)
    return [name] if parts == [low] else [p.upper() for p in parts]


def _split_by(s: Any, named: bool, parts: list[str] | None) -> list[Any]:
    """S as the readings PARTS (None: [S]), each with S's status, determinative flag, confidence and word."""
    if parts is None:
        return [s]
    return [dataclasses.replace(s, reading=r, sign=r.upper() if named else r) for r in parts]


def split_numerals(s: Any, o: dict[str, bool], v7_name: Callable[[str], str]) -> list[Any]:
    """The sign S (an atf.Sign) as tokenize writes it under its options O (options(), with "named"): v7's count and
    unit sign (rule unit, unit_values) first, then v6's place values (split_place_value), v7's counts of 60-3599 as
    places (rule sixty, sixty_values), and v5's tens and units (split_tens) of each piece; each piece keeps S's word.
    The pieces are named by their readings in upper case; under v7 a numeral piece, and a unit split off its count,
    by V7_NAME (atf.sign_name under v7: rule glyph names a numeral by its OSL glyph)."""
    named, v7 = o["named"], o["numeral_v7"]
    pieces = [s]
    if v7 and rule_on("unit"):
        pieces = [y for x in pieces for y in _split_by(x, named, unit_values(x.reading))]
    if o["numeral_v6"]:
        pieces = [y for x in pieces for y in split_place_value(x, named)]
    if v7 and rule_on("sixty"):
        pieces = [y for x in pieces for y in _split_by(x, named, sixty_values(x.reading))]
    pieces = [y for x in pieces for y in (split_tens(x) if o["numeral_v5"] else [x])]
    if not (named and v7):
        return pieces
    return [dataclasses.replace(p, sign=v7_name(p.reading))
            if NUMERAL.match(p.reading) or (len(pieces) > 1 and p.reading != "x") else p for p in pieces]
