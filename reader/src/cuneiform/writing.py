"""Writing a sign class or a value as ATF that the tokenizer reads back as the same sign (IDEAS I-532): one rule for
every writer of signs and values (the readers' predicted lines, the word layer of I-535, the ATF editions of I-239), so nothing we write turns into another sign when it is read again.

  class_token(name)        a reader's class as a token of a predicted line: a numeral in lower case as C-ATF writes
                           it (1(DISZ) -> 1(disz)), everything else as named; eBL's subscript x as C-ATF's x
                           (KUₓ(DU) -> KUx(DU), read back as DU: lower-cased, the qualifier was lost and the class
                           became the pseudo-sign KUX(DU)). A compound stays as the class names it (|GA2×AN|): the
                           predicted lines are the reader's own record, and the pseudo-label builders match their
                           tokens with the gold's class names
  catf_sign(name)          a class as ATF for people and their tools (the editions, the release's words) writes it: C-ATF in ASCII, a compound's 'times' as x, whether
                           the class spells it as OSL does (|GA2×AN| -> |GA2xAN|) or in capitals as the classes before
                           I-198 (|LAGABXU| -> |LAGABxU|: Oracc reads LAGABXU as LAGABₓU, an unknown compound); the
                           same class read back (cuneiform.atf reads x between a compound's parts as 'times')
  written_value(v, sign)   a value as written for SIGN: the bare value when it names SIGN, else the value with its sign
                           as C-ATF writes an x-value, kux(DU) (a bare kux is TU, OSL's pick; ansze is KISZ, the
                           index's variant form, while the class is ANSZE); a compound, as the value or as SIGN, as
                           catf_sign writes it (szaganx(|GA2xAN|))"""
from __future__ import annotations

import re

from . import atf as A

NUMERAL = re.compile(r"^[\dnN/]+\(")


def class_token(name: str) -> str:
    """A reader's class NAME as the token a predicted line writes for it (the module doc)."""
    if name.startswith("|"):
        return name
    name = name.replace("ₓ", "x")
    return name.lower() if NUMERAL.match(name) else name


def catf_sign(name: str) -> str:
    """A reader's class NAME as ATF for people writes it: class_token's, a compound's 'times' as x (the module doc):
    OSL's × and the upper case X that cuneiform.atf reads as 'times' (atf.TIMES_UPPER), in that order, so the X₂
    after OSL's × stays a sign (|URU×X2| -> |URUxX2|)."""
    if name.startswith("|"):
        return A.TIMES_UPPER.sub("x", name).replace("×", "x")
    return class_token(name)


def written_value(value: str, sign: str) -> str:
    """VALUE written so that it reads back as SIGN (the module doc): the bare value when it does, else value(SIGN), else
    SIGN itself (a class name always reads back as itself); a compound, as the value or as SIGN, as catf_sign writes
    it."""
    if value.startswith("|"):
        value = catf_sign(value)
    if A.token_sign(value) == sign:
        return value
    q = f"{value}({catf_sign(sign)})"
    return q if A.token_sign(q) == sign else catf_sign(sign)


def strict_written_value(value: str, sign: str, *, gold_parse: str) -> str:
    """Spell one value for an explicit parser, preserving both the reading and the sign (I-710).

    A numeral may already name its component sign, e.g. 1/2(disz) for MASZ in v7. Conversely, an
    ordinary reading may need qualification. Never substitute the sign name for a lost reading.
    """
    options = A.gold_parse_options(gold_parse)
    bare = catf_sign(value) if value.startswith("|") else value
    for token in (bare, f"{bare}({catf_sign(sign)})"):
        lines = A.parse("1. " + token, **options).lines
        if len(lines) == 1 and lines[0].raw == token and lines[0].tokens == [A.Sign(value, sign)]:
            return token
    raise ValueError(f"{gold_parse}: cannot write reading {value!r} for sign {sign!r} exactly")
