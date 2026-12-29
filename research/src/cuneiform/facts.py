"""Index facts of one line, from its sign names. Shared by the drafts release (cuneiform.release: its facts file and
the fact precision it quotes, release.measures), so the published facts and the quoted precision use one definition.

  month      ITI-initial line: value = the month name, the rest of the line up to a day (u4 ...) or a year (mu ...)
             written after it on the same line (v3; v2 took the whole rest of the line, v1 the next 3 signs)
  year       MU-initial line:  value = the rest of the line (a formula continued on the next line is cut there).
             An MU line that names no year gives no fact: a delivery (mu-kux / mu-ku4 ..., "brought in"), a
             purpose ("mu X-sze3", for X), mu-didli ("various") or mu a-masz-bi.
  commodity  a numeral run, then any metrological units (they join the quantity), then the item sign;
             a divine determinative (AN) takes the following sign with it. No fact when the numeral is
             followed by a grammatical suffix (-kam ordinal, -ta distributive, -bi) or by nothing.

facts(names) -> [(kind, (q0, q1), (v0, v1))]: half-open index ranges into names for quantity and value
(quantity range empty for month/year)."""
from . import atf as A

VERSION = "line-facts-v3"
ITI, MU, UD = A.sign_name("iti"), "MU", A.sign_name("u4")
# MU lines that name no year (see the docstring): their first sign after MU, their last sign, their opening. The signs
# are named as the gold writes them (atf.token_sign): mu-kux(DU) and mu-du are DU, mu-ku4 KU4~A, mu-didli |ASZ.ASZ|.
# TU is in the set on purpose (IDEAS I-532): ur3-face-01, the reader of the draft corpus (release v0's drafts), was trained on
# targets made before I-109, which named kux(DU) TU, so its MU TU lines are deliveries. The cost under any other
# reader: the year mu tu-ki-in-PA-mi-ig-ri-sza ... ba-an-tuku (14 of the 23 Ur III gold lines that open MU TU; none in
# the val or test150 reads) gives no year fact. Drop TU when no reader of record predates I-109.
NOT_YEAR_FIRST = {A.token_sign(r) for r in ("kux(DU)", "du", "ku4", "didli")} | {"TU"}
NOT_YEAR_LAST = {A.sign_name("sze3")}
NOT_YEAR_OPENING = (A.sign_name("a"), A.sign_name("masz"), A.sign_name("bi"))
# Ur III metrology written after the numeral: sila3, gin2, gur, sar, gan2 (iku), gu2 (talent), ma-na
UNITS = {"SILA3", "DUN3@G", "GUR", "SAR", "GAN2", "GU2"}
SUFFIXES = {"|HI×BAD|", "TA", "BI"}
QTY_JOIN = {"LAL"}                      # 1(u) la2 1(disz): subtraction inside a numeral
DET = "AN"


def is_num(s: str) -> bool:
    """Numerals are written n(UNIT); compound signs like |UD×(U.U.U)| also contain parentheses."""
    return "(" in s and not s.startswith("|")


def names_year(value: list[str]) -> bool:
    """Whether VALUE, the signs after an initial MU, can be a year name (not a delivery, purpose or other MU line)."""
    return (value[0] not in NOT_YEAR_FIRST and value[-1] not in NOT_YEAR_LAST
            and tuple(value[:3]) != NOT_YEAR_OPENING)


def facts(names: list[str]) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    out = []
    n = len(names)
    if n >= 2 and names[0] == ITI:
        end = next((j for j in range(2, n) if names[j] in (UD, MU)), n)
        out.append(("month", (0, 0), (1, end)))
    if n >= 3 and names[0] == MU and names_year(names[1:]):
        out.append(("year", (0, 0), (1, n)))
    i = 0
    while i < n:
        if not is_num(names[i]):
            i += 1
            continue
        q0 = i
        while i < n and (is_num(names[i]) or (names[i] in QTY_JOIN and i + 1 < n and is_num(names[i + 1]))):
            i += 1
        while i < n and (names[i] in UNITS or (names[i] == "MA" and i + 1 < n and names[i + 1] == "NA")):
            i += 2 if names[i] == "MA" else 1
            while i < n and is_num(names[i]):          # 1(disz) gin2 1(u) sze: mixed units
                i += 1
        if i >= n or names[i] in SUFFIXES:
            continue
        v1 = i + 2 if names[i] == DET and i + 1 < n and not is_num(names[i + 1]) else i + 1
        out.append(("commodity", (q0, i), (i, v1)))
        i = v1
    return out
