"""eBL converter v2's dotted numbers (atf.ebl_to_cdli, version "v2"; IDEAS I-549, 2026-12-11; counts over the export:
scripts/studies/i549_converter_v2.py census). v1's atf._EBL_CAP took a capacity only when it was bare digits: one
with a flag or a bracket inside (0.1#?.0, [1.0.0], 8[7.2.3; 1,151 in 468 fragments) or a word glued to it (0.0.2-ta;
114) stayed in eBL notation, and parse() read it as bare numbers split at its dots (0(DISZ) 1(DISZ) 0(DISZ)). v2
converts them as v1 converts a bare one, each flag going to the signs of its place and each bracket to the sign edge
where it stood (a bracket between two digits of one sign, 9[0: the sign damaged, '#', and the bracket at its edge,
as atf._ebl_seg does). A place read x (0.0.x, x.2.3; 507) is one unread x where it stands (an all-x x.x.x stays as
written: three x either way). A dotted number before an area unit (GAN₂, IKU, {GANA₂}; a fraction between allowed)
is an area, bur3.esze3.iku (0.0.1 IKU -> 1(iku) IKU), which v1 wrote as a capacity; the same before the word for
field (A.ŠA₃, a-ša₃) and with brackets inside the unit ([0.1.0 i]ku). One there that is no area (0.3.0 GAN₂: esze3
over 2, iku over 5) stays as written, counted, rather than read as a capacity. A flag on a zero place (7.0.0#?) goes
to the nearest sign; a bracket pair around zero places only ([0.0].1) is dropped. On a line of dotted place
values (place_value_line) a capacity-shaped number is a place value too and stays as written (3 that v1 converted).
A capacity joined by `+` to a count before it ([x x]+6.0.5, x+1.0.0, 38+x.0.4: eBL's n+m numeral, the gur place
partly lost; 197 tokens in 110 fragments, 6 more before an area unit) is converted after the `+`, the head kept as
written whatever it holds ([x x]+6(asz) 5(ban2); a visible head count stays a bare number, 38+x 4(ban2), and a dotted
head such as 48#.0.0+[x.3.2] stays dotted: 32 heads are not x alone, none in a val gold); v1 and v2 before 2026-12-13
left it, and parse() read 6(DISZ) 0(DISZ) 5(DISZ), a zero sign included (I-549, P532782: its translation, 6.0.5 kur)."""
from __future__ import annotations

import re

_EBL_NUM_TOKEN = re.compile(r"(?P<head>(?:\S*?\+)?)"           # a count it is joined to: [x x]+, x+ (kept)
                            r"(?P<core>[\[\]<>#?!*\dx]+\.[\[\]<>#?!*\dx]+\.[\[\]<>#?!*\dx]+)(?P<tail>(?:[-{].*)?)")
_EBL_AREA_UNIT = re.compile(r"^\{?(?:GAN₂|gan₂|GANA₂|IKU|iku|A\.ŠA₃|a-ša₃|a-šag₄)(?!\w)")
_EBL_MARKS = re.compile(r"[\[\]<>#?!*]")
_EBL_FRACTION = re.compile(r"^\d/\d\((?:disz|diš)\)$|^[½⅓⅔⅚¼]$")
_EBL_UNITS = {"capacity": ("u", "asz", "barig", "ban2", 4, 5), "area": ("bur'u", "bur3", "esze3", "iku", 2, 5)}
_EBL_PLACE_CHARS = "0123456789x"


def _ebl_area_next(toks: list[str], i: int, tail: str) -> bool:
    """Whether the dotted number toks[i] (TAIL glued to it) is an area: an area unit or the word for field (GAN₂,
    IKU, A.ŠA₃, a-ša₃; brackets and flags inside it allowed: i]ku) glued to it or next, a fraction (½, 1/2(disz))
    allowed between."""
    if _EBL_AREA_UNIT.match(_EBL_MARKS.sub("", tail)):
        return True
    for tok in toks[i + 1:i + 3]:
        bare = _EBL_MARKS.sub("", tok)
        if _EBL_AREA_UNIT.match(bare):
            return True
        if not _EBL_FRACTION.match(bare):
            return False
    return False


def place_value_line(toks: list[str]) -> bool:
    """Whether a line's tokens TOKS hold a sexagesimal place-value number in eBL's dotted notation: three or more
    places that are no capacity (2.0.55.55.33.20, 25.7.30). On such a line (astronomical and mathematical texts) a
    capacity-shaped 2.1.4 is a place value too, and v2 leaves it as written (v1 converted the bare ones)."""
    for t in toks:
        s = re.sub(r"[\[\]<>#?!*]", "", t)
        if re.fullmatch(r"[0-9]+(\.[0-9]+){2,}", s) and (s.count(".") > 2 or _ebl_place_signs(s, "capacity") is None):
            return True
    return False


def _ebl_place_signs(core: str, kind: str) -> tuple[list[str], list[list[int]]] | None:
    """(the signs of the eBL dotted number CORE as a KIND, each place's sign indexes: the first place's tens then
    units) or None when CORE is no such number: not three places of digits or x, a place out of range, a two-digit
    second or third place (11.00.00, 2.13.20: a place value, as v1 read it), all x, or no sign at all (0.0.0)."""
    tens_u, ones_u, mid_u, last_u, mid_max, last_max = _EBL_UNITS[kind]
    places = ["".join(c for c in p if c in _EBL_PLACE_CHARS) for p in core.split(".")]
    if len(places) != 3 or not all(places) or any("x" in d and d != "x" for d in places) or places.count("x") == 3:
        return None
    mid, last = places[1], places[2]
    if (mid != "x" and len(mid) != 1) or (last != "x" and len(last) > 1 and (kind == "capacity" or last[0] == "0")):
        return None
    if (mid != "x" and int(mid) > mid_max) or (last != "x" and int(last) > last_max):
        return None
    signs: list[str] = []
    owned: list[list[int]] = [[], [], []]

    def add(place: int, sign: str) -> None:
        owned[place].append(len(signs))
        signs.append(sign)

    g = places[0]
    if g == "x":
        add(0, "x")
    else:
        if int(g) >= 10:
            add(0, f"{int(g) // 10}({tens_u})")
        if int(g) % 10:
            add(0, f"{int(g) % 10}({ones_u})")
    for place, (d, unit) in enumerate(((mid, mid_u), (last, last_u)), start=1):
        if d == "x" or int(d):
            add(place, "x" if d == "x" else f"{int(d)}({unit})")
    return (signs, owned) if signs else None


def _ebl_digit_signs(core: str, owned: list[list[int]]) -> list[tuple[str, int | None, str, int]]:
    """CORE's characters in order, each (what, sign, character, place): what "d" (a digit or x; sign: its sign's
    index, None for a zero that writes none), "b" (a bracket) or "f" (a flag). A first place's last digit is its
    units sign (its tens sign when the units are 0: 9[0 is inside one sign); its other digits the tens sign."""
    out: list[tuple[str, int | None, str, int]] = []
    for place, p in enumerate(core.split(".")):
        own, nd, k = owned[place], sum(c in _EBL_PLACE_CHARS for c in p), 0
        for ch in p:
            if ch in _EBL_PLACE_CHARS:
                two = place == 0 and len(own) == 2
                out.append(("d", own[1 if k == nd - 1 else 0] if two else own[0] if own else None, ch, place))
                k += 1
            else:
                out.append(("b" if ch in "[]<>" else "f", None, ch, place))
    return out


def _ebl_bracket_edge(seq: list[tuple[str, int | None, str, int]], i: int) -> tuple[int, str, bool]:
    """Where the bracket seq[i] goes: (the sign, "pre" or "post", whether it stands inside that sign: damaged)."""
    before = [y[1] for y in seq[:i] if y[0] == "d"]
    after = [y[1] for y in seq[i + 1:] if y[0] == "d"]
    prev_d, next_d = (before[-1] if before else None), (after[0] if after else None)
    opening = seq[i][2] in "[<"
    if prev_d is not None and prev_d == next_d:
        return prev_d, "post" if opening else "pre", True
    prev_s = next((s for s in reversed(before) if s is not None), None)
    next_s = next((s for s in after if s is not None), None)
    first, second = (next_s, prev_s) if opening else (prev_s, next_s)
    if first is not None:
        return first, "pre" if opening else "post", False
    if second is None:
        raise ValueError(f"{''.join(y[2] for y in seq)}: a bracket with no sign beside it")
    return second, "post" if opening else "pre", False


def _ebl_empty_brackets(seq: list[tuple[str, int | None, str, int]]) -> set[int]:
    """The indexes in SEQ of the bracket pairs that hold no sign ([0.0].1, 34.[0.0]: only zero places broken): they
    are dropped, as no sign carries them."""
    out: set[int] = set()
    stack: list[tuple[int, bool]] = []      # (an opening bracket's index, whether a sign followed it)
    for i, (what, sign, ch, _place) in enumerate(seq):
        if what == "d" and sign is not None:
            stack = [(j, True) for j, _ in stack]
        elif what == "b" and ch in "[<":
            stack.append((i, False))
        elif what == "b" and stack and seq[stack[-1][0]][2] == {"]": "[", ">": "<"}[ch]:
            j, signed = stack.pop()
            if not signed:
                out |= {i, j}
    return out


def _ebl_flag_signs(owned: list[list[int]], place: int) -> list[int]:
    """The signs a flag of PLACE goes to: the place's own, or for a zero place (7.0.0#?, 0?#.1.0) the nearest sign:
    the last of an earlier place, else the first of a later one (the flag is not dropped: rule 4)."""
    if owned[place]:
        return owned[place]
    earlier = [o for o in owned[:place] if o]
    later = [o for o in owned[place + 1:] if o]
    return [earlier[-1][-1]] if earlier else [later[0][0]]


def _ebl_dotted_number(core: str, kind: str) -> str | None:
    """The C-ATF signs of the eBL dotted number CORE (three places, each digits or x with flags and brackets among
    them) as a KIND ("capacity", gur.barig.ban2, or "area", bur3.esze3.iku), or None (_ebl_place_signs). Flags of a
    place go to each of its signs (of a zero place: _ebl_flag_signs); a bracket goes to the edge of the nearest sign
    (opening: the next sign, closing: the one before), between two digits of one sign it damages the sign ('#') and
    stands at its edge, and a pair around no sign is dropped (_ebl_empty_brackets)."""
    got = _ebl_place_signs(core, kind)
    if got is None:
        return None
    signs, owned = got
    seq = _ebl_digit_signs(core, owned)
    empty = _ebl_empty_brackets(seq)
    pre, post, flags = [""] * len(signs), [""] * len(signs), [""] * len(signs)
    for i, (what, _sign, ch, place) in enumerate(seq):
        if what == "f":
            for s in _ebl_flag_signs(owned, place):
                flags[s] += "" if ch in flags[s] else ch
        elif what == "b" and i not in empty:
            s, side, inside = _ebl_bracket_edge(seq, i)
            if inside and "#" not in flags[s]:
                flags[s] = "#" + flags[s]
            if side == "post":
                post[s] += ch
            else:
                pre[s] = ch + pre[s] if inside else pre[s] + ch
    return " ".join(pre[s] + body + flags[s] + post[s] for s, body in enumerate(signs))


def number_kind(toks: list[str], i: int) -> str | None:
    """What converter v2 takes the token toks[i] of an eBL line for, None when it is no dotted
    number v2 converts: "area" (before an area unit), "area left as written" (before an area unit but no
    bur3.esze3.iku number: 0.3.0 GAN₂, an esze3 place over 2; v2 writes no guess), "place value" (a capacity-shaped number on a line of place
    values: left as written), "joined" (joined by `+` to a count before it: [x]+6.0.5), "x" (a place read x),
    "glued" (a word glued to it), "cap" (a flag or bracket inside), "clean" (bare digits: as v1). For the counts of what v2 changes (scripts/studies/i549_converter_v2.py,
    scripts/data/gold_revision.py)."""
    m = _EBL_NUM_TOKEN.fullmatch(toks[i])
    if not m:
        return None
    core, tail = m.group("core"), m.group("tail")
    if _ebl_area_next(toks, i, tail):
        return "area" if _ebl_dotted_number(core, "area") is not None else "area left as written"
    if _ebl_dotted_number(core, "capacity") is None:
        return None
    kinds = (("place value", place_value_line(toks)), ("joined", bool(m.group("head"))), ("x", "x" in core),
             ("glued", bool(tail)), ("clean", bool(re.fullmatch(r"[\d.]+", core))))
    return next((k for k, holds in kinds if holds), "cap")


def numbers_v2(body: str) -> str:
    """Converter v2's capacities and areas in a line's BODY (whitespace-separated tokens; see the note above)."""
    toks = body.split()
    place_values = place_value_line(toks)
    for i, t in enumerate(toks):
        m = _EBL_NUM_TOKEN.fullmatch(t)
        if not m:
            continue
        core, tail = m.group("core"), m.group("tail")
        if _ebl_area_next(toks, i, tail):
            conv = _ebl_dotted_number(core, "area")     # no area: left as written, never read as a capacity
        else:
            conv = None if place_values else _ebl_dotted_number(core, "capacity")
        if conv is not None:
            toks[i] = m.group("head") + conv + tail
    return " ".join(toks)
