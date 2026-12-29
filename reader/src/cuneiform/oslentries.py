"""Gold parse v7's sign names from the OSL sign list (IDEAS I-541's numeral design with I-551; tokenoptions.V7_RULES):
the sign entry that lists a value (rule entry) and the glyph of a numeral (rule glyph). atf.sign_name names signs with
them under v7 only; every earlier parse names signs by OSL's index alone.

Both read the list under the REF directory they are given (atf.REF), cached per directory, so a switch of atf.REF
(rootswitch, the registry's workers) reads the new list; the list missing stops (rule 4)."""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

_NUMERAL = re.compile(r"^([\dn/]+)\((.*)\)$")
_INDEX_MARKS = re.compile(r"[ₓ⁺⁻?]")      # the index's own marks (unknown index, variants, doubt): no reading's
# Numerals rule glyph left with their own name, the index holding no glyph for them (5(barig), n(disz)), by reading: a
# census reports them, so a spelling slip that empties the rule shows (as atf.NAMED_AFTER_ITSELF for other readings)
NUMERAL_UNINDEXED: Counter[str] = Counter()


@lru_cache(maxsize=4)
def _sign_list(ref: Path) -> dict[str, Any]:
    p = Path(ref) / "ogsl" / "ogsl" / "ogsl-sl.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the OSL sign list is needed to name signs (see README, data setup)")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def entry_names(ref: Path) -> dict[str, str]:
    """{OSL value: the sign entry that lists it} for the values OSL's index sends to a sign that does not list the
    value among its own: hi -> HI (the index: DIN), ku4 -> KU4 (KU4~a), amar -> AMAR (|AMAR×PAP|), anše -> ANŠE (KIŠ),
    lil2 -> KID (E₂), he2 -> GAN, maš -> MAŠ (MAŠ@t); 96 values in the 2026 list, read from the list itself. The
    holder is the one sign whose main values list the value; of two or more, the one the index's sign is a form of
    (šuhub), else none (the index's sign stays). Values with the index's own marks are left out."""
    d = _sign_list(ref)
    main: dict[str, set[str]] = {str(k): set(v.get("values", [])) for k, v in d["signs"].items()}
    form_of: dict[str, str] = {sub: k for k, v in d["signs"].items()
                               for sub, sv in v.items() if isinstance(sv, dict) and "values" in sv}
    holders: dict[str, set[str]] = {}
    for k, vs in main.items():
        for x in vs:
            holders.setdefault(x, set()).add(k)
    out: dict[str, str] = {}
    for val, tgt in d["index"].items():
        if _INDEX_MARKS.search(val) or val in main.get(tgt, set()):
            continue
        hs = holders.get(val, set()) - {tgt}
        pick = sorted(hs) if len(hs) == 1 else [form_of[tgt]] if form_of.get(tgt) in hs else []
        if pick:
            out[str(val)] = str(pick[0])
    return out


def numeral_glyph(reading: str, to_osl: Callable[[str], str], ref: Path) -> str | None:
    """The OSL sign OSL's index gives the numeral READING (a count and its unit in ASCII, 1(disz), 2(barig); TO_OSL
    spells the unit as OSL's keys do, atf.ascii_to_osl): 1(disz) and 1(barig) DIŠ, 2(disz) MIN, 2(u) |U.U|, 2(barig)
    NIGIDAMIN, 1/2(disz) MAŠ; None for a numeral the index does not hold (5(barig), n(disz)), which keeps its own
    name, and for a reading that is no numeral."""
    m = _NUMERAL.match(reading)
    v = _sign_list(ref)["index"].get(f"{m.group(1)}({to_osl(m.group(2).lower())})") if m else None
    if not v:
        NUMERAL_UNINDEXED[reading] += 1
    return str(v) if v else None
