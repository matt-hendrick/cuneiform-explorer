"""The periods: each period's identity and grouping, in one place (IDEAS I-373, owner decision D5 of 2026-12-05).

A period here is what a reader reads and a score is reported for. Each has:
  code      the short key every file and setting uses (ur3, ob, ...; benchmark/current_recipe.json's period keys)
  name      its name for a reader. For the five periods with a reader it is also CDLI's catalogue name (the one
            source: the recipe holds no copy since 2026-12-11)
  dates     its dates as CDLI's catalogue gives them (2026 snapshot), the members' span for a merged period
  cdli      the CDLI catalogue periods whose texts are this period's, as cuneiform.corpus.catalogue writes them (the
            catalogue's "Ur III (ca. 2100-2000 BC)" and "Ur III (ca. 2100-2000 BC) ?" are both "Ur III"); the
            registry's reader_period reads them (registry.coverage.reader_periods: OB's "Early Old Babylonian" is OB's)
  ebl       eBL's script periods whose fragments are this period's (the registry's ebl_period values; reader_period
            reads them for eBL rows and a CDLI record's linked fragments)
  group     the period whose balance group it joins when trained in one model (PERIOD_BALANCE, owner decision D2:
            neighbours share a group, so the five keep their draws); a period with a reader is its own group
  role      measured (it gets its own frozen val and test and is reported) or train-only (trained on, never reported;
            owner decision D1)
  present   in the pipeline now: a recipe period, with its sets, LMs, word pairs and reads. A period that is not
            present is declared only: no pipeline uses it yet (I-373's later steps add it as NA was added)
  status    measured, train-only, or "not yet present"

What belongs to the recipe (models, LMs, decode settings, record sets) stays in the recipe; what a build chooses for a
period (its photo and gold sources in order, its set sizes) stays in its builder. This module holds what a period IS.

The carves take a period's own eBL script only, and a CDLI record linked to a fragment of lb's or ach's script is no
reader's (owner 6a, IDEAS I-541: sealed_sets EBL_SCRIPTS, registry.coverage.SCRIPT_OVER_DATE; the moves of the NB
frozen sets are benchmark/sets/period_moves_v0.json).

Where other code still disagrees with these facts, on purpose (each stated where it is):
  * Ur III's word pairs read no eBL fragment (wordpairs.NO_EBL_PAIRS: a version freeze of the pairs), though eBL
    holds Ur III fragments and an Ur III evaluation gold may be one (sealed_sets.EBL_SCRIPTS; IDEAS I-541 (b))

Pure data and checks of it, importing nothing of the package (any layer may import it). A malformed table stops at
import (rule 4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["measured", "train-only"]
ROLES = ("measured", "train-only")


@dataclass(frozen=True)
class Period:
    code: str
    name: str
    dates: str
    cdli: tuple[str, ...]
    ebl: tuple[str, ...]
    group: str
    role: Role
    present: bool
    why: str                 # the decision or record that put it here

    @property
    def status(self) -> str:
        return self.role if self.present else "not yet present"


_D = "owner 2026-12-05 (I-373 D1-D3)"
_R = "a period with a reader (benchmark/current_recipe.json)"

# the five periods with a reader, in the recipe's order; then the declared ones, in the census's ranked order
PERIODS: dict[str, Period] = {p.code: p for p in (
    Period("ur3", "Ur III", "ca. 2100-2000 BC", ("Ur III",), ("Ur III",), "ur3", "measured", True, _R),
    Period("ob", "Old Babylonian", "ca. 2000-1600 BC", ("Old Babylonian", "Early Old Babylonian"),
           ("Old Babylonian",), "ob", "measured", True,
           f"{_R}; Early OB texts train as OB (I-373 census: 1,191 in its training)"),
    Period("mb", "Middle Babylonian", "ca. 1400-1100 BC", ("Middle Babylonian",), ("Middle Babylonian",), "mb",
           "measured", True, _R),
    Period("nb", "Neo-Babylonian", "ca. 626-539 BC", ("Neo-Babylonian",), ("Neo-Babylonian",), "nb", "measured",
           True, _R),
    Period("na", "Neo-Assyrian", "ca. 911-612 BC", ("Neo-Assyrian",), ("Neo-Assyrian",), "na", "measured", True,
           _R),
    Period("lb", "Late Babylonian", "323 BC - AD 224", ("Hellenistic", "Parthian"),
           ("Late Babylonian", "Hellenistic", "Parthian"), "nb", "measured", False,
           f"{_D}: Hellenistic, eBL's Late Babylonian and Parthian merged; NB's script"),
    Period("oakk", "Old Akkadian", "ca. 2340-2200 BC", ("Old Akkadian",), ("Sargonic",), "ur3", "measured", False,
           _D),
    Period("ed3", "Early Dynastic III", "ca. 2600-2340 BC", ("ED IIIb", "ED IIIa"), ("Presargonic", "Fara"), "ur3",
           "measured", False, f"{_D}: ED IIIb and ED IIIa merged, IIIa reported as a stratum"),
    Period("oa", "Old Assyrian", "ca. 1950-1850 BC", ("Old Assyrian",), ("Old Assyrian",), "ob", "measured", False,
           _D),
    Period("ach", "Achaemenid", "547-331 BC", ("Achaemenid",), ("Persian",), "nb", "measured", False,
           f"{_D}: measured coarsely (75 / 75)"),
    Period("lag2", "Lagash II", "ca. 2200-2100 BC", ("Lagash II",), (), "ur3", "train-only", False,
           f"{_D}: too few tablets for a set (156)"),
    Period("ma", "Middle Assyrian", "ca. 1400-1000 BC", ("Middle Assyrian",), ("Middle Assyrian",), "na",
           "train-only", False, f"{_D}: too few tablets for a set (187)"),
    Period("ebla", "Ebla", "ca. 2350-2250 BC", ("Ebla",), (), "ur3", "train-only", False,
           f"{_D}: train-only unless revisited (10 publications)"),
)}

PRESENT = tuple(c for c, p in PERIODS.items() if p.present)       # the periods with a reader, in the recipe's order


def get(code: str) -> Period:
    """The period of CODE; an unknown code stops."""
    if code not in PERIODS:
        raise KeyError(f"no period {code!r} in cuneiform.periods (known: {', '.join(PERIODS)})")
    return PERIODS[code]


def names(codes: tuple[str, ...] = PRESENT) -> dict[str, str]:
    """{code: name} of CODES (the present periods by default), in their order."""
    return {c: get(c).name for c in codes}


def members(group: str) -> tuple[str, ...]:
    """The codes of the periods in GROUP's balance group, the group's own period first."""
    get(group)
    return tuple(c for c, p in PERIODS.items() if p.group == group)


# Periods whose eBL script outranks a linked CDLI record's catalogue date (owner 6a, 2026-12-07, IDEAS I-541; the
# registry's reader_period applies the same rule: registry.coverage.SCRIPT_OVER_DATE)
SCRIPT_OVER_DATE = ("lb", "ach")


def declared(id_kind: str, period: str | None, linked: str | None) -> tuple[str | None, str | None]:
    """(the code of the period a corpus row is declared to, None) or (None, why it has none), for every period of the
    table, present or not (IDEAS I-541 D6: the new periods' draws and pools, which the registry's reader_period does not
    name). An eBL row: its script period. A CDLI record linked to fragments of one SCRIPT_OVER_DATE period's script
    (and of no other script): that period, whatever its catalogue date (owner 6a). Otherwise its catalogue period, when
    every linked fragment's script is the same period's; a record whose linked scripts name another period disagrees
    and has none (nothing is reassigned by script alone beyond 6a's rule: owner 2026-12-14)."""
    cdli = {s: c for c, p in PERIODS.items() for s in p.cdli}
    ebl = {s: c for c, p in PERIODS.items() for s in p.ebl}
    later = {s: c for c in SCRIPT_OVER_DATE for s in PERIODS[c].ebl}
    p = (period or "").strip()
    links = {s.strip() for s in (linked or "").split(";") if s.strip()}
    if id_kind == "ebl":
        return (ebl[p], None) if p in ebl else (None, f"eBL script {p or 'none'} is no period's")
    late = {later[s] for s in links if s in later}
    if late:
        code = next(iter(late))
        if len(late) == 1 and links <= set(PERIODS[code].ebl):
            return code, None
        return None, f"period evidence disagrees (catalogue {p or 'none'}, eBL scripts {'; '.join(sorted(links))})"
    code = cdli.get(p)
    if code is None:
        return None, f"catalogue period {p or 'none'} is no period's"
    if links and not links <= set(PERIODS[code].ebl):
        return None, f"period evidence disagrees (catalogue {p}, eBL scripts {'; '.join(sorted(links))})"
    return code, None


def problems(table: dict[str, Period] = PERIODS) -> list[str]:
    """Every way TABLE is malformed (empty: well formed): keys, roles, groups and the corpus strings each period owns."""
    out = []
    for c, p in table.items():
        if c != p.code:
            out.append(f"{c}: keyed {c!r}, code {p.code!r}")
        if p.role not in ROLES:
            out.append(f"{c}: role {p.role!r} (one of {ROLES})")
        g = table.get(p.group)
        if g is None or g.group != g.code or not g.present:
            out.append(f"{c}: group {p.group!r} is not a present period that is its own group")
        if not p.cdli:
            out.append(f"{c}: no CDLI period")
    for kind in ("cdli", "ebl"):
        seen: dict[str, str] = {}
        for c, p in table.items():
            for s in getattr(p, kind):
                if s in seen:
                    out.append(f"{kind} period {s!r} is both {seen[s]}'s and {c}'s")
                seen[s] = c
    return out


if _bad := problems():
    raise ValueError("cuneiform.periods: " + "; ".join(_bad))
