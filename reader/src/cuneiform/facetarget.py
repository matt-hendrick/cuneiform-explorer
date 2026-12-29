"""The training target of a face, column or band (scripts/data/build_face_dataset.py): its visible signs with "<nl>"
between gold lines.

UNREAD ("<x>"): IDEAS I-537's retired experiment (UNREAD_TARGET, F-0205: nothing adopted; the flag and its read-time
fold removed, notebook/REMOVED.md) built two sets whose targets hold an unread x as that class, data/faces_nb3_unread
and data/faces_nb3_cdlip_unread (drops.json "unread_target"). They stay on disk; the readers that scan every set (the
registry's face rows, the sealed-set guards) read them through signs_only, and training on them stops
(face_ctc.train_vocab)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cuneiform import atf as A

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

NL = "<nl>"                   # face_ctc.NL (this module stays free of torch: the guards import it)
UNREAD = "<x>"                # the retired I-537 class in two experiment sets' targets (the docstring)


def signs_only(seq: Sequence[str]) -> list[str]:
    """A target's tokens less UNREAD: what the guards that match texts (sealedsets, build_guard_tables) and the
    registry's sign counts read as its signs (an unread x was never a sign of the text)."""
    return [s for s in seq if s != UNREAD]


def is_target(z: object) -> bool:
    """A sign the face target names: visible (ok or damaged) and read."""
    return isinstance(z, A.Sign) and z.visible and z.reading != "x"


# ---- the gold parse of a set's targets (I-541's review, point 4) ---------------------------------------------------------
# A set's targets are read under the gold parse its build recorded (drops.json "gold_parse"; a set without the field was
# built under v1 or older: read as v0, which holds no numeral option either). A trainer reads them as they are, so a
# set older than the scorer's parse (atf.GOLD_PARSE) teaches classes the scorer reads otherwise. Of the parse changes,
# the numeral ones are seen in the targets themselves: v5's count of 10-59 disz (35(DISZ)) and v6's place-value number
# (7,30). A v5 difference is held, stated: I-524 (2026-12-06) adopted v5 with the face sets as built and the
# predictions read under the run's parse (score.load_prediction splits a predicted 35(disz)), the sets to be rebuilt at
# the next trunk. A v6 difference stops (rule 4): relabel the set under v6, or the job states why it trains on it
# as built (PARSE_HELD_ENV, its reason; recorded in the model's env), e.g. a comparison that holds an older model's
# data on both arms.
PARSE_HELD_ENV = "PARSE_HELD"
V5_HELD = ("held (I-524, 2026-12-06: v5 adopted with the sets as built; a predicted 35(disz) is split at scoring; "
           "rebuilt at the next trunk)")


def set_gold_parse(drops: dict[str, Any]) -> str:
    """The gold parse a face set's targets were read under, from its drops.json DROPS: "gold_parse", or v0 for a set
    built before the field (v1 or older: no numeral option)."""
    return str(drops.get("gold_parse") or "v0")


def parse_lag(stamp: str, rows: Sequence[Sequence[str]]) -> dict[str, int]:
    """{numeral option: target rows (ROWS: each row's signs) that the scorer's parse (atf.GOLD_PARSE) reads otherwise
    than STAMP, the parse the set was built under}: "numeral_v5" (a 10-59 disz count, one class), "numeral_v6" (a
    place-value number, one class); only the options the scorer holds and STAMP lacks, only rows that hold one."""
    from . import tokenoptions as TO
    now, was = A.gold_parse_options(A.GOLD_PARSE), A.gold_parse_options(stamp)   # an unknown version stops
    out: dict[str, int] = {}
    for opt, hit in (("numeral_v5", lambda s: TO.split_value(s.lower()) != [s.lower()]),
                     ("numeral_v6", lambda s: TO.place_values(s.lower()) is not None)):
        if now[opt] and not was[opt]:
            n = sum(any(hit(s) for s in r if s not in (NL, UNREAD)) for r in rows)
            if n:
                out[opt] = n
    return out


def parse_problem(sets: Mapping[str, tuple[str, Sequence[Sequence[str]]]],
                  held: str | None) -> tuple[str | None, list[str]]:
    """(why training must stop or None, lines to print) for SETS {set name: (its gold parse, set_gold_parse; its rows'
    signs)} under the scorer's parse: a v5 lag is held (V5_HELD), a v6 lag stops unless HELD (PARSE_HELD_ENV: the
    job's reason) names why the job trains on such sets as built."""
    lines: list[str] = []
    lag6: list[str] = []
    for name, (stamp, rows) in sets.items():
        lag = parse_lag(stamp, rows)
        if not lag:
            continue
        lines.append(f"gold parse: {name} built under {stamp}, the scorer's {A.GOLD_PARSE}: "
                     + "; ".join(f"{n} rows read otherwise by {o}" for o, n in lag.items())
                     + (f" ({V5_HELD})" if "numeral_v5" in lag else ""))
        if "numeral_v6" in lag:
            lag6.append(name)
    if lag6 and held not in (None, ""):
        lines.append(f"{PARSE_HELD_ENV}: {len(lag6)} sets train with their v6 targets as built: {held}")
        return None, lines
    if lag6:
        return (f"{len(lag6)} face sets were built before gold parse v6 and hold place-value targets the scorer reads "
                f"as several signs ({', '.join(lag6[:6])}): relabel them under {A.GOLD_PARSE} (I-541), or set "
                f"{PARSE_HELD_ENV} to the job's reason for training on them as built"), lines
    return None, lines


def dirs_parse_problem(dirs: Sequence[Path], rows: Sequence[Mapping[str, Any]], held: str | None) -> str | None:
    """parse_problem for a trainer's face set folders DIRS (each one's drops.json; a set without one is v0) and its
    ROWS (each with "dir", the index of its folder in DIRS, and "signs"): its lines printed, why it stops returned."""
    from . import ondisk_files as ODF
    sets = {d.name: (set_gold_parse(ODF.FaceSetDrops.read(d / "drops.json").as_dict()
                                    if (d / "drops.json").exists() else {}),
                     [r["signs"] for r in rows if r["dir"] == i]) for i, d in enumerate(dirs)}
    why, lines = parse_problem(sets, held)
    for ln in lines:
        print(ln, flush=True)
    return why


def face_target(gl: Sequence[Any]) -> tuple[list[str], int, float]:
    """The target of a face, column or band with gold lines `gl`: its visible signs with "<nl>" between lines, the
    number of visible signs, and the share of lines that are wholly clean visible signs (clean_frac)."""
    seq: list[str] = []
    nvis = 0
    for i, l in enumerate(gl):
        vis = [z.sign for z in l.signs if is_target(z)]
        nvis += len(vis)
        seq += vis + ([NL] if i < len(gl) - 1 else [])
    n_clean = sum(all(is_target(z) for z in l.tokens) and bool(l.signs) for l in gl)
    return seq, nvis, round(n_clean / len(gl), 3)
