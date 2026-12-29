"""The guards of cuneiform.ebl_cdli_photo_pool's pool (IDEAS I-245) as functions of their inputs: what is held out of
training (frozen sets, every exclusion, near-copy and museum twin, and the museum keys and CDLI records of all of
them), the candidates dropped as copies of a frozen or evaluation text, what the face builder will take from the
candidates' golds (check), and the built sets' guard problems (guards)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import re
from collections import Counter, defaultdict

from cuneiform import atf as A, evalsets as E

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from cuneiform.droplog import DropLog


def held_out(link: dict[str, str], sel_link: dict[str, str],
             mus: dict[str, Any]) -> tuple[dict[str, str], set[str], dict[str, str], dict[str, str]]:
    """(frozen {id: set}, every other held-out id, {museum key: a held-out id carrying it}, {CDLI record: the held-out
    eBL id it is the record of}). LINK, SEL_LINK: eBL id -> CDLI number (the export's, the selections')."""
    frozen: dict[str, str] = {}
    for code, _r, ids, _s in E.frozen_sets():
        for i in E.guarded_ids(code, ids):
            frozen.setdefault(i, code)
    near = E.near_copies_latest()
    excl = (E.training_exclusions() | E.text_exclusions(E.LATEST_NEAR_COPIES) | E.ob_val_pids() | E.ur3_val_pids()
            | E.eval_pids() | set(near) | set[str]().union(set[str](), *near.values()))
    excl |= set[str]().union(set[str](), *E.museum_twins().values())
    excl -= E.released_pids(training=True)          # released to training (I-230): trained, caught below as trained
    excl -= set(frozen)
    held = set(frozen) | excl
    hk: dict[str, str] = {}                           # museum key -> a held-out id carrying it
    for i in sorted(held):
        for k in E.id_museum_keys(i, link.get(i) or sel_link.get(i), mus):
            hk.setdefault(k, i)
    held_cdli: dict[str, str] = {c: i for i in held for c in (link.get(i), sel_link.get(i)) if c not in (None, "")}   # CDLI records of held eBL ids
    return frozen, excl, hk, held_cdli


def drop_text_copies(cands: list[dict[str, Any]], hits: dict[str, Any], comp: dict[str, Any],
                     why: dict[str, DropLog]) -> list[dict[str, Any]]:
    """CANDS less those whose gold is a near-copy (§69 HITS) or the same composition (COMP, nb_cdli_dedup's rule) of a
    frozen or evaluation text, each one dropped to its period's WHY."""
    kept = []
    for c in cands:
        if hits.get(c["P"], []):
            why[c["period"]].add(c["ebl_id"], "near-copy of a frozen or evaluation text (§69)")
            continue
        if comp.get(c["P"], []):
            why[c["period"]].add(c["ebl_id"], "same composition as a frozen or evaluation text (nb_cdli_dedup's rule)")
            continue
        kept.append(c)
    return kept


def conversion_counts(cs: list[dict[str, Any]], build: Collection[str], faces: Collection[str],
                      sign_ok: re.Pattern[str]) -> tuple[dict[str, Counter[str]], dict[str, Counter[str]]]:
    """({period: what the builder will take from the golds of CS}, {period: {visible sign SIGN_OK refuses: count}}) of
    the periods BUILD; FACES: the faces the builder crops."""
    agg: dict[str, Counter[str]] = {k: Counter() for k in build}
    bad_tok: dict[str, Counter[str]] = {k: Counter() for k in build}
    for c in cs:
        k = c["period"]
        if k not in build:
            continue
        t = A.parse(c["gold"], c["P"])
        a = agg[k]
        a["tablets"] += 1
        surf = Counter(ln.surface for ln in t.lines)
        a["with obverse/reverse gold"] += any(s in faces for s in surf)
        a["multi-column (COLUMNS set)"] += A.faces_have_columns(t, lone_column1_single=True)
        a["only lines of unknown position"] += bool(t.lines) and all(A.unknown_position(ln.label) for ln in t.lines
                                                                      if ln.surface in faces)
        a["lines on other surfaces"] += sum(v for s, v in surf.items() if s not in faces)
        for ln in t.lines:
            for z in ln.signs:
                if z.visible and z.reading != "x":
                    a["visible signs"] += 1
                    if not sign_ok.match(z.sign):
                        bad_tok[k][z.sign] += 1
    return agg, bad_tok


def built_problems(rows: dict[str, list[dict[str, Any]]], manifest: Callable[[str], dict[str, dict[str, Any]]],
                   held: tuple[set[str], set[str]], others: dict[str, set[str]],
                   keyed: tuple[dict[str, str], dict[str, Any]]) -> list[str]:
    """Every guard problem of the built sets ROWS ({face set: index rows}; MANIFEST: a period's manifest by P): HELD
    (frozen ids, other exclusions) and the tablets of the OTHER face sets, by id, by CDLI record and by museum key
    (KEYED: eBL id -> CDLI number, the catalogue's museum numbers); a tablet in two of the sets (a set and its _cols
    twin excepted) or built in two periods."""
    frozen, ex = held
    link, mus = keyed
    held_ids = frozen | ex
    held_keys = set().union(set(), *(E.id_museum_keys(i, link.get(i), mus) for i in held_ids))
    held_cdli = {link[i] for i in held_ids if link.get(i, "")}
    other_ids = set().union(*others.values())
    other_keys = set().union(set(), *(E.id_museum_keys(i, link.get(i), mus) for i in other_ids if not
                                       re.fullmatch(r"P\d{6}", i)))
    other_cdli = {link[i] for i in other_ids if link.get(i, "")}
    problems = []
    seen: dict[str, str] = {}
    for name, rs in rows.items():
        k = name.split("_")[1]
        man = manifest(k)
        for p in sorted({r["pid"] for r in rs}):
            x = man[p]["ebl_id"]
            keys = E.id_museum_keys(x, p, mus)
            for what, bad in (("frozen", {p, x} & frozen), ("excluded", {p, x} & ex),
                              ("CDLI record of a held-out eBL id", {p} & held_cdli),
                              ("museum key of a held-out record", keys & held_keys),
                              ("in another face set", {p, x} & other_ids),
                              ("CDLI record of an eBL id in another face set", {p} & other_cdli),
                              ("museum key of an eBL fragment in another face set", keys & other_keys)):
                if bad:
                    problems.append(f"{name} {p} ({x}): {what} {sorted(bad)[:3]}")
            if p in seen and seen[p].split("_cols")[0] != name.split("_cols")[0]:
                problems.append(f"{p} in {seen[p]} and {name}")
            seen.setdefault(p, name)
    lap = defaultdict(set)
    for name, rs in rows.items():
        for r in rs:
            lap[r["pid"]].add(name.split("_")[1])
    return problems + [f"{p} built in two periods {sorted(v)}" for p, v in lap.items() if len(v) > 1]
