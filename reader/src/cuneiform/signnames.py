"""Standard sign names at output (IDEAS I-362, option B, owner 2026-12-01): one table from the project's sign classes
(the readers' labels, ASCII C-ATF in capitals: SZA, E2, |KA×GAR|, 1(DISZ)) to the names of the Oracc Global Sign List
(OGSL: ŠA, E₂, |KA×GAR|, 1(DIŠ)), used where people read the output (the viewer's sign chips, its ATF and JSONL
export) and nowhere else. Gold, training labels, LMs and scoring keep the project's classes: nothing here is imported
by them, so every score is the same with or without it (tests/scoring/test_golden.py re-scores the reads).

The table is benchmark/records/sign_names_v2.json (stable name benchmark/sign_names_v2.json), built by
`python -m cuneiform.sign_names_build build` from OGSL's ogsl-sl.json and the vocabularies of the current recipe's models; its
"sources" record both (SHA-1s, OGSL's timestamp). A label is named by the first rule that applies (build()):
  ogsl      the label is an OGSL sign or form name in ASCII capitals (SZA -> ŠA, AB@G -> AB@g)
  x         X is the unread sign, x
  renamed   today's naming (atf.sign_name) renames an older label to one that is an OGSL name ('A3 -> E₂)
  numeral   C(UNIT): the count with its unit as OGSL spells it, the unit an OGSL name or an OGSL value
            (1(BUR'U) -> 1(BURʾU), 37(DISZ) -> 37(DIŠ))
  compound  |...| that OGSL does not list, every part an OGSL name: the parts' names (|GISZ.TUG2| -> |GIŠ.TUG₂|)
  modifier  an OGSL name with modifiers OGSL does not list for it (SAG@V -> SAG@v)
A label no rule names is in "unmapped" with the reason (notation residue, a fragment, a name OGSL does not know): the
output keeps the label as the reader wrote it and reports it (unmapped(), the export's note), never a guessed name.

Merged classes ("by_value"). OGSL's index names 24 values by a variant form's sign rather than the sign whose value
list holds them (hi -> DIN, OSL lists hi under HI; lil2 -> E2 under KID; IDEAS I-362, scripts/studies/
osl_form_names.py), so the class DIN holds both DIN and HI read hi. Where the output knows the sign's value (the gold's
reading, or the word model's reading of a predicted sign: runs/<run>/words.json) and that value is one of these, the
sign is named by the sign whose value list holds it (DIN read hi -> HI). Without a value the class keeps its own name.
A value that more than one sign lists names no sign ("by_value_ambiguous"). Option C (a sign list v2 with labels and
LMs rebuilt) is folded into the next retrain."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from cuneiform.paths import repo_files as _BF

if TYPE_CHECKING:
    from collections.abc import Mapping

FILE = "sign_names_v2.json"          # stable name benchmark/sign_names_v2.json (benchmark/index.json: records/)
VERSION = "v2"
_NUMERAL = re.compile(r"^(?P<count>\d+(?:/\d+)?|N)\((?P<unit>.+)\)(?P<mods>(?:@[A-Z])*)$")
_MODS = re.compile(r"^(?P<base>.+?)(?P<mods>(?:@[A-Z])+)$")
_PART = re.compile(r"[^.×&%+:()|]+")         # a part of a compound between OGSL's operators


class DerivedName(TypedDict):
    """A model label's name by a rule other than ogsl (build()): the name and the rule that gave it."""
    name: str
    basis: str


class SignTable(TypedDict):
    """The table as build() writes it (benchmark/sign_names_v2.json)."""
    version: str
    what: str
    sources: dict[str, Any]
    counts: dict[str, int]
    unmapped: dict[str, str]                          # label -> why it has no name
    by_value: dict[str, dict[str, str]]               # class -> {value: the main sign that lists it}
    by_value_ambiguous: dict[str, dict[str, list[str]]]
    derived: dict[str, DerivedName]
    names: dict[str, str]                             # OGSL label -> OGSL name


class LoadedSignTable(SignTable):
    """The table as table() reads it: with "_all", every label the table names (names and derived) -> its name."""
    _all: dict[str, str]


# ---------------------------------------------------------------- output (no OGSL needed: the table alone)

@lru_cache(maxsize=4)
def _load(p: str) -> LoadedSignTable:
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    if d.get("version") != VERSION:
        raise ValueError(f"{p}: version {d.get('version')!r}, this code reads {VERSION}")
    names = dict(d["names"])
    names.update({k: v["name"] for k, v in d["derived"].items()})
    return {**d, "_all": names}


@lru_cache(maxsize=4)
def _path(root: str | None) -> str:
    return str(_BF.benchmark_path(FILE, root))


def table(root: Path | str | None = None) -> LoadedSignTable:
    """The table (benchmark/sign_names_v2.json), read once per process (a version is never rewritten: a new one is a
    new file); a missing file stops (repo_files.benchmark_path)."""
    return _load(_path(None if root is None else str(root)))


def name(label: str, reading: str | None = None, root: Path | str | None = None) -> str | None:
    """The OGSL name of the class LABEL, or None when the table has none (unmapped(), or a label it does not hold).
    READING: the sign's value as C-ATF writes it (the gold's reading, the word model's), which names the main sign of
    a merged class (by_value: DIN read hi -> HI); None or any other value keeps the class's own name."""
    t = table(root)
    label = _class(label)
    if reading not in (None, ""):
        from .atf import ascii_to_osl            # string conversion only: no sign list is read
        main = t["by_value"].get(label, {}).get(ascii_to_osl(reading.lower()))
        if main not in (None, ""):
            return main
    return t["_all"].get(label)


def _class(label: str) -> str:
    """A numeral written in lower case as C-ATF writes it (1(disz), n(asz)) is its class in capitals, as atf.sign_name
    names numbers; any other label is taken as written."""
    return label.upper() if _LOWER_NUMERAL.match(label) else label


_LOWER_NUMERAL = re.compile(r"^(?:\d+(?:/\d+)?|n)\([^A-Z]+\)$")


def unmapped(label: str, root: Path | str | None = None) -> str | None:
    """Why LABEL has no standard name (None when it has one): the table's reason, or that the table does not hold
    the label (a class of a model built after the table: build a new version)."""
    t = table(root)
    label = _class(label)
    if label in t["_all"]:
        return None
    return t["unmapped"].get(label) or f"not in {FILE} (a label of a model newer than the table: build a new version)"


def text(tokens: list[str], readings: list[str | None] | None = None, model: bool = True,
         root: Path | str | None = None) -> tuple[str, list[str]]:
    """(text, tokens without a standard name) for one line of whitespace tokens: each token that the table names
    replaced by its name (READINGS: one value per token, or None), each other kept as written. MODEL: the tokens
    are a reader's labels, so every token without a name is listed; otherwise (a line a person typed, which may hold
    readings, brackets or notes) only the labels the table lists as unmapped are."""
    t = table(root)
    out: list[str] = []
    miss: list[str] = []
    for i, tok in enumerate(tokens):
        n = name(tok, readings[i] if readings is not None and i < len(readings) else None, root)
        if n is None:
            n = tok
            if (model or _class(tok) in t["unmapped"]) and tok not in miss:
                miss.append(tok)
        out.append(n)
    return " ".join(out), miss


# ---------------------------------------------------------------- building the table (needs OGSL)

def _ogsl_names(sl: dict[str, Any]) -> dict[str, str]:
    """{label: OGSL name} for every OGSL sign and form name (its ASCII in capitals); two names with one label stop."""
    from .atf import to_ascii
    out: dict[str, str] = {}
    for n, e in sl["signs"].items():
        forms = [k for k, v in e.items() if isinstance(v, dict) and "var" in v]
        for m in [n, *forms]:
            lab = to_ascii(m).upper()
            if out.get(lab, m) != m:
                raise ValueError(f"OGSL names {out[lab]!r} and {m!r} share the label {lab!r}")
            out[lab] = m
    return out


def form_keys(sl: dict[str, Any]) -> dict[str, tuple[str, list[str]]]:
    """{key: (the sign the index names, the main signs that list key as a value)} for every OGSL index key whose named
    sign does not list it and is not the sign's own name (IDEAS I-362; 4fd99a9e0e:scripts/studies/osl_form_names.py counts them)."""
    signs, idx = sl["signs"], sl["index"]
    owners: dict[str, list[str]] = {}
    for n, e in signs.items():
        for v in e.get("values", []):
            owners.setdefault(v, []).append(n)
    return {k: (v, owners.get(k, [])) for k, v in idx.items()
            if v in signs and k not in signs[v].get("values", []) and k not in (v, v.lower())}


def _form_values(sl: dict[str, Any]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, list[str]]]]:
    """The merged classes: ({form sign: {value: the main sign that lists it}}, {form sign: {value: the signs}} for a
    value more than one sign lists), from the form keys a main sign lists."""
    one: dict[str, dict[str, str]] = {}
    many: dict[str, dict[str, list[str]]] = {}
    for k, (v, owners) in form_keys(sl).items():
        if len(owners) == 1:
            one.setdefault(v, {})[k] = owners[0]
        elif owners:
            many.setdefault(v, {})[k] = sorted(owners)
    return one, many


def _unit(unit: str, names: dict[str, str], idx: dict[str, str]) -> str | None:
    """A numeral's unit as OGSL spells it: an OGSL name (DISZ -> DIŠ), a modified one (DISZ@T -> DIŠ@t), or an OGSL
    value in capitals (BUR'U -> BURʾU, GUR); None otherwise."""
    from .atf import ascii_to_osl
    if unit in names:
        return names[unit]
    m = _MODS.match(unit)
    if m and m.group("base") in names:
        return names[m.group("base")] + str(m.group("mods")).lower()
    v = ascii_to_osl(unit.lower())
    return v.upper() if v in idx else None


def name_rule(label: str, names: dict[str, str], idx: dict[str, str]) -> tuple[str | None, str]:
    """(OGSL name or None, the rule that named it or why none did) for one label (the module doc's rules)."""
    from .atf import sign_name
    if label in names:
        return names[label], "ogsl"
    if label == "X":
        return "x", "x: the unread sign"
    today = sign_name(label)
    if today != label and today in names:
        return names[today], f"renamed: today's naming (atf.sign_name) names it {today}"
    m = _NUMERAL.match(label)
    if m:
        return _numeral_rule(m, names, idx)
    return _shape_rule(label, today, names)


def _numeral_rule(m: re.Match[str], names: dict[str, str], idx: dict[str, str]) -> tuple[str | None, str]:
    """name_rule for a numeral label (M: its _NUMERAL match): the count and its unit as OGSL spells it."""
    u = _unit(m.group("unit"), names, idx)
    if u is None:
        return None, f"a numeral whose unit {m.group('unit')} is no OGSL name or value"
    c = "n" if m.group("count") == "N" else m.group("count")
    return f"{c}({u}){m.group('mods').lower()}", "numeral: the count and its unit as OGSL spells it"


def _shape_rule(label: str, today: str, names: dict[str, str]) -> tuple[str | None, str]:
    """name_rule's later rules, by the label's shape (TODAY: its atf.sign_name): a compound, a modified OGSL name,
    notation residue or a fragment of notation; else no name."""
    if today.startswith("|") and today.endswith("|") and today.count("|") == 2 and len(today) > 2:
        parts = _PART.findall(today[1:-1])
        bad = [p for p in parts if p not in names]
        if parts and not bad and today.count("(") == today.count(")"):
            return _PART.sub(lambda q: names[q.group(0)], today), "compound OGSL does not list, named by its parts"
        return None, f"a compound with parts OGSL does not name ({', '.join(bad) or 'unbalanced'})"
    m = _MODS.match(label)
    if m and m.group("base") in names:
        return names[m.group("base")] + str(m.group("mods")).lower(), "modifier: an OGSL name with a modifier OGSL does not list for it"
    if not re.search(r"[A-Za-z0-9]", label):
        return None, "notation residue (punctuation), not a sign"
    if label.count("(") != label.count(")") or label.count("|") % 2:
        return None, "a fragment of notation (unbalanced brackets or pipes), not a sign"
    return None, "no OGSL sign name, value, numeral or compound of OGSL signs"


def sha1(p: Path) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def build(sl: dict[str, Any], vocabs: dict[str, list[str]], sources: dict[str, Any]) -> SignTable:
    """The table from the OGSL sign list SL (ogsl-sl.json, parsed) and the models' vocabularies VOCABS ({model:
    labels}): every OGSL name, and every model label by the first rule that names it, or in "unmapped" with why.
    SOURCES: what the table records it was built from (paths, SHA-1s)."""
    names = _ogsl_names(sl)
    one, many = _form_values(sl)
    labels = sorted({lab for v in vocabs.values() for lab in v if not lab.startswith("<")})
    derived: dict[str, DerivedName] = {}
    miss: dict[str, str] = {}
    for lab in labels:
        if lab in names:
            continue
        n, why = name_rule(lab, names, sl["index"])
        if n is None:
            miss[lab] = why
        else:
            derived[lab] = {"name": n, "basis": why}
    inv = {v: k for k, v in names.items()}
    by_value = {inv[f]: dict(sorted(vs.items())) for f, vs in sorted(one.items()) if f in inv}
    amb = {inv[f]: dict(sorted(vs.items())) for f, vs in sorted(many.items()) if f in inv}
    return {"version": VERSION,
            "what": "the project's sign classes (the readers' labels) -> OGSL's sign names, at output only (IDEAS "
                    "I-362 option B); src/cuneiform/signnames.py says how each is named",
            "sources": sources,
            "counts": {"ogsl_names": len(names), "model_labels": len(labels), "derived": len(derived),
                       "unmapped": len(miss), "by_value": sum(len(v) for v in by_value.values()),
                       "by_value_ambiguous": sum(len(v) for v in amb.values())},
            "unmapped": dict(sorted(miss.items())),
            "by_value": by_value,
            "by_value_ambiguous": amb,
            "derived": dict(sorted(derived.items())),
            "names": dict(sorted(names.items()))}


def dumps(t: Mapping[str, object]) -> str:
    """The table's text: one line per entry, so a new version's diff reads entry by entry."""
    def block(m: Mapping[str, object], ind: str) -> str:
        return ",\n".join(f"{ind}{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}"
                          for k, v in m.items())
    out = ["{"]
    keys = list(t)
    for i, k in enumerate(keys):
        v = t[k]
        end = "," if i < len(keys) - 1 else ""
        if isinstance(v, dict) and k in ("unmapped", "by_value", "by_value_ambiguous", "derived", "names"):
            out.append(f' {json.dumps(k)}: {{' + ("\n" + block(v, "  ") + "\n }" if v else "}") + end)
        else:
            out.append(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}{end}")
    return "\n".join(out + ["}"]) + "\n"
