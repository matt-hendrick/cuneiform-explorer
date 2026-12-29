"""ATF parsing and normalisation.

Turns C-ATF (as served by CDLI / eBL / ORACC) into a structured list of lines, each a
list of Sign tokens with:
  * reading   normalised ASCII reading ("sze3", "{d}" -> "d", "5(disz)")
  * sign      canonical OSL sign name ("EŠ2", "AN") where resolvable, else READING upper
  * status    "ok" | "damaged" (#, half brackets) | "restored" ([...] editorial) |
              "unread" (x) | "omitted" (<...> not on tablet)
  * det       True for determinatives
Gaps ("...", "[...]") become a single Gap token.

Two comparison levels are supported by `score.py`:
  reading level - what an editor would write (graphemic + value choice)
  sign level    - which sign is on the clay (value-independent, via OSL)
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths.data_root import data_dir
from . import eblnumbers as EN, ondisk_files as ODF, oslentries as OE, tokenoptions as TO

if TYPE_CHECKING:
    import datetime
    from collections.abc import Callable, Iterable, Mapping

REF = data_dir() / "ref"          # the OGSL sign list and other references under the data root (IDEAS I-326)

SUB = str.maketrans("0123456789ₓ", "₀₁₂₃₄₅₆₇₈₉ₓ")
UNSUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


@dataclass
class Sign:
    reading: str
    sign: str
    status: str = "ok"
    det: bool = False
    conf: float | None = None
    # The index of the word the sign belongs to in its line: the words tokenize's walk reads between spaces (IDEAS
    # I-350, reading.line_words); None for a sign not made by tokenize. Not compared or printed: a sign is its reading.
    word: int | None = field(default=None, compare=False, repr=False)

    @property
    def visible(self) -> bool:
        return self.status in ("ok", "damaged")


@dataclass
class Gap:
    restored: bool = True
    word: int | None = field(default=None, compare=False, repr=False)     # as Sign.word: a gap written in a word
    last_word: int | None = field(default=None, compare=False, repr=False)  # gaps of later words merged into it


@dataclass
class Line:
    surface: str
    column: str
    label: str
    raw: str
    tokens: list = field(default_factory=list)
    conf: float | None = None
    span: int = 1                     # physical lines covered: a range label "1-3." is one Line with span 3

    @property
    def signs(self) -> list[Sign]:
        return [t for t in self.tokens if isinstance(t, Sign)]

    @property
    def key(self) -> str:
        return f"{self.surface}|{self.column}|{self.label}"


@dataclass
class Dollar:
    """A `$` comment line ("$ blank space", "$ 2 lines broken", "$ seal impression"): where it stands and its text.
    `after` is the number of text lines (t.lines) parsed before it, so it sits between t.lines[after - 1] and
    t.lines[after]. Parsing records these; nothing else in the parse changes (IDEAS I-209)."""
    surface: str
    column: str
    after: int
    text: str


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "a": 1, "single": 1, "double": 2}
_DOLLAR_N = re.compile(r"\b(\d+|" + "|".join(_NUM_WORDS) + r")\b(?:\s*-\s*(\d+))?\+?\s*"
                       r"(?:\(?[a-z]+\)?\s+)?lines?\b")


def dollar_extent(text: str) -> tuple[str, int | None]:
    """What a `$` line says takes up the face, and over how many lines: (kind, n). kind is "blank" (blank space,
    uninscribed), "seal" (a seal impression), "erased" (erased lines: written space), "traces" (lines of traces),
    "broken" (broken, missing, lost or gone lines), or "other" (rulings, "end of side", notes). n is the stated
    number of lines ("2 lines blank", "one line blank", "blank line" = 1, "double blank line" = 2, "about 3 lines
    missing" = 3, a range "2-3 lines" = its upper end), or None when no number is stated ("blank space", "rest
    blank", "n lines broken", "several lines"). A word kind is checked in that order: "traces of seal" is seal,
    "blank line (rasur)" blank; "uninscribed seal impression" is a seal, not blank space. IDEAS I-209."""
    s = text.lower().lstrip("$").strip().strip("()").strip()
    if "blank" in s or "space" in s or (("uninscribed" in s or "not inscribed" in s) and "seal" not in s):
        kind = "blank"
    elif "seal" in s:
        kind = "seal"
    elif "eras" in s or "rasur" in s:
        kind = "erased"
    elif "traces" in s or "illegible" in s:
        kind = "traces"
    elif any(w in s for w in ("broken", "missing", "lost", "gone")):
        kind = "broken"
    else:
        return "other", None
    m = _DOLLAR_N.search(s)
    if m:
        v = m.group(2) or m.group(1)
        return kind, int(v) if v.isdigit() else _NUM_WORDS[v]
    if re.search(r"\b(?:blank|erased) line\b|\bline (?:blank|erased)\b", s):
        return kind, 1
    return kind, None


@dataclass
class Text:
    pid: str = ""
    lang: str = ""
    lines: list[Line] = field(default_factory=list)
    translations: dict = field(default_factory=dict)  # line key -> english
    # surface -> the column numbers its `@column` lines name, also columns with no text line (all broken or "$ traces")
    column_heads: dict = field(default_factory=dict)
    dollars: list[Dollar] = field(default_factory=list)   # the `$` lines, in order (IDEAS I-209)

    def signs(self) -> list[Sign]:
        return [s for l in self.lines for s in l.signs]


# ---------------------------------------------------------------- normalisation

_UNI2ASCII = [
    ("š", "sz"), ("Š", "SZ"), ("ṣ", "s,"), ("Ṣ", "S,"), ("ṭ", "t,"), ("Ṭ", "T,"),
    ("ŋ", "j"), ("Ŋ", "J"), ("ĝ", "j"), ("Ĝ", "J"), ("ḫ", "h"), ("Ḫ", "H"),
    ("ʾ", "'"), ("ʿ", "'"), ("⸢", ""), ("⸣", ""), ("˹", ""), ("˺", ""),
    ("ₓ", "x"),                       # unknown index (eBL kuₓ(DU)); C-ATF writes kux(DU)
    ("’", "'"), ("⌈", ""), ("⌉", ""), ("ǀ", "|"), ("–", "-"),   # typographic aleph, half brackets, compound bar, dash
]
# Accented vowels encode index 2 (acute) and 3 (grave)
_ACC = {"á": ("a", "2"), "é": ("e", "2"), "í": ("i", "2"), "ú": ("u", "2"),
        "à": ("a", "3"), "è": ("e", "3"), "ì": ("i", "3"), "ù": ("u", "3"),
        "Á": ("A", "2"), "É": ("E", "2"), "Í": ("I", "2"), "Ú": ("U", "2"),
        "À": ("A", "3"), "È": ("E", "3"), "Ì": ("I", "3"), "Ù": ("U", "3")}


def to_ascii(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    for a, b in _UNI2ASCII:
        s = s.replace(a, b)
    s = s.translate(UNSUB)
    if any(c in _ACC for c in s):
        out = []
        for part in re.split(r"([-.{}\s])", s):
            idx = ""
            for c in part:
                if c in _ACC:
                    idx = _ACC[c][1]
            if idx:
                part = "".join(_ACC.get(c, (c,))[0] for c in part) + idx
            out.append(part)
        s = "".join(out)
    return s



_ASCII2UNI = [("sz", "š"), ("SZ", "Š"), ("s,", "ṣ"), ("S,", "Ṣ"), ("t,", "ṭ"), ("T,", "Ṭ"), ("s'", "ś"), ("S'", "Ś"),
              ("j", "ĝ"), ("J", "Ĝ"), ("h", "ḫ"), ("H", "Ḫ")]
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
# sign index digits: after a letter, not a count before "(" and not a sign-list number (LAK123, REC107, ...)
_INDEX = re.compile(r"(?<!LAK)(?<!KWU)(?<!REC)(?<!ZATU)(?<!BAU)(?<!ELLES)(?<!MZL)(?<!RSP)"
                    r"(?<=[A-Za-zšŠṣṢṭṬśŚĝĜḫḪ])(\d+)(?![\d(])")


def _logograms_upper(s: str) -> str:
    """_a-sza3_ -> A-SZA3: Akkadian logograms in capitals, as editions print them; determinatives stay lower case.
    A span may cross words (_iku a-sza3_); an unclosed span runs to the end of the text."""
    out, inside, det = [], False, False
    for c in s:
        if c == "_":
            inside = not inside
            continue
        det = det or c == "{"
        out.append(c.upper() if inside and not det else c)
        det = det and c != "}"
    return "".join(out)


def to_unicode(s: str) -> str:
    """C-ATF ASCII -> the Unicode transliteration of publications, for display: sz -> š, s, -> ṣ, t, -> ṭ,
    s' -> ś, j -> ĝ, h -> ḫ, index digits -> subscripts (ba4 -> ba₄, SZA3 -> ŠA₃, x keeps), logograms marked
    _..._ in capitals. Counts such as 3(disz) and sign-list numbers (LAK123) keep their digits; brackets,
    flags and {determinatives} are untouched."""
    s = _logograms_upper(s) if "_" in s else s
    for a, b in _ASCII2UNI:
        s = s.replace(a, b)
    return _INDEX.sub(lambda m: m.group(1).translate(_SUB), s)

_EBL_SEG = re.compile(r"[^-.{}+\s]+")


def _ebl_seg(m: re.Match[str]) -> str:
    """One sign: brackets inside it move to its edges ('š[a' -> 'ša#[', 'n]a' -> ']na#', 'a[b]c' -> 'abc#')."""
    seg = m.group(0)
    core = seg.lstrip("[]")
    pre, body = seg[:len(seg) - len(core)], core.rstrip("[]")
    suf = core[len(body):]
    inner = "".join(c for c in body if c in "[]")
    if not inner:
        return seg
    body = body.replace("[", "").replace("]", "")
    body = body if "#" in body else body + "#"
    if inner[0] == "]":                               # a break ends inside the sign
        pre = pre[:-1] if pre.endswith("[") else pre + "]"
    if inner[-1] == "[":                              # a break starts inside the sign
        suf = suf[1:] if suf.startswith("]") else "[" + suf
    return pre + body + suf


_EBL_FRAC = {"½": "1/2(disz)", "⅓": "1/3(disz)", "⅔": "2/3(disz)", "⅚": "5/6(disz)", "¼": "1/4(disz)"}
# eBL also writes a fraction with its unit, "½(diš)": the number is the fraction alone, "1/2(diš)" (converter v1; v0
# wrote "1/2(disz)(diš)", one sign that never matches)
_EBL_FRAC_UNIT = re.compile("([" + "".join(_EBL_FRAC) + r"])(?=\()")


def _ebl_alt_residue(m: re.Match[str]) -> str:
    """What is left of a dropped alternative (eBL `KI/DI` keeps KI): the brackets it carries, where it stood
    (converter v1, IDEAS I-270 D): `ip-pu-šu/šu₂]` -> `ip-pu-šu]`, `L]U₂/LU]GAL` -> `L]U₂]`, `i[d?/d[a?` -> `i[d?[`.
    Until v1 they went with it, so a break that closes (or opens) inside the alternative never did, and the rest of
    the line read as restored (or as visible). A balanced `(...)` inside it goes with it; `u[z/mu[š]` keeps `[]`,
    whose `]` closes the break that opened in `u[z`."""
    x, prev = m.group(1), None
    while prev != x:
        prev, x = x, re.sub(r"\([^()]*\)", "", x)
    return "".join(c for c in x if c in "[]()<>")


_EBL_DROP = [(re.compile(r"°[^\\°]*\\([^°]*)°"), r"\1"),          # erasure °old\new°: keep what is written
             (re.compile(r"(?:^|(?<=\s))%\S+"), " "),               # language shift (%sux, %akk, %es, %sb)
             (re.compile(r"\(\$[^$]*\$\)"), " "),                   # ($___$): blank space
             (re.compile(r"(?:^|(?<=\s))[|&](?=\s|$)"), " "),       # column / sign-list dividers
             (re.compile(r"(?<!\d)/(\|[^|]*\||[^\s\-.{}|]+)"), _ebl_alt_residue)]  # alternatives KI/DI: the first
# The converter's version (IDEAS I-270, 2026-11-29). v0: only lines starting with a digit were converted. v1: lines
# labelled after a break too ("a+1.", "A+9'.": ebl_text_line), a dropped alternative leaves its brackets
# (_ebl_alt_residue), and "½(diš)" is "1/2(diš)". The eBL gold files were regenerated under v1, gold revision v1
# (benchmark/gold_revision_v1.json, scripts/data/gold_revision.py); the training texts written under v0
# (data/*/texts.jsonl) take it at their next rebuild (IDEAS I-079).
EBL_CONVERTER = "v1"
EBL_CONVERTERS = ("v0", "v1", "v2")
NO_EBL = "none"                   # a texts file whose writer converts no eBL text (CDLI ATF, model reads)
# The record of which converter wrote a texts file (IDEAS I-298): a sidecar <stem>.meta.json beside it (texts.jsonl ->
# texts.meta.json, gold_texts.jsonl -> gold_texts.meta.json), {"ebl_converter", "texts", "date", "source"}, written by
# every writer of a texts file a build reads as gold (write_texts_meta). "ebl_converter" is the converter any eBL text
# in the file went through (NO_EBL: the writer converted none). A file with no sidecar is read by a dated rule,
# CONVERTER_V1_DATE: written (mtime, local date) before that date, it is v0's (no sidecar existed and v0 was the only
# converter); written on or after it, it stops (rule 4). Before I-298 a missing sidecar silently meant v0, so faces_nb3
# recorded v0 for converter-v1 texts (FINDINGS §86 item 126).
CONVERTER_V1_DATE = "2026-11-29"  # the I-270 merge: converter v1 and the first sidecar
TEXTS_META = "texts.meta.json"    # the sidecar of a file named texts.jsonl (texts_meta_path)


class TextsMetaError(RuntimeError):
    """A texts file's converter record is missing (written on or after CONVERTER_V1_DATE) or inconsistent."""


def texts_meta_path(texts_file: str | Path) -> Path:
    """The sidecar of TEXTS_FILE: <name less .jsonl>.meta.json beside it (texts.jsonl -> texts.meta.json)."""
    p = Path(texts_file)
    return p.with_name(p.name.removesuffix(".jsonl") + ".meta.json")


def write_texts_meta(texts_file: str | Path, source: str, converter: str = EBL_CONVERTER, **extra: object) -> Path:
    """Record, beside TEXTS_FILE, the eBL converter its eBL texts went through (CONVERTER; NO_EBL when the writer
    converts none), the date, and the SOURCE of its texts (IDEAS I-270, I-298). EXTRA: further fields (a backfilled
    sidecar's evidence)."""
    import time
    if converter not in (*EBL_CONVERTERS, NO_EBL):
        raise ValueError(f"eBL converter {converter!r}: not a version ({', '.join(EBL_CONVERTERS)}) or {NO_EBL!r}")
    if not source:
        raise ValueError(f"{texts_file}: a texts sidecar names its source")
    p = texts_meta_path(texts_file)
    return ODF.TextsSidecar.write(p, {"ebl_converter": converter, "texts": Path(texts_file).name,
                                      "date": time.strftime("%Y-%m-%d %H:%M"), "source": source, **extra})


def write_texts(texts_file: str | Path, rows: Iterable[Mapping[str, object]], source: str, converter: str = EBL_CONVERTER, ensure_ascii: bool = False,
                newline: str | None = "\n", **extra: object) -> Path:
    """Write ROWS ({"pid", "atf"} dicts, in order) as the texts file TEXTS_FILE, then its sidecar (write_texts_meta:
    CONVERTER, SOURCE, and EXTRA: a pseudo-label writer's labels=sealedsets.pseudo_labels(...)). The one way a texts
    file a build reads as gold is written (IDEAS I-298)."""
    p = Path(texts_file)
    with open(p, "w", encoding="utf-8", newline=newline) as f:
        for r in rows:
            f.write(json.dumps({"pid": r["pid"], "atf": r["atf"]}, ensure_ascii=ensure_ascii) + "\n")
    return write_texts_meta(p, source, converter, **extra)


def write_ids_and_texts(out: str | Path, texts: dict, source: str, converter: str, labels: Mapping[str, object]) -> Path:
    """OUT/ids.txt (TEXTS' keys, in order) and OUT/texts.jsonl ({pid: atf} TEXTS) with its sidecar (write_texts), the
    IDS_FILE / TEXTS_FILE pair a build reads (the pseudo-label writers, each naming its LABELS: sealedsets.pseudo_labels)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.txt").write_text("".join(k + "\n" for k in texts), encoding="utf-8")
    return write_texts(out / "texts.jsonl", ({"pid": k, "atf": v} for k, v in texts.items()), source=source,
                       converter=converter, newline=None, labels=labels)


def texts_converter(texts_file: str | Path) -> str:
    """The eBL converter TEXTS_FILE's eBL texts went through: its sidecar's (texts_meta_path; v0, v1 or NO_EBL). With
    no sidecar: "v0" for a file written before CONVERTER_V1_DATE (the dated rule above); a later file, a sidecar
    naming another file or an unknown converter raise TextsMetaError (rule 4)."""
    import datetime as dt
    f = Path(texts_file)
    p = texts_meta_path(f)
    if p.exists():
        m = ODF.TextsSidecar.read(p).as_dict()
        if m.get("texts") != f.name:
            raise TextsMetaError(f"{p} records texts {m.get('texts')!r}, not {f.name}")
        if m.get("ebl_converter") not in (*EBL_CONVERTERS, NO_EBL):
            raise TextsMetaError(f"{p}: eBL converter {m.get('ebl_converter')!r} is not a version")
        return m["ebl_converter"]
    return dated_converter(dt.date.fromtimestamp(f.stat().st_mtime), f"{f} (no {p.name})")


def dated_converter(written: datetime.date | str, what: str) -> str:
    """The dated rule for a record of eBL texts that names no converter (IDEAS I-298): "v0" when WRITTEN (a date or
    an ISO date string) is before CONVERTER_V1_DATE; on or after it, TextsMetaError (rule 4). WHAT names the record."""
    import datetime as dt
    d = dt.date.fromisoformat(str(written)[:10]) if not isinstance(written, dt.date) else written
    if d < dt.date.fromisoformat(CONVERTER_V1_DATE):
        return "v0"
    raise TextsMetaError(f"{what}: written {d}, on or after {CONVERTER_V1_DATE} (converter v1), and names no eBL "
                         "converter: which one wrote its texts is unrecorded (IDEAS I-298; add the record from the "
                         "evidence: python -m cuneiform.texts_meta_audit)")


_EBL_CAP = re.compile(r"(?<!\S)(\d+)\.([0-4])\.([0-5])(?!\S)")       # capacity gur.barig.ban2, e.g. 0.1.3


def _ebl_cap(m: re.Match[str]) -> str:
    g, b, c = (int(x) for x in m.groups())
    parts = [f"{g // 10}(u)" if g >= 10 else "", f"{g % 10}(asz)" if g % 10 else "",
             f"{b}(barig)" if b else "", f"{c}(ban2)" if c else ""]
    return " ".join(p for p in parts if p) or m.group(0)


def ebl_text_line(ln: str) -> bool:
    """A line ebl_to_cdli converts: it starts with a digit, or its first token is a whole label (match_label_token):
    eBL's lines after a break, "a+1.", "A+9'.", "n+26.", "x+2." (converter v1; v0 converted only the digit-first ones,
    so these kept eBL's in-sign brackets and alternatives: IDEAS I-270 A)."""
    if ln[:1].isdigit():
        return True
    tok = ln.split(None, 1)
    return bool(tok) and match_label_token(tok[0]) is not None


def ebl_to_cdli(text: str, version: str = EBL_CONVERTER) -> str:
    """eBL ATF -> the C-ATF conventions parse() expects, on text lines (numbered, or labelled after a break, "a+1.":
    ebl_text_line; converter version EBL_CONVERTER).
    - eBL puts brackets inside a sign for a partly broken sign (`š[a`, `a-n]a`); C-ATF writes it damaged
      (`ša#`): the bracket moves to the sign's edge and the sign is flagged '#'.
    - Dropped: language shifts (`%sux`), dividers (` | `, ` & `), blank-space marks (`($___$)`), and the second
      of two alternative readings (`KI/DI`; its brackets stay, `šu/šu₂]` -> `šu]`); an erasure `°old\\new°` keeps
      the sign written over it.
    - Unicode fractions become C-ATF numbers (`½` -> `1/2(disz)`, `½(diš)` -> `1/2(diš)`), and capacities in eBL's gur.barig.ban2
      notation become sign numbers (`0.1.3` -> `1(barig) 3(ban2)`).
    - eBL writes `@column 1` even on a single-column surface; C-ATF has no column line there, so a surface's
      `@column` line is dropped unless the surface has two or more columns.
    - v2 (IDEAS I-549): a capacity with flags or brackets inside, a word glued to it or a place read x is converted
      too (`0.1#?.0` -> `1(barig)#?`, `[1.0.0]` -> `[1(asz)]`, `0.0.2-ta` -> `2(ban2)-ta`, `[0.0.x]` -> `[x]`), a
      dotted number before an area unit is an area (`0.0.1 IKU` -> `1(iku) IKU`), and on a line of dotted place values
      none is taken for a capacity: _ebl_numbers_v2.
    version: one of EBL_CONVERTERS: "v2", "v1" (EBL_CONVERTER, the default), or "v0", the converter before 2026-11-29
    that wrote the gold files of gold revision v0 (scripts/data/gold_revision.py checks it still writes them byte for
    byte)."""
    if version not in EBL_CONVERTERS:
        raise ValueError(f"eBL converter {version!r}: not a version ({', '.join(EBL_CONVERTERS)})")
    v1 = version in ("v1", "v2")
    lines, block, ncol = text.splitlines(), 0, {}
    blocks = []
    for ln in lines:
        if ln.startswith("@") and not ln.startswith("@column"):
            block += 1
        elif ln.startswith("@column"):
            ncol[block] = ncol.get(block, 0) + 1
        blocks.append(block)
    out = []
    for ln, b in zip(lines, blocks):
        if ln.startswith("@column") and ncol[b] < 2:
            continue
        out.append(_ebl_line(ln, version) if (ebl_text_line(ln) if v1 else ln[:1].isdigit()) else ln)
    return "\n".join(out)


def _ebl_line(ln: str, version: str) -> str:
    """One eBL text line LN in C-ATF under converter VERSION (ebl_to_cdli's list)."""
    lab, _, body = ln.partition(" ")
    if version != "v0":
        body = _EBL_FRAC_UNIT.sub(lambda m: _EBL_FRAC[m.group(1)].split("(")[0], body)
    for k, v in _EBL_FRAC.items():
        body = body.replace(k, v)
    for rx, rep in _EBL_DROP:
        body = rx.sub(rep if version != "v0" or rep is not _ebl_alt_residue else "", body)
    body = EN.numbers_v2(body) if version == "v2" else _EBL_CAP.sub(_ebl_cap, body)
    return f"{lab} {' '.join(_EBL_SEG.sub(_ebl_seg, body).split())}"


def ascii_to_osl(r: str) -> str:
    """ASCII reading -> OSL index key form (š, ŋ, subscript digits)."""
    r = r.replace("sz", "š").replace("SZ", "Š").replace("s,", "ṣ").replace("t,", "ṭ")
    r = r.replace("j", "ŋ").replace("J", "Ŋ")
    r = re.sub(r"(?<![sS])'", "ʾ", r)           # aleph: OSL keys are ʾa, ʾi, ʾ (sign ALEPH), ʾa₃ (E₂); s' is ś
    m = re.match(r"^(.*?)(\d+|x)$", r)
    if m and m.group(1) and not r[0].isdigit():
        r = m.group(1) + (m.group(2).translate(SUB) if m.group(2) != "x" else "ₓ")
    return r


@lru_cache(maxsize=1)
def _osl_index() -> dict:
    p = REF / "ogsl" / "ogsl" / "ogsl-sl.json"
    if not p.exists():   # rule 4: without OSL every reading would map to its own uppercase form, silently
        raise FileNotFoundError(f"{p} missing: the OSL sign list is needed to name signs (see README, data setup)")
    d = json.loads(p.read_text(encoding="utf-8"))
    idx = dict(d["index"])
    # sign names themselves map to themselves
    for name in d["signs"]:
        idx.setdefault(name.lower(), name)
        idx.setdefault(name, name)
    return idx


@lru_cache(maxsize=1)
def _osl_signs() -> frozenset:
    p = REF / "ogsl" / "ogsl" / "ogsl-sl.json"
    _osl_index()                                      # stops with the reason when the list is missing (rule 4)
    return frozenset(json.loads(p.read_text(encoding="utf-8"))["signs"])


# Sign qualifiers that name no OSL sign, by reason and qualifier (IDEAS I-109): the sign is then the qualifier as
# written, an unknown sign, never OSL's guess for the value. Counted so a build or census can report them.
QUALIFIER_UNKNOWN: Counter = Counter()


_OSL_CHARS = [("sz", "š"), ("SZ", "Š"), ("s,", "ṣ"), ("S,", "Ṣ"), ("t,", "ṭ"), ("T,", "Ṭ"), ("j", "ŋ"), ("J", "Ŋ")]


# 'times' in a compound. C-ATF writes a Latin x between parts (|KAxGAR|, |DUG~bxX|, |U4x1(N57)|, sloppily |HIxmasz|);
# OSL writes ×. An x right before another x or a '.' is an x-index (|GA2xx.TUR|), not 'times'. Upper case X is 'times'
# too where it cannot be a sign: after a sign part (never after another X) and before a letter, digit or '(':
# |KAXGAR| and |KAXX| are the classes the tokenizer wrote before I-198 (face targets, LM vocabularies, predictions of
# models trained on them). OSL's only names with X inside a sign are X₁-X₇, UŠUMX and ZAX: X₂ follows its operator
# (|URUxX2| -> |URU×X2|, upper case |URUXX2| the same), the other two end their part, so none is read as 'times'.
_TIMES_LOWER = re.compile(r"(?<=[\w)₀-₉])x(?=[A-WYZa-wyzŠṢṬŊšṣṭŋ(|0-9X])")
TIMES_UPPER = re.compile(r"(?<=[\w)₀-₉])(?<!X)X(?=[A-ZŠṢṬŊ(0-9])")


def _osl_compound(q: str) -> str:
    """C-ATF compound -> OSL's spelling of it: |UR2xU2| -> |UR₂×U₂| (x between parts is 'times'; index digits are
    subscripts, counts before '(' and sign-list numbers keep theirs). The other operators (. & % @ + and the ~
    variants) are spelled the same in C-ATF and OSL."""
    for a, b in _OSL_CHARS:
        q = q.replace(a, b)
    q = TIMES_UPPER.sub("×", _TIMES_LOWER.sub("×", q))
    return _INDEX.sub(lambda m: m.group(1).translate(_SUB), q)


def qualifier_sign(q: str) -> str:
    """The sign named by a qualifier: kux(DU) -> DU, gurx(|SZE.KIN|) -> |SZE.KIN|, zax(LAK384), surx(ERIM) -> ERIN2
    (a qualifier written as a value of a sign names that sign, through OSL). A compound is named by its parts in
    OSL's spelling, as OSL names the compounds it maps values to (|URxA| -> |UR×A|, not sign_name's bare-compound
    |URXA|); one OSL does not list is counted. A qualifier OSL does not know stays as written (upper case), an
    unknown sign, and is counted in QUALIFIER_UNKNOWN."""
    signs, idx = _osl_signs(), _osl_index()
    if q.startswith("|"):
        k = _osl_compound(q)
        if k not in signs:                            # still a sign, named by its parts (OSL lists few sequences)
            QUALIFIER_UNKNOWN["compound qualifier not listed in OSL, named by its parts", q] += 1
        return to_ascii(k).upper()
    osl = ascii_to_osl(q)
    plain = ascii_to_osl(q + "_")[:-1]                # sign-list numbers keep their digits: LAK384, KWU147, N57
    for k in (osl, plain):
        if k in signs:
            return to_ascii(k).upper()
    v = idx.get(ascii_to_osl(q.lower()))
    if v:
        return to_ascii(v).upper()
    k = _osl_compound("|" + q + "|")                 # a compound written without pipes: ur(URxA) is |UR×A|, one
    if "×" in k:                                      # class with ur(|URxA|) (I-113 review; OSL names win above)
        if k not in signs:
            QUALIFIER_UNKNOWN["compound qualifier not listed in OSL, named by its parts", q] += 1
        return to_ascii(k).upper()
    QUALIFIER_UNKNOWN["qualifier names no OSL sign or value", q] += 1
    return q.upper()


# Readings OSL's index does not hold, named after themselves (sign_name's stated exception, IDEAS I-532): counted by
# reading, so a build or census can report them (12.2M signs of the CDLI corpus: 79,301 such signs, 0.65%; saga 13,701,
# almost all Ur III, szunigin2 865, gir2@g 567; the rest mostly proto-cuneiform and archaic forms). The name stays
# the reading in capitals: a consistent class in gold, labels and LMs, never OSL's guess for a near spelling.
NAMED_AFTER_ITSELF: Counter = Counter()


def sign_name(reading: str, v7: bool = False) -> str:
    """Canonical sign for a normalised ASCII reading. Numbers keep their own name (under gold parse v7, V7, rule glyph:
    the glyph OSL's index gives them, oslentries.numeral_glyph: 1(disz) and 1(barig) DISZ, 2(u) |U.U|; one the index
    does not hold keeps its own). A reading OSL's index does not hold is its own name in capitals (foo -> FOO), counted
    in NAMED_AFTER_ITSELF (the stated exception to rule 4: a transliteration may use any value; the class stays
    consistent). Under v7 rule entry a reading of oslentries.entry_names is named by the sign entry that lists it (hi
    -> HI, not the index's DIN)."""
    if not reading or reading in ("x", "n"):
        return reading.upper()
    if TO.NUMERAL.match(reading):
        g = OE.numeral_glyph(reading, ascii_to_osl, REF) if v7 and TO.rule_on("glyph") else None   # v7 rule glyph
        return to_ascii(g).upper() if g else reading.upper()  # 5(disz) -> 5(DISZ)
    if reading.startswith("|"):
        # a bare compound in OSL's spelling, like a qualifier or an OSL-mapped value (IDEAS I-198): |KAxGAR| is
        # |KA×GAR|, one class, not |KAXGAR| beside it. Case is folded as for every sign (|DU@g| -> |DU@G|).
        return to_ascii(_osl_compound(reading)).upper()
    idx = _osl_index()
    if reading.isupper():
        osl = ascii_to_osl(reading)
        if osl in idx and idx[osl] == osl:
            return to_ascii(osl).upper()
        reading = reading.lower()
    v = ((v7 and TO.rule_on("entry") and OE.entry_names(REF).get(ascii_to_osl(reading.lower())))   # v7 rule entry
         or idx.get(ascii_to_osl(reading.lower())))
    if not v:
        NAMED_AFTER_ITSELF[reading] += 1
    return to_ascii(v).upper() if v else reading.upper()


# ---------------------------------------------------------------- parsing

# A line label, then ".". Besides "12.", "3'.", "4a.": a range "1-2." / "1'-3'." (one line covering several), a slash "3'/4'." and a
# composite label "1'=227." (fragment line = composite line, lexical texts) keep their first label. Before 2026-11-24
# these forms, and a typographic apostrophe "1’.", were not matched: 746 gold lines on 74 evaluation tablets were
# silently dropped (P227856 parsed as empty), and training texts lost lines too (§86 item 11).
LINE_RE = re.compile(r"^\s*(?P<label>[0-9]+[a-z']*'?)(?:\s*-\s*(?P<end>[0-9]+)[a-z']*'?)?(?:\s*[=/]\s*[0-9]+[a-z']*'?)*\.\s*(?P<body>.*)$")
# Labels written without the dot ("22' text", "1) text", "10<TAB>text", "64 . text"): every C-ATF line that starts with a
# digit is a text line, so these are text with a sloppy label (66 lines on 19 evaluation tablets). The label must be
# followed by ")", a tab or a space, never "(", so a numeral starting an unlabelled line ("5(disz) udu") is not a label.
LINE_LOOSE_RE = re.compile(r"^\s*(?P<label>[0-9]+[a-z']*'?)(?:\s*\)|\t|\s+\.?)\s*(?P<body>\S.*)$")
# A loose-only line whose text holds comment words is a "$" comment missing its marker ("4 blank space"; the one
# false match among the 83 loose-only lines in the corpus, 2026-11-24). tests/scoring/test_atf.py audits the whole corpus.
LOOSE_COMMENT_RE = re.compile(r"\b(?:blank|broken|missing|traces?|rest|space|lines?|uninscribed|erased|ruling|illegible|lost)\b", re.I)
SURFACES = {"obverse", "reverse", "left", "right", "top", "bottom", "edge", "seal",
            "envelope", "face", "surface"}
# A `$` line that is only a surface name: some editions write their surfaces this way instead of with `@` lines (eBL
# and CDLI texts with "$ obverse" / "$ reverse", "$ (lower edge)"; IDEAS I-260, FINDINGS §86 item 106). parse reads
# it as a surface line (the default since gold parse v1, GOLD_PARSE; dollar_surfaces=False is the old reading) and
# only in a text with no `@` surface line (dollar_surface_text); every other `$` line stays a `$` line
# ("$ reverse effaced", "$ (obverse not given)", "$ seal 1" are notes). The forms are those the gold and training texts
# hold (2026-11-28: obverse, reverse, bottom, top, left, edge, "(obverse)", "(reverse)", "(lower edge)", "(bottom
# edge)", "(low edge)", "(curving edge)", "(on edge)"), and the `@`-line names they stand for: an edge named by its
# position is that surface (@bottom, @top, @left, @right), any other edge is "edge", as "@edge" is.
DOLLAR_SURFACE_RE = re.compile(
    r"^\$\s*\(?\s*(?P<name>obverse|reverse|top|bottom|left|right|edge"
    r"|(?:lower|low|bottom|upper|top|left|right|curving|on)\s+edge)\s*\??\s*\)?\s*\??$", re.I)
DOLLAR_SURFACE_NAME = {"lower edge": "bottom", "low edge": "bottom", "bottom edge": "bottom", "upper edge": "top",
                       "top edge": "top", "left edge": "left", "right edge": "right", "curving edge": "edge",
                       "on edge": "edge"}


# Gold parse versions (IDEAS I-260, owner decision 2026-11-28): how parse() reads a gold text, recorded as "gold_parse"
# in every summary.json score_run writes, so that numbers scored under two parses are never compared unknowingly
# (goldcheck.gold_parse_mismatch; paired_ci.py and read_diff.py stop on it). A summary.json without the field was scored
# under v0. v0: `$ obverse` / `$ reverse` lines are `$` lines (a text that writes its surfaces so is all obverse);
# v1 (2026-11-28): they are surface lines in a text with no `@` surface line. The two differ only on texts
# dollar_surface_text names, and there only in the surfaces of lines and `$` lines (sign-level pooled counts are the
# same: 4fd99a9e0e:scripts/studies/dollar_surface_audit.py). v2 (the default since 2026-11-29; IDEAS I-073, FINDINGS §86 items 110
# and 111): v1, and the ATF punctuation that was still read as a sign is punctuation (punct_v2, PUNCT_V2): the Amarna
# red verse point `:r:` (it was a visible sign R: 208 in the MB release's P270855, 2 in mb-test2v2's P270863), eBL's
# WordOmitted `ø` (no sign written: it was a sign Ø) and the GDL / eBL separators `·` and `•`. v1 and v2 differ only on
# texts with such punctuation in a text line, and there in their signs. v3 (the default since 2026-11-29; IDEAS I-270, owner decision):
# v2, and the notation still read as signs is not (notation_v3, tokenize): a `/` alternative keeps its first reading
# (KI/DI was one sign "KI/DI"; 20/30; eBL's 15/iš), an omitted `<X>` inside a qualifier, a "(" before a bracket, a lone `)`
# or `\` make no sign, and a corrected sign with a lower-case clay reading (tu!(t,u)) is that sign. v2 and v3 differ
# only on texts with such notation in a text line, and there in their signs. v4 (the default since 2026-12-02; IDEAS I-400): v3,
# and a sign modifier written after a determinative's closing brace belongs to the determinative's last sign
# (modifier_v4, DETACHED_MODIFIER): `{disz}@t` is the determinative DISZ@T, as `{disz@t}` is (v3 read a determinative
# DISZ and a visible sign "@T": 5 in mc-ob-val2's P387611). v3 and v4 differ only on texts with such a modifier
# in a text line, and there in their signs. Which texts two versions read otherwise: parse_differs.
# v5 (the default since 2026-12-06; IDEAS I-509, owner decision, I-524): v4, and a count of 10-59 with the
# unit disz is written as its tens and units (numeral_v5, split_tens): eBL's bare `35` (tokenized 35(disz), one sign
# with no OGSL glyph) is `3(u) 5(disz)`, the two signs CDLI writes and the clay shows. Counts of 60 and more stay one
# sign (their notation depends on the period: 1(gesz2), 1(disz) for 60, me for 100). v4 and v5 differ only on texts
# with such a count in a text line, and there in their signs. v6 (IDEAS I-541, owner decision D4 of 2026-12-05; not the
# default yet: GOLD_PARSE and the recipe flip together after the rescore gate and a fresh review): v5, and a sexagesimal
# place-value number is its places' numeral signs, in order (numeral_v6, tokenoptions.split_place_value): `1,40` (one
# sign "1,40" with no OGSL glyph through v5) is 1(disz) 4(u), `12,20` is 1(u) 2(disz) 2(u); a place 0 writes no sign,
# an x place is one X; the number keeps its brackets and flags on each sign and stays one word. @c numerals are no
# change: tokenize already keeps them as their own classes (2(ban2@c) is 2(BAN2@C)). v5 and v6 differ only on texts
# with such a number in a text line, and there in their signs. v7 (IDEAS I-541's single numeral design with I-549 and
# I-551, owner 2026-12-11; not the default: notebook/findings/records/2026-12-13_i541-numeral-design.md): v6, and
# numeral_v7's rules (tokenoptions.V7_RULES): a count of 60-3599 disz is its two places (150 -> 2(disz) 3(u)); n(pi)
# and n(gur) are the count and the unit's sign; a numeral is named by its OSL glyph (1(disz), 1(barig) and disz are
# DISZ; 2(u) and man |U.U|); a reading OSL's index sends to a sign that does not list it is named by the sign entry
# that does (hi HI, ku4 KU4, amar AMAR; entry_names); a bare emendation X! is read as x. v6 and v7 differ on most
# texts with a numeral, since the numerals' names change (parse_differs names them with the sign list).
GOLD_PARSES = {"v0": {"dollar_surfaces": False, "punct_v2": False, "notation_v3": False, "modifier_v4": False,
                      "numeral_v5": False, "numeral_v6": False, "numeral_v7": False},
               "v1": {"dollar_surfaces": True, "punct_v2": False, "notation_v3": False, "modifier_v4": False,
                      "numeral_v5": False, "numeral_v6": False, "numeral_v7": False},
               "v2": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": False, "modifier_v4": False,
                      "numeral_v5": False, "numeral_v6": False, "numeral_v7": False},
               "v3": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": True, "modifier_v4": False,
                      "numeral_v5": False, "numeral_v6": False, "numeral_v7": False},
               "v4": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": True, "modifier_v4": True,
                      "numeral_v5": False, "numeral_v6": False, "numeral_v7": False},
               "v5": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": True, "modifier_v4": True,
                      "numeral_v5": True, "numeral_v6": False, "numeral_v7": False},
               "v6": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": True, "modifier_v4": True,
                      "numeral_v5": True, "numeral_v6": True, "numeral_v7": False},
               "v7": {"dollar_surfaces": True, "punct_v2": True, "notation_v3": True, "modifier_v4": True,
                      "numeral_v5": True, "numeral_v6": True, "numeral_v7": True}}
GOLD_PARSE = "v5"


def gold_parse_options(version: str) -> dict:
    """parse() keyword arguments of a gold parse version ("v0" ... "v7"); an unknown version stops (rule 4)."""
    if version not in GOLD_PARSES:
        raise ValueError(f"gold parse {version!r}: not a version ({', '.join(GOLD_PARSES)})")
    return dict(GOLD_PARSES[version])


def parse_differs(atf: str, a: str, b: str) -> bool:
    """Whether gold parse versions A and B read this text differently: dollar_surfaces, when they differ on it and it
    is a dollar_surface_text; tokenize's options (the others), when a text line tokenizes otherwise under A's options
    than under B's (lines_read_otherwise; a form in a `$` or `#` line changes nothing). Read from the text alone,
    without naming signs (no OSL needed): a line whose readings agree names the same signs, except across numeral_v7,
    which renames signs (its glyph and entry rules): then the signs are named, with the sign list."""
    oa, ob = gold_parse_options(a), gold_parse_options(b)
    return ((oa["dollar_surfaces"] != ob["dollar_surfaces"] and dollar_surface_text(atf))
            or lines_read_otherwise(atf, a, b) > 0)


_NOT_TEXT = ("$", "#", "@", "&", ">>", "//")


def _count_text_lines(atf: str, differs: Callable[[str], object]) -> int:
    """The number of text lines (match_line; not `$`, `#`, `@`, `&`, `>>` or `//` lines) whose body DIFFERS."""
    n = 0
    for raw in atf.splitlines():
        s = raw.strip().lstrip("﻿")
        if s and not s.startswith(_NOT_TEXT):
            m = match_line(s)
            n += bool(m and differs(m[1]))
    return n


def lines_read_otherwise(atf: str, a: str, b: str) -> int:
    """The number of text lines that tokenize reads otherwise under gold parse version A's options than under B's
    (signs left unnamed: no OSL needed; across numeral_v7 named, since v7 renames signs whose readings agree). Every
    text line is tokenized both ways, with no filter on the characters it holds: the filters it replaces (I-400's
    review) missed bracket debris v3 drops (`ku ]|*`, v2 'KU' '|', v3 'KU') and an alternative after a modifier
    (`{disz}@t/x`)."""
    ta, tb = ({k: v for k, v in gold_parse_options(x).items() if k != "dollar_surfaces"} for x in (a, b))
    return 0 if ta == tb else _count_text_lines(
        atf, lambda body: tokenize(body, ta["numeral_v7"] != tb["numeral_v7"], **ta)
        != tokenize(body, ta["numeral_v7"] != tb["numeral_v7"], **tb))


# A sign modifier (@t tenu, @g gunu, @90 rotated ...; IDEAS I-400) written after the closing brace of a determinative:
# `{disz}@t`. In ATF (Oracc GDL) a modifier is part of a grapheme, written directly after it (the OGSL sign DIŠ@t, value
# diš@t: data/ref/ogsl, "mods" [{"b": "DIŠ"}, {"m": "t"}]); a brace is no grapheme, so the modifier belongs to the
# determinative's last sign: `{disz@t}`. Before (gold parse v0-v3) _word_signs split the word at the brace and read
# "@t" as a sign of its own, a visible "@T" after the determinative DISZ. Flags between the brace and the modifier go
# with it, after it as on any sign (`{disz}#@t` -> `{disz@t#}`). The modifiers are those OGSL's sign list uses (its
# "mods": c d f g h k l n r s t v z and the rotations 90, 180, 270), so eBL markup such as `@akk{AK}@i{a}` in a
# translation is never one. Not touched: a modifier after a number's closing parenthesis (`4(disz@c)@v` is OGSL's
# LIMMU, `3(u@c)@v` a form; one sign, as written) or after a compound's closing bar (`|DUGxASZ|@v`, one sign). Left as
# v3 reads it, for want of a reference: a modifier after a qualifier's parenthesis (`szitax(|KAK.GISZ|)@90`, one token
# 'SZITAX(|KAK.GISZ|)@90'; OGSL lists no such form, and the CDLI corpus holds one, P212531, in no set). Flags after
# the modifier stay with it (`{disz}@t#` -> `{disz@t#}`). Refused, so read as v3 reads them (none in any gold, corpus or
# training text; tests/scoring/test_atf.py's gold notation test names any that comes): a determinative not ending in a letter
# or digit (`{(he-pi2)}@t`, `[{disz]}@t`), a bracket between brace and modifier (`[{disz}]@t`, `{disz}]@t`), an
# upper-case modifier (`{disz}@T`: GDL writes modifiers in lower case) and a modifier followed by anything but a sign
# boundary (a space, `- . : , + [ ] < > { )`, the end): `{disz}@t/x` (an alternative), `{disz}@t(x)` (a qualifier).
DETACHED_MODIFIER = re.compile(r"(\{[^{}]*[A-Za-z0-9])\}([#?!*]*)((?:@(?:[cdfghklnrstvz]|90|180|270))+)([#?!*]*)"
                               r"(?=[\s\-.:,+\[\]<>{)]|$)")


def attach_modifiers(body: str) -> str:
    """BODY with each modifier written after a determinative's closing brace moved inside it, onto the
    determinative's last sign (gold parse v4, DETACHED_MODIFIER): `{disz}@t` -> `{disz@t}`, `[{disz}@t]` ->
    `[{disz@t}]`, `{disz}#@t` -> `{disz@t#}`, `{disz}@t?` -> `{disz@t?}`."""
    return DETACHED_MODIFIER.sub(r"\1\3\2\4}", body)


def signs_differ(atf: str, a: str, b: str) -> bool:
    """Whether gold parse versions A and B give this text other signs (each line's signs, their status and
    determinative flag, in order; surfaces and labels aside): v0 and v1 never do (only surfaces move), v1 and v2 do
    on a text whose punctuation v1 read as signs, v2 and v3 on a text with notation v2 read as signs, v3 and v4 on a
    text with a modifier after a determinative.
    python -m cuneiform.gold_rescore lets sign-level scores move only on such tablets."""
    if not parse_differs(atf, a, b):
        return False
    sig = lambda t: [[(s.reading, s.sign, s.status, s.det) for s in ln.signs] for ln in t.lines]  # noqa: E731
    return sig(parse(atf, **gold_parse_options(a))) != sig(parse(atf, **gold_parse_options(b)))


def dollar_surface(s: str) -> str | None:
    """The surface a stripped `$` line names when it is only a surface name ("$ obverse" -> "obverse", "$ (lower edge)"
    -> "bottom"), else None. parse() reads it as a surface line only in a text with no `@` surface line."""
    m = DOLLAR_SURFACE_RE.match(s)
    if not m:
        return None
    name = " ".join(m.group("name").lower().split())
    return DOLLAR_SURFACE_NAME.get(name, name)


def has_surface_lines(atf: str) -> bool:
    """Whether the text names a surface with an `@` line (@obverse, @reverse, an edge, @seal, @envelope, @face,
    @surface, @case; "@obverse?" too). Not @tablet, @object or @column: they name no surface."""
    for raw in atf.splitlines():
        s = raw.strip().lstrip("\ufeff")
        if s.startswith("@"):
            w = s[1:].split()
            if w and w[0].lower().rstrip("?") in SURFACES | {"case"}:
                return True
    return False


def dollar_surface_text(atf: str) -> bool:
    """A text whose surfaces are written as `$` lines: it has a surface-name `$` line and no `@` surface line
    (parse reads those `$` lines as surface lines; IDEAS I-260)."""
    return not has_surface_lines(atf) and any(
        dollar_surface(ln.strip()) for ln in atf.splitlines() if ln.lstrip().startswith("$"))


# Labels in one token, written without spaces and ending in "." (IDEAS I-226, 2026-11-27). Before, the parser read only
# labels that start with a digit, so it dropped lines of unknown position ("x.", "x.1.", "x+1.", "x1.", eBL's "a+1." /
# "A+1'.": 2 NB eBL test fragments and 1 MB Kassite val tablet lost 45 gold lines), double primes
# ("1\"."), capital or nested suffixes ("86A.", "1a1b."), letter labels ("a.", "b001.", "A1.", "g024'."), an uncertain
# label ("2?."), "N+N." and garbled labels ("!.", "'.", "`2.", "12;.", "4-."), and it MIS-READ nested case labels: "1.a."
# was label 1 with a sign "a" at the start of its text (8,178 lines of the 2022 corpus, mostly proto-cuneiform). A
# label is one or more segments joined by "." (1.a, x.1, 2.A); a composite "A12=B3=12." / "28a:506." / "3'/4'." keeps
# its first label, like LINE_RE. Lines of unknown position keep their order in the text (the scorer aligns lines in
# text order within a surface; the label is only their name). Not text lines, and still not parsed: "||A 12" (a
# parallel), "=: AN ZA7" (sign order), dated "entered by" notes, unlabelled continuation lines.
_PRIME = r"(?:['\"′ʹ’‘´]|\?)*"
_SEG = (r"(?:\d+(?:[A-Za-z]+\d*)*(?:\+\d+)?" + _PRIME +           # 12, 86A, 1a1b1, 15+1, 3?', 1"
        r"|[A-Za-z]\+\d+[a-z]?" + _PRIME +                         # x+1, eBL's a+1 / A+1' (lines after a break)
        r"|x" + _PRIME +                                           # x, x'
        r"|[A-Za-z]{1,2}\d+[A-Za-z]?" + _PRIME +                   # b001, A1, I01, g024', b023a, x1
        r"|[A-Za-z])")                                             # a, b, p (lexical sub-lines), the A of 2.A
_TOKEN_LABEL_RE = re.compile(r"^(?P<label>" + _SEG + r"(?:\." + _SEG + r")*)(?:[=:/]" + _SEG + r")*\.$")
_GARBLED_LABEL_RE = re.compile(r"^(?P<label>[`'!]{0,2}\d*(?:'\d+)?['\"]?[;\-]?'?)[.,]$")   # !. !'. '. `2. '4. 1'1. 12;. 4-.
_COMMA_LABEL_RE = re.compile(r"^(?P<label>\d+'?),$")                                        # "2, dub-[sar]"
_RANGE_NESTED_RE = re.compile(r"^(?P<start>\d+[a-z']*)-(?P<end>\d+)[a-z']*(?P<sub>(?:\." + _SEG + r")+)\.$")   # 6-7.a.


def unknown_position(label: str) -> bool:
    """Is this the label of a line whose place on the tablet is not known ("x", "x.1", "x+2", "x1")? A text whose lines
    are all such is an excerpt (mostly an OB date formula, IDEAS I-226): no face crop can be scaled by its lines."""
    return bool(re.fullmatch(r"x(?:[.+]?\d+)?['\"?]*", label))


def match_label_token(tok: str) -> str | None:
    """The label of a line's first whitespace-free token when it is a whole label ("12.", "x.1.", "86A.", "1.a."), else
    None. Prime marks are kept as written; parse() strips a final "'" as it always has."""
    tok = re.sub("[’‘´′ʹ]", "'", tok)
    m = _TOKEN_LABEL_RE.match(tok) or _COMMA_LABEL_RE.match(tok)
    if m:
        return m.group("label")
    m = _GARBLED_LABEL_RE.match(tok)
    if m and m.group("label") and re.search(r"[0-9!'`]", m.group("label")):
        return m.group("label")
    return None


def match_line(s: str) -> tuple[str, str, str | None] | None:
    """(label, body, range end or None) of a text line, else None (a comment, a heading, an unlabelled line). `s` is
    a stripped line that is not a `$`, `#`, `@`, `&`, `>>` or `//` line."""
    s = s.lstrip("\ufeff").strip()
    if not s:                                    # a line holding only a byte-order mark (P263141, P010663)
        return None
    tok, *more = s.split(None, 1)
    lab = match_label_token(tok)
    if lab is not None:
        return lab, more[0] if more else "", None
    m = _RANGE_NESTED_RE.match(re.sub("[’‘´′ʹ]", "'", tok))
    if m:                                        # "6-7.a.": a sub-line of a range line, not label 6 with a sign "a"
        return m.group("start") + m.group("sub"), more[0] if more else "", m.group("end")
    head, dot, rest = s.partition(".")           # a typographic apostrophe in the LABEL (1’.) only, never the text
    m = LINE_RE.match(re.sub("[’‘´′ʹ]", "'", head) + dot + rest)
    if not m:
        m = LINE_LOOSE_RE.match(re.sub(r"^(\s*[0-9]+[a-z]*)[’‘´′ʹ]", r"\1'", s))
        if m and LOOSE_COMMENT_RE.search(m.group("body")):
            m = None                            # "4 blank space": a comment that lost its "$", not a text line
    if not m:
        return None
    return m.group("label"), m.group("body"), m.groupdict().get("end")


# In a generated draft, the envelope can be a second photograph even if the tablet yielded no signs.
SEPARATE_ENVELOPE = "# Reader: envelope surfaces refer to a separate photograph."


def parse(atf: str, pid: str = "", dollar_surfaces: bool = True, **versions: bool) -> Text:
    """The text's lines, `$` lines, translations and column heads. Text before any surface line is the obverse.
    dollar_surfaces (default True, gold parse v1, GOLD_PARSE): in a text with no `@` surface line, a `$` line that is
    only a surface name ("$ obverse", "$ reverse", "$ (lower edge)": dollar_surface) is read as that surface line, not
    kept as a `$` line (IDEAS I-260, FINDINGS §86 item 106). dollar_surfaces=False is the old reading (gold parse v0,
    until 2026-11-28): a text that writes its surfaces as `$` lines is all obverse. The re-score audit
    (4fd99a9e0e:scripts/studies/dollar_surface_audit.py) left every sign-level count unchanged, but the reading-level matches of
    one nb-ebl-test tablet (the gold's edge lines are scored after its reverse) and the readable recall and line-count
    error of every run that read one of the 5 golds it changes move: score_run records the version it scored under
    (summary.json "gold_parse").
    VERSIONS, tokenize's gold parse options, passed to it (an unknown one stops there: TypeError):
    punct_v2 (default True, gold parse v2): the punctuation PUNCT_V2 names (the Amarna red verse point `:r:`, eBL's
    WordOmitted `ø`, `·`, `•`) is not a sign (tokenize); punct_v2=False is gold parse v0 / v1's reading, where `:r:`
    was a visible sign R and `ø` a sign Ø.
    notation_v3 (default True, gold parse v3; IDEAS I-270): alternatives, bracket debris and lower-case corrections are
    read as tokenize says (notation_v3); False is gold parse v0-v2.
    modifier_v4 (default True, gold parse v4; IDEAS I-400): a modifier after a determinative's closing brace is part of
    the determinative's last sign (`{disz}@t` is DISZ@T: attach_modifiers); False is gold parse v0-v3.
    numeral_v5 (default True, gold parse v5; IDEAS I-509, I-524): a count of 10-59 disz is its tens and units
    (split_tens); False is gold parse v0-v4."""
    t = Text(pid=pid)
    surface, column, on_envelope = "obverse", "0", False
    last_key = None
    dollar_as_surface = dollar_surfaces and not has_surface_lines(atf)
    for raw in atf.splitlines():
        line = raw.rstrip()
        s = line.strip().lstrip("\ufeff")
        if not s:
            continue
        if s.startswith("&"):
            m = re.match(r"&(P\d+)", s)
            if m and not t.pid:
                t.pid = m.group(1)
            continue
        if s.startswith("#atf:") and "lang" in s:
            t.lang = s.split("lang", 1)[1].strip()
            continue
        if s.startswith(("#tr.en:", "#tr.en ")):
            if last_key:
                t.translations[last_key] = s.split(":", 1)[1].strip() if ":" in s else s[6:].strip()
            continue
        if s.startswith("$"):
            ds = dollar_surface(s) if dollar_as_surface else None
            if ds:                                  # "$ reverse" in a text with no @ surface line: a surface line
                surface, column = ds, "0"
                continue
            t.dollars.append(Dollar(surface, column, len(t.lines), s))
            continue
        if s.startswith(("#", ">>", "//")):
            continue
        if s.startswith("@"):
            w = s[1:].split()
            if not w:
                continue
            kw = w[0].lower().rstrip("?")             # "@envelope?" is still an envelope
            if kw == "case":                        # "@case" (6 corpus texts, e.g. P305753): its own lines are the
                surface, column = "envelope", "0"   # envelope's; it does not switch what follows, which is the tablet
                continue
            if kw == "tablet":                      # back on the tablet after an @envelope section
                on_envelope = False
                surface, column = "obverse", "0"
            elif kw in SURFACES:
                surface = kw if kw not in ("edge",) else " ".join(w[:2]).lower()
                if kw in ("left", "right", "top", "bottom"):
                    surface = kw
                if kw == "envelope":
                    on_envelope = True
                elif on_envelope:
                    # surfaces of the envelope, not of the tablet (§86 item 11): until 2026-11-24 they were parsed as
                    # the tablet's obverse/reverse, which put envelope text into the tablet's gold and training targets
                    surface = "envelope " + surface
                column = "0"
            elif kw == "column":
                column = (w[1] if len(w) > 1 else "0").rstrip("'")
                t.column_heads.setdefault(surface, set()).add(column)
            continue
        m = match_line(s)
        if not m:
            continue
        label, body, end = m
        start = int(re.findall(r"^[0-9]+", label)[0]) if end else 0    # a range label always starts with digits
        span = int(end) - start + 1 if end and int(end) > start else 1
        toks = tokenize(body, **versions)
        if span > 1 and not toks:                   # "1'-8'. ($ traces $)": a comment over a range, not a line
            continue
        ln = Line(surface, column, label.rstrip("'") or "x", body, toks, span=span)   # "'." names no line: "x"
        t.lines.append(ln)
        last_key = ln.key
    # An object that is only an envelope (no tablet text, or `@tablet` with only `$ (enclosed in envelope)`): the photo
    # is the envelope, so its surfaces are the object's own obverse/reverse (review of the envelope fix, 2026-11-24)
    if (t.lines and all(ln.surface.startswith("envelope") or ln.surface == "seal" for ln in t.lines)
            and SEPARATE_ENVELOPE not in atf.splitlines()):
        def own(sf: str) -> str:                    # an envelope surface named as the object's own
            return sf[len("envelope "):] if sf.startswith("envelope ") else ("obverse" if sf == "envelope" else sf)
        for ln in t.lines:
            ln.surface = own(ln.surface)
        # translations are keyed by the line key at parse time
        t.translations = {own(k.split("|", 1)[0]) + "|" + k.split("|", 1)[1]: v for k, v in t.translations.items()}
        for d in t.dollars:                         # the same renaming for the `$` lines (I-209)
            d.surface = own(d.surface)
        heads = {}
        for sf, cs in t.column_heads.items():
            heads.setdefault(own(sf), set()).update(cs)
        t.column_heads = heads
    return t


def face_columns(t: Text) -> dict[str, int]:
    """{face: number of columns} for the tablet's obverse and reverse (those with a text line or an `@column` line): the
    distinct column numbers its `@column` lines name, counting columns with no readable line (`@column 2` / `$ broken`),
    and at least 1. Not the envelope's faces, edges, seals, nor a prism's or cone's `@surface` / `@face`. Text before
    any surface line is the obverse (OB texts with no `@obverse` line). Lines before the face's first `@column` line
    are its column 1 when no column 1 is named (`1. ...` then `@column 2`, P227761); a face whose only named column is
    one (`@column 1` on a fragment where one column survives, P223393) is one column to read. Before 2026-11-26 the
    layout tests counted `@column` anywhere, so a seal or an edge in columns made a single-column tablet
    "multi-column" (IDEAS I-206)."""
    out = {}
    for sf in ("obverse", "reverse"):
        cols = {ln.column for ln in t.lines if ln.surface == sf} | t.column_heads.get(sf, set())
        if not cols:
            continue
        named = cols - {"0"}
        if "0" in cols and named and "1" not in named:
            named |= {"1"}
        out[sf] = max(1, len(named))
    return out


def multi_column_faces(t: Text) -> bool:
    """Is the obverse or the reverse written in two or more columns (face_columns)? The layout label of the
    measurement code (metrics/by_genre.py, the registry, coverage_table.py). Unlike faces_have_columns, a face with a
    single `@column 1` line (eBL style, P274244) is single-column, and a face whose other columns are all broken
    (`@column 2` / `$ broken`, P128567) is multi-column."""
    return max(face_columns(t).values(), default=1) >= 2


def faces_have_columns(t: Text, lone_column1_single: bool = False) -> bool:
    """Is the tablet's obverse or reverse written in columns? Only those two faces count: a seal impression, an edge or an
    envelope in columns (`@seal 1` + `@column 2`, `@left` + `@column 1`) leaves the faces single-column. Builders that
    split single- from multi-column tablets use this (IDEAS I-205, FINDINGS §86 item 61): the any-line test they used
    put 938 single-column Ur III and 188 OB training tablets with seal or edge columns in neither set.
    lone_column1_single (IDEAS I-206, decided 2026-11-26 for the face builders): a face whose only named column is
    `@column 1` (mostly a fragment where one column survives, P223393) does not count, so a tablet with no other column
    is single-column. Default False: the test every set before I-207 was built with, under which such a tablet went to
    the column builder and was dropped there ("single-column face of a multi-column tablet")."""
    for sf in ("obverse", "reverse"):
        cols = {ln.column for ln in t.lines if ln.surface == sf} - {"0"}
        if not cols:
            continue
        if lone_column1_single and cols | (t.column_heads.get(sf, set()) - {"0"}) == {"1"}:
            continue
        return True
    return False


_INLINE_COMMENT = re.compile(r"\(?\$[^$]*\$\)?")   # ($ blank space $), also with a lost "(" or ")"
# Punctuation that gold parse v0 / v1 read as a sign (GOLD_PARSES v2, 2026-11-29; IDEAS I-073, FINDINGS §86 item 113):
# the Amarna red verse point `:r:` (GDL's punctuation list; 448 in the 2022 corpus: 399 bare, 26 `:r:?`, 2 `:r:]`, 21
# glued to a word by a hyphen, `:r:-sze-e-ri-i`, `li-ih-:r:?-da-an-ni`; CDLI's Amarna letters P270855, P270856 and
# P270863: the MB release's P270855 with 208 visible, mb-test2v2's P270863 with 2): _word_signs stripped its colons
# and kept "r", a visible sign R. Never inside a sign sequence (a letter or digit on either side: ED "a:b:c" sign
# order). eBL's WordOmitted `ø` (eBL-ATF: no sign is written there; mostly `[ø]`): a sign Ø, visible in nb-ebl-val's
# F.62 and in 13 NB / OB training texts, restored in nb-ebl-test's BM.37293 and others. And GDL's `·` and eBL's `•`
# (metrical feet separator), in no gold or training text on 2026-11-29: a sign named after the character. Every other
# ATF divider (`:` `:'` `:"` `:.` `::` `/` `/(P2)` `*` `*(X)` `|` `;` eBL's `:?`) was already dropped (_NOT_SIGN,
# _word_signs). Not punctuation, and not changed here: `/` between alternative readings inside a word (KI/DI, one sign
# named KI/DI; IDEAS I-269).
PUNCT_V2 = re.compile(r"(?<![A-Za-z0-9|]):r:[#?!*]*(?![A-Za-z0-9(])|[·•øØ]")


def punct_v2_text(atf: str) -> bool:
    """A text holding punctuation that gold parse v2 reads as punctuation and v0 / v1 as signs (PUNCT_V2), anywhere
    in it, comment lines too (punct_v2_lines: only in its text lines, where the parses differ). Searched after NFC, as
    tokenize reads it (to_ascii: the Greek ano teleia U+0387 is `·` then)."""
    return bool(PUNCT_V2.search(unicodedata.normalize("NFC", atf)))


def punct_v2_lines(atf: str) -> int:
    """The number of text lines (match_line; not `$`, `#`, `@`, `&`, `>>` or `//` lines) whose body holds PUNCT_V2's
    punctuation outside an inline comment ($ ... $): the lines gold parse v2 reads differently from v0 / v1."""
    if not punct_v2_text(atf):
        return 0
    return _count_text_lines(atf, lambda b: PUNCT_V2.search(_INLINE_COMMENT.sub(" ", to_ascii(b))))
# Notation that is not a sign (Oracc ATF primer, inline tutorial and "ATF Lexical Conventions"; eBL ATF spec).
# Every one of these is a whole word (ATF requires spaces around them); before 2026-11-25 each became a sign token
# in gold and in training targets ("=" 1,037 and "%a" 1,114 times in data/gold, "&" in lexical tables, ...).
_NOT_SIGN = re.compile(r"""^(?:
      [=~"^,;|@&]+\d*      # lexical column markers (= equivalent, " pronunciation, ~ sign, | sign name, ^ word,
                           # @ contained signs), field separator ',', column separator '&' / '&2' (cell spanning 2
                           # columns), eBL line break '|', stray ';'. NB '"' is the pronunciation marker, not ditto.
    | %\S*                 # language / script shift: %a %s %sux %akk %e %hu %1 ...
    | ,?![a-z]+(?:%\S*)?   # explicit lexical column markers (!pr ,!sg ,!eq ,!eq%a) and eBL protocols (!bs !cm)
    | [/*](?:\(.*\))?[#?!*]*  # word divider '/' or '/(P2)', bullet '*' or '*(disz)#' (punctuation, dropped like ':')
    | :["'.:]?             # colon dividers : :' :" :. ::
    | \$                   # stray '$' of a broken comment
)$""", re.X)
_DOC_GLOSS = re.compile(r"\{\((.*?)\)[#?!]*\}")   # {(he-pi2)}, {(1(u))}: document-oriented gloss, written by the scribe
_GLOSS_BRK_OPEN = re.compile(r"\{([\[\]]+)\(")          # "[... {](he-pi2)}": the break moves out of the gloss
_GLOSS_BRK_CLOSE = re.compile(r"\)[#?!]*([\[\]]+)\}")   # "{(KUR2 KUR2)#[}"
# {{mu-un-du3}} linguistic gloss, {%a la-sa-mu-um} gloss in another language: written on the clay (small script)
_LING_GLOSS = re.compile(r"\{\{(.*?)\}\}|\{(?=%)(.*?)\}")
_INT_OMIT = re.compile(r"<\((.*?)\)>")        # <(...)>: intentional omission, supplied by the editor
_ERASURE = re.compile(r"°[^\\°]*\\([^°]*)°")  # eBL erasure °old\new°: what is written over it
# eBL writes a metrology number with its unit apart: "2 (PI)", "4# (GUR#)" = C-ATF / eBL "2(PI)"
_UNIT_APART = re.compile(r"(?<![\w(.])(\d+)([#?!]*)\s+\((pi|gur|ban2|barig)([#?!]*)\)", re.I)


def token_sign(tok: str) -> str | None:
    """The sign of one written token, named exactly as the tokenizer names it in gold and targets: a reading (udu ->
    LU), a sign name, a qualified value (kux(DU) -> DU, not OSL's TU), a compound in OSL's spelling (|KAxGAR| ->
    |KA×GAR|) or a number (3(disz) -> 3(DISZ)); flags are dropped. None when the token is not exactly one sign
    (a word a-na, a gap). For the viewer search and the corpus drafts (IDEAS I-198)."""
    signs = [t for t in tokenize(to_ascii(tok.strip())) if isinstance(t, Sign)]
    return signs[0].sign if len(signs) == 1 else None


# Gold parse v3 (IDEAS I-270, owner decision 2026-11-29): notation still read as signs. `/` between alternative readings
# inside a word (KI/DI, um/rit/dub, 4(u)/5(u), {d}iszkur/X: one sign named "KI/DI" that no reader can ever write)
# keeps the first reading, as ebl_to_cdli always did for eBL; so does a number alternative "20/30", "15/20(disz)" (a
# fraction N/M has N and M below 10: 1/2, 5/6) and eBL's number-or-reading "15/iš", "2/a" (a digit, then a reading).
# Not an alternative (_alt_keep): the divider ` / ` (a word of its own) and `/(P2)`; a `/` after a hyphen, a bracket or
# `@` (`ga-/am3`, `[...]/sza3`, `[5(disz)]/6(disz)`, `@/GABA`: a sign follows); a fraction, `1/2(disz)`, `n/3(disz)`,
# `1(asz@c)/2`, and `2(disz)/3(disz)`, an unflagged disz / asz number over a number (review of item 122).
_ALT_V3 = re.compile(r"(?<=[A-Za-z0-9',)#?!*])/(\|[^|]*\||[^\s\-.{}|\[\]<>()/:@#?!*]+(?:\([^()\s]*\))?)")
_ALT_NUM_V3 = re.compile(r"(?<![\w/(\]])(\d+)/(\d+)(\([^()\s]*\))?(?![\w(/])")
_ALT_NUM_READ_V3 = re.compile(r"(?<![\w/(.\]])(\d+)/(?:\|[^|]*\||[A-Za-z][^\s\-.{}|\[\]<>()/:]*(?:\([^()\s]*\))?)")
_PREV_TOKEN = re.compile(r"[^\s\-.{}\[\]<>/:+_]*$")
_NUM_UNIT = re.compile(r"^[\dn]+\(([^()]*)\)([#?!*]*)$")
# a "(" before a bracket, a determinative or a hyphen opens a presence bracket, not a qualifier: DE3#([{ki})],
# ba(#[{ki})-ke4, szu(-ma) (v2: the sign "DE3(" and a sign ")")
_PRESENCE_V3 = re.compile(r"\([#?!*]*[\[{-]")
# an omitted part `<X>` inside a compound or qualifier is not on the clay: abul!(|<KA2>.GAL|) shows GAL,
# |PA.<TE.SI>| PA, zabala3(<MUSZ3>.UNU#) UNU (v2: the pieces 'abul(|', an omitted KA2 and 'gal|)')
_BARS = re.compile(r"\|[^|\s]*\|")                          # compounds, bars paired left to right
_QUAL_OMIT = re.compile(r"(?<=[A-Za-z0-9!?#*])\((?=[^()\s]*<)[^()\s]*\)")
_OMITTED = re.compile(r"(?<!<)<(?!<)[^<>]*(?<!>)>(?!>)")      # <X>, not the erasure <<X>>


def _alt_keep(body: str, m: re.Match[str]) -> bool:
    """Whether the `/X` that _ALT_V3 matched in BODY is not an alternative (a fraction): after a bare number or n,
    or a number over a number where the first is an unflagged disz / asz count (2(disz)/3(disz)), or X is a bare
    number after a number (1(asz@c)/2)."""
    x = m.group(1)
    prev = _PREV_TOKEN.findall(body[:m.start()])[0]     # search's match: it matches the empty string at the end
    if re.fullmatch(r"[\dn]+", prev):
        return True                              # 1/2(disz), n/3(disz) (20/30 was taken by _ALT_NUM_V3)
    if x[:1].isdigit():
        nu = _NUM_UNIT.match(prev)
        if re.fullmatch(r"\d+", x):
            return bool(nu)                      # 1(asz@c)/2: a fraction of a count
        if nu and not nu.group(2) and re.match(r"(?i)(disz|asz)", nu.group(1)):
            return True                          # 2(disz)/3(disz): a fraction; 3(disz)?/8(disz), 4(u)/5(u) are not
    return False


def _omit_in_sign(m: re.Match[str]) -> str:
    """A compound |...| or a qualifier (...) without its omitted parts <X> (omit_in_sign; the erasure <<X>> stays)."""
    x = m.group(0)
    if not _OMITTED.search(x):
        return x
    bars, inner = x.startswith("|"), x[1:-1]
    inner = _OMITTED.sub("", inner)
    inner = re.sub(r"([.×+&%])[.×+&%]+", r"\1", inner).strip(".×+&%")
    if bars:                                     # one sign left: no compound bars (|GAL| is GAL)
        return f"|{inner}|" if re.search(r"[.×+&%]|[A-Z0-9)]x[A-Z(]", inner) else inner
    return f"({inner})"


def omit_in_sign(body: str) -> str:
    """BODY with the omitted parts of compounds and qualifiers left out (gold parse v3): abul!(|<KA2>.GAL|) ->
    abul!(GAL), |PA.<TE.SI>| -> PA, |<SZE>+GAN2| -> GAN2, zabala3(<MUSZ3>.UNU#) -> zabala3(UNU#)."""
    if "<" not in body:
        return body
    return _QUAL_OMIT.sub(_omit_in_sign, _BARS.sub(_omit_in_sign, body))


def alternatives_first(body: str) -> str:
    """BODY with each `/` alternative dropped and the first reading kept (gold parse v3, _ALT_V3): `KI/DI` -> `KI`,
    `um#/rit#/dub#-mu` -> `um###-mu`, `4(u)#/5(u)#` -> `4(u)##`, `20/30` -> `20`, `15/20(disz)` -> `15(disz)`,
    `15/isz-(tar)` -> `15-(tar)`; fractions (`1/2(disz)`, `5/6`, `n/3(disz)`, `2(disz)/3(disz)`) and the divider
    ` / ` stay (_alt_keep). Flags and brackets around the dropped reading stay."""
    body = _ALT_NUM_V3.sub(lambda m: m.group(1) + (m.group(3) or "") if (min if m.group(3) else max)(
        int(m.group(1)), int(m.group(2))) >= 10 else m.group(0), body)   # 15/20(disz); not 11/2(disz), a mixed number
    body = _ALT_NUM_READ_V3.sub(r"\1", body)
    prev = None
    while prev != body:                          # um/rit/dub: one alternative per pass
        prev = body
        body = _ALT_V3.sub(lambda m, cur=prev: m.group(0) if _alt_keep(cur, m) else "", body)
    return body


def _versioned(body: str, punct_v2: bool, notation_v3: bool, modifier_v4: bool) -> str:
    """The first steps of tokenize, where the gold parse versions differ: ASCII, punctuation (punct_v2), inline
    comments and logogram underscores out, a modifier after a determinative onto it (modifier_v4), alternatives and
    omissions inside a sign (notation_v3)."""
    body = to_ascii(body)
    if punct_v2:
        body = PUNCT_V2.sub(" ", body)
    body = _INLINE_COMMENT.sub(" ", body).replace("_", "")      # "_": Akkadian logogram markers
    if modifier_v4:
        body = attach_modifiers(body)
    return alternatives_first(omit_in_sign(body)) if notation_v3 else body


def tokenize(body: str, named: bool = True, **versions: bool) -> list:
    """Sign and Gap tokens of one line body, each with the index of its word (Sign.word; IDEAS I-350): a word is what
    the walk below reads between two spaces once the clean-up is done (inline comments, punctuation and glosses set
    apart by spaces, a unit written apart joined to its number), so a bracket spanning words moves no boundary
    (`[a-na be]-li2`: two words, every sign inside the bracket restored) and `[x]an` is one word of two signs.
    Brackets: [...] restored, <...> omitted, (...) at a word or sign boundary "may be present" (Oracc presence bracket, eBL "perhaps broken away"): restored, so not visible. A bracket inside
    a compound |...|, a qualifier (...) or a determinative {...} does not split it: the compound / qualified sign is
    one sign, flagged damaged; a determinative is closed and reopened around the bracket.
    VERSIONS: the gold parse options, keywords of tokenoptions.options with its defaults (an unknown one stops:
    TypeError):
    punct_v2 (default True, gold parse v2): PUNCT_V2's punctuation (`:r:`, `ø`, `·`, `•`) is a word break, not a
    sign; False is gold parse v0 / v1, where `:r:` was the sign R and `ø` the sign Ø.
    notation_v3 (default True, gold parse v3; IDEAS I-270): alternatives keep their first reading (alternatives_first);
    an omitted part `<X>` inside a compound or qualifier is left out of it (omit_in_sign: abul!(|<KA2>.GAL|) is GAL,
    not 'abul(|', a KA2 and 'gal|)'; any other `<` `>` inside a sign is dropped);
    a "(" before `[` `{` `-` opens a presence bracket (_PRESENCE_V3); a piece of brackets only (a lone
    `)`, a backslash) is no sign, and a backslash at a sign's edge is dropped; a corrected sign with a lower-case or number
    reading (tu!(t,u), 1/3(disz)!(BI)) is the sign on the clay (_make). False is gold parse v0-v2.
    modifier_v4 (default True, gold parse v4; IDEAS I-400): a modifier written after a determinative's closing brace
    is moved onto the determinative's last sign (attach_modifiers: `{disz}@t` is DISZ@T, not a DISZ and a sign "@T").
    False is gold parse v0-v3.
    numeral_v5 (default True, gold parse v5; IDEAS I-509, I-524): a count of 10-59 disz is its tens and units
    (split_tens: 35(disz) and a bare 35 are 3(u) 5(disz)); False is gold parse v0-v4.
    numeral_v6 (default False until GOLD_PARSE is v6; IDEAS I-541, owner D4): a sexagesimal place-value number is its
    places' numeral signs (split_place_value: 1,40 is 1(disz) 4(u), one word); False is gold parse v0-v5.
    named (default True): name each sign (OSL); False leaves the sign as its reading, for parse_differs, which reads
    texts without the sign list."""
    o = {**TO.options(**versions), "named": named}     # _word_signs and _make read "named" too
    body = _versioned(body, o["punct_v2"], o["notation_v3"], o["modifier_v4"])
    body = re.sub(r"<<(.*?)>>", r"\1", body)  # scribal erasure/superfluous: on clay
    body = _ERASURE.sub(r"\1", body)
    body = _GLOSS_BRK_OPEN.sub(r"\1{(", body)
    body = _GLOSS_BRK_CLOSE.sub(r")}\1", body)
    body = _DOC_GLOSS.sub(r" \1 ", body)
    body = _LING_GLOSS.sub(lambda m: f" {m.group(1) or m.group(2)} ", body)
    body = _INT_OMIT.sub(r"<\1>", body)
    body = _UNIT_APART.sub(r"\1(\3)\2\4", body)
    toks: list = []
    in_rest = in_omit = in_maybe = False
    word, i, n = 0, 0, len(body)    # word: the index of the word being read, one more after each space

    def flush(w: str) -> None:
        nonlocal toks
        if w and not _NOT_SIGN.match(w):
            toks += [replace(t, word=word) for t in _word_signs(w, in_rest or in_maybe, in_omit, o)]

    # walk char-by-char to track bracket state across word boundaries
    buf = []
    parens: list[str] = []          # open "(": "p" presence bracket, "q" qualifier / number inside a sign

    def inside_sign() -> bool:
        return buf.count("|") % 2 == 1 or "q" in parens

    def in_det() -> bool:
        w = "".join(buf)
        return w.rfind("{") > w.rfind("}")

    while i < n:
        c = body[i]
        if c in "[]":
            if inside_sign():
                buf.append("#")                       # a break inside one sign: the sign is damaged
            elif in_det():
                flush("".join(buf) + "}"); buf = ["{"]
            else:
                flush("".join(buf)); buf = []
            in_rest = c == "["
        elif c in "<>" and o["notation_v3"] and inside_sign():
            pass                                      # left after omit_in_sign: not an omission (v3)
        elif c == "<" and not body.startswith("<<", i):
            flush("".join(buf)); buf = []
            in_omit = True
        elif c == ">":
            flush("".join(buf)); buf = []
            in_omit = False
        elif c == "(" and buf.count("|") % 2 == 0 and (not buf or buf[-1] in "-.+:{}" or body.startswith("({", i)
                                                        or (o["notation_v3"] and _PRESENCE_V3.match(body, i))):
            if buf and buf[-1] == "{":                # "{(x)}" left by brackets: keep the determinative open
                parens.append("q"); buf.append(c)
            else:
                flush("".join(buf)); buf = []
                parens.append("p"); in_maybe = True
        elif c == "(":
            parens.append("q"); buf.append(c)
        elif c == ")":
            if parens and parens[-1] == "p":
                flush("".join(buf)); buf = []
                parens.pop()
                in_maybe = "p" in parens
            elif parens:
                parens.pop(); buf.append(c)
            # a ")" with no "(" (a typo) is dropped
        elif c.isspace():
            while parens and parens[-1] == "q":       # a qualifier never spans a space
                parens.pop()
            flush("".join(buf)); buf = []
            word += 1
        else:
            buf.append(c)
        i += 1
    flush("".join(buf))
    # merge consecutive gaps
    out = []
    for t in toks:
        if isinstance(t, Gap) and out and isinstance(out[-1], Gap):
            out[-1].last_word = t.word        # the merged gap is written in each word from its word to this one
            continue
        out.extend(TO.split_numerals(t, o, partial(sign_name, v7=True)) if isinstance(t, Sign) else [t])
    return out


_DET_SPLIT = re.compile(r"(\{[^}]*\})")


def _word_signs(w: str, restored: bool, omitted: bool, o: dict) -> list:   # o: tokenize's options, with "named"
    if "..." in w or "…" in w:
        # gap possibly glued to signs: "...-ta", "a-..."
        out = []
        for i, part in enumerate(re.split(r"\.\.\.|…", w)):
            if i:
                out.append(Gap(restored))
            out += _word_signs(part, restored, omitted, o) if part.strip("-.:") else []
        return out
    w = w.strip("-.:")
    if not w:
        return []
    out = []
    for part in _DET_SPLIT.split(w):
        if not part:
            continue
        det = part.startswith("{")
        inner = part.strip("{}").lstrip("+")
        for piece in _split_signs(inner):
            out += _make(piece, restored, omitted, det, o)
    return out


def _split_signs(s: str) -> list[str]:
    """Split on - . + but not inside |...| compounds or (...) numbers."""
    res, cur, depth_p, in_bar = [], "", 0, False
    for c in s:
        if c == "|":
            in_bar = not in_bar
            cur += c
        elif c == "(":
            depth_p += 1; cur += c
        elif c == ")":
            depth_p -= 1; cur += c
        elif c in "-.+:;" and depth_p == 0 and not in_bar:      # ';' (eBL "e3;-ba", CDLI) is no sign
            if cur:
                res.append(cur)
            cur = ""
        else:
            cur += c
    if cur:
        res.append(cur)
    return res


def _make(piece: str, restored: bool, omitted: bool, det: bool, o: dict) -> list:   # o: as _word_signs'
    if piece in ("...", "…"):
        return [Gap(restored)]
    if _NOT_SIGN.match(piece):
        return []                                     # ':"' glued to a word leaves '"'; '%a' after a hyphen
    damaged = "#" in piece
    restored = restored or "°" in piece               # eBL ° flag: no longer visible on the tablet
    p = re.sub(r"[#?!*°]", "", piece)
    p = re.sub(r"\(\s*\)", "", p)
    # sign-name qualification: du3(|...|) or ka!(SAG) -> take what is written on clay
    # The qualifier may be a compound holding parentheses, urumx(|UR2x(A.HA)|) (it used to stay one garbage token
    # 'URUMX(|UR2X(A.HA)|)'). A number is not qualified: "5(BAN2)" (eBL capitals) used to become 5(DISZ).
    # The sign is the qualifier, not OSL's guess for the value (IDEAS I-109: kux(DU) used to become TU, OSL's first
    # sign for kux, 9,500 times in the corpus). A corrected sign ka!(SAG) reads as what is on the clay, SAG.
    # Not a qualifier: a number inside a sign, U4x1(N57) (proto-cuneiform U4 times 1(N57), written without its
    # |...|), which keeps its old treatment (the part before the number, a sign OSL does not know).
    m = re.match(r"^([a-zA-Z,'0-9]+)\((\|.*\||[A-Z][^()]*)\)$", p)
    qual = None
    if m and not re.fullmatch(r"[\dn/]+", m.group(1)):
        p = m.group(1) if not piece.count("!") else m.group(2)
        qual = None if re.search(r"[xX]\d+$", m.group(1)) else m.group(2)
    elif o["notation_v3"] and "!" in piece:
        # v3: a correction whose clay sign is a lower-case reading (eBL tu!(t,u), sza2!(s,a)) or a corrected number
        # (1/3(disz)!(BI), 2/3(disz)!(kingusila)): the sign on the clay, as ka!(SAG) is SAG (v2: one sign "TU(T,U)")
        mc = re.match(r"^(?:[a-zA-Z,'0-9]*[a-zA-Z][a-zA-Z,'0-9]*|[\dn/]+\([^()]+\))"
                      r"\(([a-z][a-z,'0-9]*|[A-Z][^()]*|\|.*\|)\)$", p)
        if mc:
            p = mc.group(1)
            qual = None if p[:1].islower() else p
    if o["notation_v3"]:
        p = p.strip("\\")                             # mesz_\-ia: a stray backslash at a sign's edge
        if re.fullmatch(r"[()\[\]<>{}|]+", p):
            return []                                 # a lone ")" or "\": bracket debris, no sign (v3; ALEPH ' stays)
    if not p:
        return []
    if p.lower() == "x" or (o["numeral_v7"] and "!" in piece and TO.rule_on("emend")   # not renamed by a qualifier:
                            and p == re.sub(r"\(\s*\)", "", re.sub(r"[#?!*°]", "", piece)).strip("\\")):
        # v7 rule emend: a bare emendation X! (no clay sign in parentheses) names no written sign, so it is read as an
        # x is: out of the sign score and the targets (IDEAS I-551, recommendation 6)
        return [Sign("x", "X", "restored" if restored else "unread", det)]
    if re.match(r"^[\dn/]+$", p):  # bare number like "3" in some ATF
        p = p + "(disz)"
    low = p if (p.startswith("|") or re.match(r"^[\dn/]+\(", p)) else p.lower() if not p.isupper() else p
    if re.match(r"^[\dn/]+\(", low):
        low = low.lower()
    status = "omitted" if omitted else "restored" if restored else "damaged" if damaged else "ok"
    reading = low  # capitals = sign name used as reading
    if not o["named"]:
        return [Sign(reading.lower() if not low.startswith("|") else low.upper(), qual or low, status, det)]
    return [Sign(reading.lower() if not low.startswith("|") else low.upper(),
                 # v7: a numeral is named by its glyph after its split (TO.split_numerals), not here
                 sign_name(low, o["numeral_v7"] and not TO.NUMERAL.match(low)) if qual is None else qualifier_sign(qual),
                 status, det)]
