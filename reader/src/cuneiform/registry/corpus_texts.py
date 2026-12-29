"""Text builders of the registry's corpus coverage view (IDEAS I-238): what each CDLI and eBL text holds (transliteration
extent and languages; the eBL record). registry.py caches what they return (tables corpus_atf, ebl_fragments), joins
them, live, with the photo evidence (photoevidence.py) and the local status into the `corpus` table; `reg.py coverage`
summarises it.

Transliteration (atf_rows, ebl_rows): every text through the scorer's own parser (atf.parse; an eBL text through
atf.ebl_to_cdli first, as NB val's gold): lines are physical lines (a range label counts its span, as the tablets
table's n_lines), signs the signs read (not omitted, not "x"), visible those of them not restored.

Languages (lang_counts): the ATF language tags, counted per word. A text's `#atf: lang X` sets the language of its lines;
an inline shift (`%sux`, `%a`, `%akk`, `%e`, ...) sets it for the rest of that line (each line starts again from the
text's language). Each word (a whitespace token holding a letter other than x, or a digit) counts for the language in
force: sux (sux*, %s, %e, %es, %eg), akk (akk*, %a, and the dialect shifts %sb %ob %mb %nb %na %ma %oa %oakk %eakk
%ur3akk %lb %n), other (any other tag), or untagged (no tag in force: most eBL texts, whose ATF has no `#atf: lang`).
Logograms (`_..._`, upper case) count as the language of their line, not as Sumerian. Inline comments (`($ blank space $)`)
and the punctuation gold parse v2 reads as a word break (atf.PUNCT_V2: `:r:`, `ø`, `·`, `•`) are no words."""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import pandas as pd

from cuneiform import atf as A
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---- languages -----------------------------------------------------------------------------------------------------------
SUX_TAGS = frozenset({"s", "e", "es", "eg", "sux"})
AKK_TAGS = frozenset({"a", "akk", "sb", "ob", "mb", "nb", "na", "ma", "oa", "oakk", "eakk", "ur3akk", "lb", "n"})
_WORDLIKE = re.compile(r"[0-9a-wyzA-WYZšŠṣṢṭṬḫḪŋŊĝĜ]")


def lang_family(tag: str) -> str | None:
    """sux, akk or other for an ATF language tag (`#atf: lang akk-x-stdbab`, an inline `%sux`, `%a`); None for an empty
    one."""
    c = tag.strip().lstrip("%").lower()
    if not c:
        return None
    head = c.split("-")[0]
    if c in SUX_TAGS or head == "sux":
        return "sux"
    if c in AKK_TAGS or head == "akk":
        return "akk"
    return "other"


def lang_counts(atf: str) -> dict:
    """{"words", "sux_words", "akk_words", "other_words"} of a text by its language tags (the module docstring's rule;
    words - the three = untagged)."""
    base = None
    n = {"words": 0, "sux": 0, "akk": 0, "other": 0}
    for raw in atf.splitlines():
        s = raw.strip().lstrip("﻿")
        if s.startswith("#atf:") and "lang" in s:
            base = lang_family(s.split("lang", 1)[1])
            continue
        if not s or s[0] in "&$#@" or s.startswith((">>", "//")):
            continue
        m = A.match_line(s)
        if not m:
            continue
        cur = base
        for w in A._INLINE_COMMENT.sub(" ", A.PUNCT_V2.sub(" ", m[1])).split():   # no comment or punctuation word (I-350)
            if w.startswith("%"):
                cur = lang_family(w)
                continue
            if _WORDLIKE.search(w):
                n["words"] += 1
                if cur:
                    n[cur] += 1
    return {"words": n["words"], "sux_words": n["sux"], "akk_words": n["akk"], "other_words": n["other"]}


def text_counts(pid: str, atf: str, converted: str | None = None) -> dict:
    """lines, signs, visible (the parse of CONVERTED, default ATF), the text's last `#atf: lang` tag and lang_counts
    (of ATF itself: an eBL text's shifts are dropped by the conversion). A text the parser refuses has error set
    (the exception's type and message) and no counts."""
    out = {"lines": None, "signs": None, "visible": None, "atf_lang": None, "error": None, **lang_counts(atf)}
    try:
        t = A.parse(atf if converted is None else converted, pid)
    except Exception as e:                                # noqa: BLE001  (recorded per text: the view shows it)
        out["error"] = f"{type(e).__name__}: {e}"[:200]
        return out
    sg = [s for ln in t.lines for s in ln.signs if s.status != "omitted" and s.reading != "x"]
    out.update(lines=sum(ln.span for ln in t.lines), signs=len(sg), visible=sum(1 for s in sg if s.visible),
               atf_lang=t.lang or None)
    return out


ATF_COLS = ["lines", "signs", "visible", "atf_lang", "words", "sux_words", "akk_words", "other_words", "error"]


def ebl_counts(fid: str, atf: str) -> dict:
    """text_counts of an eBL fragment's ATF (fragment FID) through atf.ebl_to_cdli; a fragment the converter refuses
    has error set and no counts; an empty ATF, no counts."""
    if not atf:
        return dict.fromkeys(ATF_COLS)
    try:
        conv = A.ebl_to_cdli(atf)
    except Exception as e:                                # noqa: BLE001  (recorded per fragment)
        return dict.fromkeys(ATF_COLS) | lang_counts(atf) | {"error": f"ebl_to_cdli {type(e).__name__}: {e}"[:200]}
    return text_counts(fid, atf, conv)


def signs_read(tid: str, atf: str, *, ebl: bool = False) -> int:
    """The signs text TID reads by this module's rule (text_counts' signs; an eBL fragment's through ebl_counts), 0
    for a text the parser or converter refuses, as the corpus table counts it (coalesce(signs, 0)). A text that reads
    none is no transliteration: the corpus table's translit, the release scope (registry.release_scope) and the
    release's editions (release.edited, IDEAS I-696) all apply this one test."""
    return (ebl_counts(tid, atf) if ebl else text_counts(tid, atf))["signs"] or 0


# ---- CDLI ATF ------------------------------------------------------------------------------------------------------------
def iter_texts(path: Path) -> Iterator[tuple[str, str]]:
    """(pid, raw ATF) of a CDLI ATF file in file order: corpus._read_texts' split (a text starts at a line `&P...`; a
    pid seen twice: the later text wins in a dict)."""
    cur, buf = None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("&P"):
                if cur:
                    yield cur, "".join(buf)
                m = re.match(r"&(P\d+)", line)
                cur = m.group(1) if m else None
                buf = [line]
            elif cur:
                buf.append(line)
    if cur:
        yield cur, "".join(buf)


def bucket_of(pid: str, buckets: int) -> int:
    return zlib.crc32(pid.encode("utf-8")) % buckets


def atf_rows(snapshot: str, path: str, bucket: int, buckets: int) -> tuple[dict, list]:
    """corpus_atf rows of the texts of one snapshot's ATF file in one bucket (bucket_of): a worker reads the file and
    parses only its share."""
    texts = {p: t for p, t in iter_texts(Path(path)) if bucket_of(p, buckets) == bucket}
    rows = [{"snapshot": snapshot, "pid": p, **text_counts(p, t)} for p, t in sorted(texts.items())]
    return {"corpus_atf": pd.DataFrame(rows, columns=["snapshot", "pid", *ATF_COLS])}, []


# ---- eBL -----------------------------------------------------------------------------------------------------------------
EBL_COLS = ["ebl_id", "cdli", "museum_no", "script_period", "genre", "has_photo", *ATF_COLS, "source"]


def ebl_genre(x: dict) -> str | None:
    """The first genre's first two categories ("CANONICAL > Divination"), as the MB census (I-219) reads them."""
    g = [gg.get("category") or [] for gg in x.get("genres") or []]
    return " > ".join(g[0][:2]) if g and g[0] else None


def ebl_rows(path: str, rel: str) -> tuple[dict, list]:
    """ebl_fragments rows of one eBL file: an export page (data/ext/ebl_api/retrieve_all_*.json, {"fragments": [...]}) or one
    fragment fetched since (data/ext/ebl_api_mb_delta/<id>.json). The text: its ATF through atf.ebl_to_cdli."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    frags = d["fragments"] if "fragments" in d else [d]
    rows = []
    for x in frags:
        i = x.get("_id") or ".".join(v for v in (x["museumNumber"].get(k) for k in ("prefix", "number", "suffix")) if v)
        c = ebl_counts(i, x.get("atf") or "")
        mn = x.get("museumNumber") or {}
        rows.append({"ebl_id": i, "cdli": (x.get("externalNumbers") or {}).get("cdliNumber") or None,
                     "museum_no": ".".join(v for v in (mn.get("prefix"), mn.get("number"), mn.get("suffix")) if v) or None,
                     "script_period": (x.get("script") or {}).get("period") or None, "genre": ebl_genre(x),
                     "has_photo": bool(x.get("hasPhoto")), **c, "source": rel})
    return {"ebl_fragments": pd.DataFrame(rows, columns=EBL_COLS)}, []
