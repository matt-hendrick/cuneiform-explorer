"""The reference texts of evaluation tablets, as the overlap guards read them (IDEAS I-639, F-0334): one version-aware
lookup for the relatives builder (scripts/data/build_guard_tables.py relatives), the pair builder's near-copy screen
(wordpairs.eval_texts) and the word re-screen (wordpairs.today_guards).

An evaluation id can stand for several texts: its gold file (data/gold, as scored), the gold its frozen set file
holds (the held-out sets, I-541 D6's period sets, na-sets, the NB CDLI sets), a declared converter variant of that
gold (a D6 file's "gold_ebl_v2": what converter v2 writes for the joint v7 flip) and a forward version's corrected
gold (evalsets.FORWARD_SETS "gold", IDEAS I-367). A tablet a newer set took over from an older one (D6's moved seeds)
keeps both. Each distinct text is a reference of its own, never joined to another: a guard tests each and unites the
hits by id, naming the reference that hit. Only an id with none of these falls back to an unversioned proxy: the eBL
downloads' text of an eBL fragment (ext/ebl_photos*/texts.jsonl, first file wins, sorted, as the registry), then the
CDLI corpus text the caller names.

coverage() tells a missing reference (no text at all) from one below the near-verbatim test's 3-gram minimum
(copygrams.MIN_GRAMS): the screens skip both, for different reasons. fingerprint() keys a cached screen on every
reference text and its sources, so a new or changed reference recomputes it.

The legacy lookups stay where frozen tables need them: frozen_relatives v5 (build_guard_tables relatives-from-v4) is
rebuilt with the registry's gold (registry.rows.gold_text), byte for byte."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

# v1 (2026-12-14, I-639): gold file, frozen set golds, their declared converter variants, forward corrections; then
# the eBL downloads' text of an eBL fragment, then the corpus text. A new source or order is a new version (it is in
# every fingerprint).
VERSION = "refs1"
GOLD_FILE = "data/gold"
EBL_V2 = "gold_ebl_v2"           # a D6 file's converter-v2 text of a tablet (benchmark/sets/<p>_sets_v1.json)
MISSING, SHORT, SCREENED = "missing", "short", "screened"
_PNUM = re.compile(r"P\d{6}")


class Ref(NamedTuple):
    """One distinct reference text of an evaluation tablet and every source that gives it (in lookup order)."""
    text: str
    sources: tuple[str, ...]


def _norm(text: str) -> str:
    """A text as compared for distinctness: line ends and trailing blanks aside."""
    return "\n".join(ln.rstrip() for ln in text.strip().splitlines())


def _add(out: dict[str, list[Ref]], pid: str, text: str | None, source: str) -> None:
    """Add TEXT (from SOURCE) to PID's references, merged into an equal one; an empty text is none."""
    if text is None or not text.strip():
        return
    refs = out.setdefault(pid, [])
    key = _norm(text)
    for i, r in enumerate(refs):
        if _norm(r.text) == key:
            if source not in r.sources:
                refs[i] = Ref(r.text, (*r.sources, source))
            return
    refs.append(Ref(text, (source,)))


def frozen_texts(frozen_sets: Iterable[tuple[str, str, list[str], str]], bench: Callable[..., Path]
                 ) -> dict[str, list[tuple[str, str]]]:
    """{pid: [(source, text)]} of every frozen set file's gold (FROZEN_SETS: evalsets.frozen_sets(); its files holding
    a "gold" map of texts, found by BENCH: evalsets.bench), its declared converter variants ("gold_ebl_v2") and the
    forward versions' corrected golds (FORWARD_SETS "gold": {code: {pid: correction}}), in frozen_sets order. A source
    is the file's name ("lb_sets_v1.json"), with "#gold_ebl_v2" or "#<set code>" for a variant or a correction. A file
    frozen_sets names that is missing stops. This module imports nothing of the package: the callers pass evalsets'."""
    out: dict[str, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    for _code, _role, _ids, src in frozen_sets:
        name = Path(src).name
        if name in seen or not name.endswith(".json"):
            continue
        seen.add(name)
        d = json.loads(bench(name).read_text(encoding="utf-8"))
        gold = d.get("gold") if isinstance(d, dict) else None
        if not isinstance(gold, dict):
            continue
        for key, v in gold.items():
            if isinstance(v, str):                       # a set file's gold: {pid: ATF}
                out.setdefault(key, []).append((name, v))
            elif isinstance(v, dict):                    # a forward file's corrections: {code: {pid: correction}}
                for pid, fix in v.items():
                    out.setdefault(pid, []).append((f"{name}#{key}", fix["text"]))
            else:
                raise ValueError(f"benchmark/{name}: gold of {key} is neither a text nor corrections")
        for pid, v in (d.get(EBL_V2) or {}).items():
            out.setdefault(pid, []).append((f"{name}#{EBL_V2}", v))
    return out


def ebl_download_texts(data: Path) -> dict[str, str]:
    """{eBL id: C-ATF} of the eBL downloads' texts (DATA/ext/ebl_photos*/texts.jsonl, sorted, first file wins: the
    registry's fallback, registry.rows.gold_text)."""
    out: dict[str, str] = {}
    for f in sorted(data.glob("ext/ebl_photos*/texts.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    r = json.loads(ln)
                    out.setdefault(r["pid"], r["atf"])
    return out


def lookup(ids: Iterable[str], *, gold_dir: Path, frozen: Mapping[str, list[tuple[str, str]]],
           ebl: Callable[[], Mapping[str, str]] | None = None, corpus: tuple[str, Mapping[str, str]] | None = None
           ) -> tuple[dict[str, list[Ref]], list[str]]:
    """({id: its distinct references, in lookup order}, the ids with none) of IDS: the gold file (GOLD_DIR/<id>.atf),
    the frozen texts (FROZEN: frozen_texts()), and for an eBL fragment with no gold file its downloaded text (EBL:
    called once, when such an id needs it; None: not looked up; the registry's gold of it, so a frozen gold never hides
    it); for an id with none of these, the corpus text (CORPUS: (its source name, {id: ATF}); None: not looked up,
    the id is returned as unresolved)."""
    out: dict[str, list[Ref]] = {}
    eb: Mapping[str, str] | None = None
    missing = []
    for p in sorted(set(ids)):
        f = gold_dir / f"{p}.atf"
        if f.exists():
            _add(out, p, f.read_text(encoding="utf-8", errors="replace"), GOLD_FILE)
        for src, text in frozen.get(p, ()):
            _add(out, p, text, src)
        if ebl is not None and not f.exists() and not _PNUM.fullmatch(p):   # the registry's text of it, too
            eb = ebl() if eb is None else eb
            _add(out, p, eb.get(p), "ebl_photos texts.jsonl")
        if p not in out and corpus is not None:
            _add(out, p, corpus[1].get(p), corpus[0])
        if p not in out:
            missing.append(p)
    return out, missing


def keyed(refs: Mapping[str, list[Ref]]) -> dict[str, tuple[str, Ref]]:
    """{screen key: (id, reference)} with one key per distinct reference: the id itself for its first, "<id>~<k>" for
    its k-th (k >= 2), so a screen keyed by id sees exactly the legacy key for an id with one text."""
    out: dict[str, tuple[str, Ref]] = {}
    for p, rs in refs.items():
        if "~" in p:
            raise ValueError(f"{p}: an evaluation id holding '~' cannot be keyed (evalrefs.keyed)")
        for k, r in enumerate(rs, 1):
            out[p if k == 1 else f"{p}~{k}"] = (p, r)
    return out


def base_id(key: str) -> str:
    """The id of a screen key (keyed)."""
    return key.split("~", 1)[0]


def coverage(ids: Iterable[str], refs: Mapping[str, list[Ref]], screened: Callable[[str, str], bool]
             ) -> dict[str, str]:
    """{id: MISSING (no reference text), SHORT (every reference below the screen's minimum: SCREENED(id, text) false)
    or SCREENED (at least one reference the screen tests)} over IDS."""
    out = {}
    for p in sorted(set(ids)):
        rs = refs.get(p) or []
        out[p] = MISSING if not rs else SCREENED if any(screened(p, r.text) for r in rs) else SHORT
    return out


def fingerprint(refs: Mapping[str, list[Ref]]) -> str:
    """SHA-1 over VERSION and every reference text with its sources, by id: a cached screen keyed on it is recomputed
    when a reference is added, removed, reordered or changed."""
    h = hashlib.sha1(VERSION.encode() + b"\0")
    for p in sorted(refs):
        for r in refs[p]:
            h.update(p.encode() + b"\0" + "|".join(r.sources).encode() + b"\0"
                     + r.text.encode("utf-8", "replace") + b"\0")
    return h.hexdigest()
