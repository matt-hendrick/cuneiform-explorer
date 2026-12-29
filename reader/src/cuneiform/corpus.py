"""Bulk corpus: a named CDLI snapshot, parsed and indexed.

Snapshots (CDLI_SNAPSHOT, default "2022", so nothing changes unless it is set; IDEAS I-211):
  * "2022"  data/bulk/       the CDLI August 2022 dump (github.com/cdli-gh/data), catalogue dated to 2022-08-21
  * "2026"  data/bulk_2026/  the paged cdli.earth API, November 2026 (python -m cuneiform.cdli_snapshot_build; its SOURCE.txt
            says what was fetched, when, and which dump columns the API cannot fill: date_entered, date_updated
            and translation_source, among others, are empty there; photo_up / lineart_up are the flags "api photo" /
            "api lineart", not the dump's "600ppi <date>" notes, so test them for being non-empty)
Both hold cdli_cat.csv (the dump's columns) and cdliatf_unblocked.atf (the dump's ATF format). A name not in
SNAPSHOTS, or a snapshot whose files are missing, stops the caller (rule 4). Every build that reads the corpus should
record snapshot_name() (Stats and SignLM carry it as .cdli_snapshot; build_signlm, build_face_dataset and
build_line_dataset write it to their outputs).

Provides
  * catalogue()  pid -> {period, genre, language, provenience, designation, ...}
  * texts()      pid -> raw ATF
  * Lexicon / n-gram statistics per stratum, used by constraints, retrieval and
    the language layer. Always exclude evaluation pids (leave-one-out) via `exclude`.
"""

from __future__ import annotations

import csv
import math
import os
import pickle
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from . import atf as A
from . import plainstate as PS
from cuneiform.paths.data_root import data_dir
from .http import ROOT

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet
    from functools import _lru_cache_wrapper

# under the data root (CUNEIFORM_DATA, else this checkout's data/; IDEAS I-326), taken at import (DATA;
# evalsets.use_data_root moves it): a worktree holds no snapshot
DATA = data_dir()
SNAPSHOT_DIRS = {"2022": "bulk", "2026": "bulk_2026"}
SNAPSHOTS: dict[str, Path] = {k: DATA / v for k, v in SNAPSHOT_DIRS.items()}
DEFAULT_SNAPSHOT = "2022"
CACHE = DATA / "derived"
CAT_FILE, ATF_FILE = "cdli_cat.csv", "cdliatf_unblocked.atf"


def snapshot_name(name: str | None = None) -> str:
    """The snapshot to read: `name`, else $CDLI_SNAPSHOT, else "2022". An unknown name stops the caller."""
    n = name or os.environ.get("CDLI_SNAPSHOT") or DEFAULT_SNAPSHOT
    if n not in SNAPSHOTS:
        raise ValueError(f"unknown CDLI snapshot {n!r} (CDLI_SNAPSHOT): known {sorted(SNAPSHOTS)}")
    return n


def snapshot_dir(name: str | None = None) -> Path:
    """The directory of a snapshot; stops if it lacks the catalogue or the ATF file (no fallback to another one)."""
    n = snapshot_name(name)
    d = SNAPSHOTS[n]
    missing = [f for f in (CAT_FILE, ATF_FILE) if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"CDLI snapshot {n!r} at {d} lacks {', '.join(missing)}"
                                + (" (build it: python -m cuneiform.cdli_snapshot_build)" if n != DEFAULT_SNAPSHOT else ""))
    return d


def snapshot_record(name: str | None = None) -> dict[str, str]:
    """What a build records about the corpus it read: {"cdli_snapshot": name, "cdli_dir": path}."""
    n = snapshot_name(name)
    return {"cdli_snapshot": n, "cdli_dir": _recorded(SNAPSHOTS[n])}


def _recorded(d: Path) -> str:
    """D as a build records it: data/... under the data root (DATA), else relative to this checkout, else as it is."""
    for base, pre in ((DATA, "data/"), (ROOT, "")):
        if d.is_relative_to(base):
            return pre + d.relative_to(base).as_posix()
    return str(d)


# the snapshot directory at import time (scripts that read cdli_cat.csv themselves); functions resolve it per call
BULK = SNAPSHOTS[snapshot_name()]


def _write_atomic(p: Path, b: bytes) -> None:
    """Write P whole or not at all: two processes building the same cache (parallel tests, pytest -n) never let a
    third read a half-written pickle."""
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(b)
    try:
        os.replace(tmp, p)
    except PermissionError:     # Windows: another process has P open, having just written it from the same source
        tmp.unlink()
        if not p.exists():
            raise


def _cached[T](name: str, kind: str, build: Callable[[Path], T]) -> T:
    """Pickle cache in data/derived: the 2022 dump keeps its historical names (catalogue.pkl, texts.pkl); another
    snapshot's cache is named after it and rebuilt when its source file changes (size or mtime)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    src = SNAPSHOTS[name] / (CAT_FILE if kind == "catalogue" else ATF_FILE)
    if name == DEFAULT_SNAPSHOT and SNAPSHOTS[name] == DATA / SNAPSHOT_DIRS[name]:
        pk = CACHE / f"{kind}.pkl"
        if pk.exists():
            return pickle.loads(pk.read_bytes())
        out = build(src)
        _write_atomic(pk, pickle.dumps(out))
        return out
    pk = CACHE / f"{kind}_{name}.pkl"
    st = src.stat()
    key = (str(src.resolve()), st.st_size, st.st_mtime_ns)   # resolved: a job worktree's data/ is a junction (I-318)
    if pk.exists():
        d = pickle.loads(pk.read_bytes())
        if d.get("key") == key:
            return d["data"]
    out = build(src)
    _write_atomic(pk, pickle.dumps({"key": key, "data": out}))
    return out


def _pid(s: object) -> str:
    try:
        return f"P{int(str(s).lstrip('P')):06d}"
    except ValueError:
        return ""


def _read_catalogue(path: Path) -> dict[str, dict[str, str]]:
    csv.field_size_limit(10**9)
    keep = ("designation", "period", "genre", "subgenre", "language", "provenience",
            "museum_no", "photo_up", "lineart_up", "date_entered", "date_updated",
            "primary_publication", "dates_referenced", "object_preservation", "translation_source",
            "collection", "object_type")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = _pid(r.get("id_text") or r.get("id"))
            if p:
                out[p] = {k: (r.get(k) or "").strip() for k in keep}
                out[p]["period"] = out[p]["period"].split(" (")[0]
    return out


def _read_texts(path: Path) -> dict[str, str]:
    out = {}
    cur, buf = None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("&P"):
                if cur:
                    out[cur] = "".join(buf)
                m = re.match(r"&(P\d+)", line)
                cur = m.group(1) if m else None
                buf = [line]
            elif cur:
                buf.append(line)
    if cur:
        out[cur] = "".join(buf)
    return out


@lru_cache(maxsize=2)
def _catalogue(name: str) -> dict[str, dict[str, str]]:
    snapshot_dir(name)
    return _cached(name, "catalogue", _read_catalogue)


@lru_cache(maxsize=2)
def _texts(name: str) -> dict[str, str]:
    snapshot_dir(name)
    return _cached(name, "texts", _read_texts)


class _PerSnapshot[T]:
    """A table of a snapshot (snapshot_name: None is the default one), loaded once per snapshot name by an lru cache;
    cache_clear() frees what it holds (callers free the memory with C.texts.cache_clear())."""

    def __init__(self, load: _lru_cache_wrapper[T], doc: str) -> None:
        self._load = load
        self.__doc__ = doc

    def __call__(self, snapshot: str | None = None) -> T:
        return self._load(snapshot_name(snapshot))

    def cache_clear(self) -> None:
        self._load.cache_clear()


catalogue = _PerSnapshot(_catalogue, "pid -> catalogue fields of the snapshot (snapshot_name).")
texts = _PerSnapshot(_texts, "pid -> raw ATF of the snapshot (snapshot_name).")


@lru_cache(maxsize=2)
def seal_ids(name: str | None = None) -> dict[str, str]:
    """{pid: CDLI's seal_id} of the snapshot's catalogue rows that carry one (IDEAS I-240's seal markers; the
    catalogue's cache keeps no seal_id, so the file is read here, once per process). A catalogue with no seal_id
    column (the 2022 dump) stops (rule 4)."""
    csv.field_size_limit(10**9)
    f = snapshot_dir(name) / CAT_FILE
    out = {}
    with open(f, encoding="utf-8") as fh:
        rows = csv.DictReader(fh)
        if "seal_id" not in (rows.fieldnames or []):
            raise ValueError(f"{f} has no seal_id column: its seals are not known")
        for r in rows:
            v, p = (r.get("seal_id") or "").strip(), _pid(r.get("id_text") or r.get("id"))
            if v and p:
                out[p] = v
    return out


# --- when each text was last edited (I-211; FINDINGS §86 items 69, 76) -------------------------------------------------
# A /inscriptions record's id is its ATF revision, and revision ids grow with time. The 2026 snapshot keeps the raw pages
# (data/bulk_2026/pages/inscriptions), so each text's latest revision is known; the 2022 dump has none. Dates come from
# the ATF update events crawled after the training cutoff (cuneiform-lab corpus atf-events, events after 2026-07-01:
# the first is dated 2026-07-03, revision 2,375,785), so a day before EDITS_FROM cannot be mapped.
EVENTS = DATA / "atf_events_post_cutoff.jsonl"
EDITS_FROM = "2026-07-01"


def atf_revisions(snapshot: str | None = None) -> dict[str, int]:
    """pid -> the revision id of its ATF in the snapshot (the latest /inscriptions record). Only a snapshot fetched
    from the API has them; another one stops the caller."""
    import gzip
    import json
    d = snapshot_dir(snapshot) / "pages" / "inscriptions"
    pages = sorted(d.glob("*.json.gz"))
    if not pages:
        raise FileNotFoundError(f"CDLI snapshot {snapshot_name(snapshot)!r} has no inscription pages ({d}): its texts "
                                "carry no revision, so their edit dates are unknown")
    out: dict[str, int] = {}
    for f in pages:
        with gzip.open(f) as g:
            for r in json.load(g):
                p = _pid(r["artifact_id"])
                out[p] = max(out.get(p, 0), int(r["id"]))
    return out


def first_revision_on(day: str, events: Path | None = None) -> int:
    """The first ATF revision dated `day` (YYYY-MM-DD) or later, from the update events (EVENTS). A day before
    EDITS_FROM, or one after every event, stops the caller: its revision cannot be bounded."""
    import json
    if day < EDITS_FROM:
        raise ValueError(f"edits before {EDITS_FROM} are not dated ({EVENTS.name} starts there): {day}")
    f = EVENTS if events is None else events
    if not f.exists():
        raise FileNotFoundError(f"missing {f} (scripts/data/crawl_atf_events.py)")
    revs = [min(e["revisions"]) for e in map(json.loads, open(f, encoding="utf-8"))
            if e.get("revisions") and e["date"] >= day]
    if not revs:
        raise ValueError(f"no ATF event dated {day} or later in {f}")
    return min(revs)


def edited_since(day: str, snapshot: str | None = None, events: Path | None = None) -> set[str]:
    """Texts of the snapshot whose ATF was entered or last revised on `day` or later (Tier B candidates: I-211 keeps
    them out of training until they settle)."""
    first = first_revision_on(day, events)
    return {p for p, r in atf_revisions(snapshot).items() if r >= first}




def select(period: str | None = None, genre: str | None = None, language: str | None = None,
           provenience: str | None = None, snapshot: str | None = None) -> list[str]:
    cat, tx = catalogue(snapshot), texts(snapshot)
    res = []
    for p in tx:
        c = cat.get(p)
        if not c:
            continue
        if period and c["period"] != period:
            continue
        if genre and c["genre"] != genre:
            continue
        if language and language not in c["language"]:
            continue
        if provenience and provenience not in c["provenience"]:
            continue
        res.append(p)
    return res


# ------------------------------------------------------------------ lexicon & LM

def word_forms(line: A.Line) -> list[str]:
    """Words as normalised reading strings (signs joined by '-'), the words of the line's parse (reading.line_words,
    IDEAS I-350: a bracket spanning words restores them, an inline comment is no word), skipping words with any
    restored, omitted or unread (x) sign and words with a gap written in them (`a-...-ta`, `[...]-mesz`:
    reading.gapped_words; the word may be incomplete)."""
    from . import reading as Rd
    gapped = Rd.gapped_words(line)
    return ["-".join(("{" + t.reading + "}") if t.det else t.reading for t in w) for w in Rd.line_words(line)
            if w[0].word not in gapped and all(s.visible and s.reading != "x" for s in w)]


def best_readings(st: Stats) -> dict[str, str]:
    """Sign -> its most frequent reading in a stratum's Stats, for display (the viewer, the ICLR label map). The sign is the one the tokenizer gives each written value, so kux(DU) counts under DU and
    |KAxGAR| under |KA×GAR| (IDEAS I-198); mapping the bare reading 'kux' back through OSL would file it under TU.
    Stats pickled before I-198 have no sign_readings: this stops and names the rebuild (rule 4)."""
    sr = getattr(st, "sign_readings", None)
    if sr is None:
        raise ValueError("these Stats were built before I-198 and have no (sign, reading) counts: rebuild them "
                         "(uv run python scripts/data/build_ur3_stats.py)")
    best: dict[str, str] = {}
    for (sign, r), _c in sr.most_common():
        best.setdefault(sign, r)
    return best


class Stats:
    """Word lexicon, line-formula counts and a sign n-gram LM for one stratum."""

    def __init__(self, pids: list[str], exclude: AbstractSet[str] = frozenset(), n: int = 3) -> None:
        tx = texts()
        self.cdli_snapshot = snapshot_name()
        self.n = n
        self.words = Counter()
        self.lines = Counter()       # normalised full line strings
        self.first_words = Counter()
        self.ngrams = [Counter() for _ in range(n + 1)]
        self.sign_readings = Counter()   # (sign, reading) of visible signs, the sign as the tokenizer names it (I-198)
        self.vocab = set()
        self.n_texts = 0
        for p in pids:
            if p in exclude or p not in tx:
                continue
            t = A.parse(tx[p], p)
            self.n_texts += 1
            for L in t.lines:
                vis = [s for s in L.signs if s.visible and s.reading != "x"]
                if len(vis) != len(L.signs) or not vis:
                    # still harvest complete words
                    pass
                for w in word_forms(L):
                    self.words[w] += 1
                if vis and len(vis) == len(L.signs):
                    self.lines[" ".join(s.reading for s in vis)] += 1
                    self.first_words[vis[0].reading] += 1
                seq = ["<s>"] + [s.reading for s in vis] + ["</s>"]
                self.sign_readings.update((s.sign, s.reading) for s in vis)
                self.vocab.update(seq)
                for k in range(1, n + 1):
                    for i in range(len(seq) - k + 1):
                        self.ngrams[k][tuple(seq[i:i + k])] += 1
        self.total_unigrams = sum(self.ngrams[1].values())

    def logprob(self, seq: list[str]) -> float:
        """Stupid-backoff log10 score of a sign sequence (per sign)."""
        seq = ["<s>"] + seq + ["</s>"]
        lp = 0.0
        for i in range(1, len(seq)):
            lp += self._lp(tuple(seq[max(0, i - self.n + 1):i + 1]))
        return lp / (len(seq) - 1)

    def _lp(self, g: tuple[str, ...], alpha: float = 0.4) -> float:
        pen = 0.0
        while len(g) > 1:
            c = self.ngrams[len(g)].get(g, 0)
            h = self.ngrams[len(g) - 1].get(g[:-1], 0)
            if c and h:
                return pen + math.log10(c / h)
            pen += math.log10(alpha)
            g = g[1:]
        c = self.ngrams[1].get(g, 0)
        return pen + math.log10((c + 0.1) / (self.total_unigrams + 0.1 * (len(self.vocab) + 1)))


def save_stats(st: Stats, path: str | Path) -> None:
    """Write corpus statistics ST to PATH as plain data (plainstate; IDEAS I-417)."""
    PS.save(st, path, {"Stats": Stats})


def load_stats(path: str | Path) -> Stats:
    """The corpus statistics saved at PATH (data/derived/stats_*.pkl): the one reader of them (IDEAS I-417, cut C6);
    the plain-data format and the pickles written before it, read as they are."""
    return PS.load(path, {"Stats": Stats})
