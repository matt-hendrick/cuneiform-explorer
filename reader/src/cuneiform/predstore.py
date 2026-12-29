"""A run's predictions and its per-tablet score cache, on disk (IDEAS I-312). Use it through cuneiform.runs (pred,
preds, pred_pids, has_pred, write_preds, pred_writer, tablet_scores), which names runs; this module takes run folders.

Two layouts are read the same way, so a run written before the move and one written after look alike to every reader:

  new  runs/<run>/preds.parquet           one file per run (PREDS), written by write() and Writer
  old  runs/<run>/tablets/<pid>/pred.json one JSON file per tablet (OLD), what readers wrote until 2026-11-30

A run holds one layout; a run with both stops (rule 4: which one is the read?). python -m cuneiform.predictions_convert moves a
run from the old layout to the new one and checks the round trip.

preds.parquet holds one row per tablet (line NULL) and one row per predicted line (line 0, 1, ...: its index in the
tablet's "lines"), sorted by pid, then line. A row of one gives back exactly the dict json.loads gave for pred.json:
the same keys in the same order, the same values and types (tests/registry/test_predstore.py, and convert_preds.py on every
run). Columns (SCHEMA):

  pid         VARCHAR    the tablet: the pred.json folder name (the dict's own "pid", when equal, is not repeated)
  line        INTEGER    NULL on the tablet row; on a line row, its index in "lines"
  surface, column, label, atf, xy_frame
              VARCHAR    the line's keys of that name, when a string
  sign_conf   DOUBLE[]   when a list of floats; as written (3 decimals from face_infer.py)
  conf        DOUBLE     when a float
  sign_xy     DOUBLE[][] when a list of [x, y] float pairs; as written (0.1 px in face pixels, IDEAS I-312's precision
                         check: some consumers change at whole pixels, so nothing is rounded)
  reader      VARCHAR    the tablet's "reader", when a string
  faces_read  VARCHAR[]  the tablet's "faces_read", when a list of strings
  extra       VARCHAR    JSON object of every other key of the row's dict (a tablet's faces_absent, notes, orient,
                         ...; a line's sign_votes, snapped, ...), and of any key above whose value has another type
                         (a conf of None, a sign_conf holding an int); NULL when there is none
  key_order   VARCHAR[]  the dict's keys in order: always on a tablet row (it also says whether "pid" and "lines"
                         were there), on a line row only when the order is not LINE_KEYS' then extra's

A typed column that is NULL means the key was absent. Nothing is rounded or converted: conf and sign_conf keep the
decimals they were written with, text and labels are byte for byte.

runs/<run>/tablet_scores.parquet (SCORES): the per-tablet score cache, derived and not in git (runs.score_run writes
it, scorecache.tablet_scores reads it and rebuilds it when it is missing). Rows (level, pid, score: the JSON of
score.score_dict). It replaces tablets/<pid>/score_<level>.json, which is still read where no table exists.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal, Self

    import duckdb

PREDS = "preds.parquet"
OLD = "pred.json"
SCORES = "tablet_scores.parquet"
FORMAT = "cuneiform-preds-1"

class PredStoreError(RuntimeError):
    """A run's predictions cannot be read or written as asked (rule 4: it stops). A RuntimeError, not SystemExit, so a
    long-lived reader (the viewer's request threads) reports it for that request and goes on."""


LINE_KEYS = ("surface", "column", "label", "atf", "sign_conf", "conf", "sign_xy", "xy_frame")
TABLET_KEYS = ("reader", "faces_read")
SCHEMA = (("pid", "VARCHAR"), ("line", "INTEGER"), ("surface", "VARCHAR"), ("column", "VARCHAR"),
          ("label", "VARCHAR"), ("atf", "VARCHAR"), ("sign_conf", "DOUBLE[]"), ("conf", "DOUBLE"),
          ("sign_xy", "DOUBLE[][]"), ("xy_frame", "VARCHAR"), ("reader", "VARCHAR"), ("faces_read", "VARCHAR[]"),
          ("extra", "VARCHAR"), ("key_order", "VARCHAR[]"))
COLS = tuple(c for c, _ in SCHEMA)
_IX = {c: i for i, c in enumerate(COLS)}


def _is_str(v: object) -> bool:
    return type(v) is str


def _is_float(v: object) -> bool:
    return type(v) is float


def _is_floats(v: object) -> bool:
    return type(v) is list and all(type(x) is float for x in v)


def _is_xy(v: object) -> bool:
    return type(v) is list and all(type(p) is list and len(p) == 2 and type(p[0]) is float and type(p[1]) is float
                                   for p in v)


def _is_strs(v: object) -> bool:
    return type(v) is list and all(type(x) is str for x in v)


_LINE_TYPED = {"surface": _is_str, "column": _is_str, "label": _is_str, "atf": _is_str, "sign_conf": _is_floats,
               "conf": _is_float, "sign_xy": _is_xy, "xy_frame": _is_str}
_TABLET_TYPED = {"reader": _is_str, "faces_read": _is_strs}


# ---- encoding: a pred.json dict <-> rows -------------------------------------------------------------------------

def encode(pid: str, pred: dict) -> list[tuple]:
    """The rows of one tablet's prediction PRED (a pred.json dict) under key PID: its tablet row, then a row per line.
    Stops on what the format cannot hold exactly (a non-dict prediction or line, a non-string pid)."""
    if type(pred) is not dict:
        raise ValueError(f"{pid}: a prediction must be a dict, not {type(pred).__name__}")
    if type(pid) is not str or not pid:
        raise ValueError(f"prediction key {pid!r}: a non-empty string (the tablet's folder name)")
    row = [None] * len(COLS)
    row[_IX["pid"]] = pid
    extra = {}
    lines = pred.get("lines")
    line_rows = [L for L in lines if type(L) is dict] if type(lines) is list and all(type(L) is dict for L in lines) \
        else None                                   # the lines as rows of their own: a list of dicts only
    for k, v in pred.items():
        if k == "pid" and v == pid and type(v) is str:
            continue
        if k == "lines" and line_rows is not None:
            continue
        chk = _TABLET_TYPED.get(k)
        if chk is not None and chk(v):
            row[_IX[k]] = v
        else:
            extra[k] = v
    row[_IX["extra"]] = json.dumps(extra, ensure_ascii=False) if extra else None
    row[_IX["key_order"]] = list(pred)
    out = [tuple(row)]
    if line_rows is not None:
        for i, L in enumerate(line_rows):
            out.append(_encode_line(pid, i, L))
    return out


def _encode_line(pid: str, i: int, L: dict) -> tuple:
    row = [None] * len(COLS)
    row[_IX["pid"]] = pid
    row[_IX["line"]] = i
    extra = {}
    typed = []
    for k, v in L.items():
        chk = _LINE_TYPED.get(k)
        if chk is not None and chk(v):
            row[_IX[k]] = v
            typed.append(k)
        else:
            extra[k] = v
    row[_IX["extra"]] = json.dumps(extra, ensure_ascii=False) if extra else None
    canon = [k for k in LINE_KEYS if k in typed] + list(extra)
    if list(L) != canon:
        row[_IX["key_order"]] = list(L)
    return tuple(row)


def decode(rows: list[tuple]) -> dict:
    """The pred.json dict of one tablet's ROWS (its tablet row first, then its line rows in order): encode's inverse."""
    t = rows[0]
    pid = t[_IX["pid"]]
    if t[_IX["line"]] is not None:
        raise ValueError(f"{pid}: rows do not start with the tablet row")
    vals = json.loads(t[_IX["extra"]]) if t[_IX["extra"]] is not None else {}
    for k in TABLET_KEYS:
        if t[_IX[k]] is not None:
            v = t[_IX[k]]
            vals[k] = list(v) if type(v) is list else v      # a fresh list: the cached rows are never handed out
    lines = [_decode_line(r) for r in rows[1:]]
    out = {}
    for k in t[_IX["key_order"]]:
        if k == "pid" and k not in vals:
            out[k] = pid
        elif k == "lines" and k not in vals:
            out[k] = lines
        else:
            out[k] = vals[k]
    return out


def _decode_line(r: tuple) -> dict:
    extra = json.loads(r[_IX["extra"]]) if r[_IX["extra"]] is not None else {}
    d = {}
    for k in LINE_KEYS:
        v = r[_IX[k]]
        if v is None:
            continue
        if k == "sign_xy":
            v = [list(p) for p in v]                          # fresh lists: the cached rows are never handed out
        elif type(v) is list:
            v = list(v)
        d[k] = v
    d.update(extra)
    ko = r[_IX["key_order"]]
    return d if ko is None else {k: d[k] for k in ko}


# ---- layout -----------------------------------------------------------------------------------------------------

def order(pids: Iterable[str]) -> list[str]:
    """PIDS in the order every reader goes through a run's tablets: the order sorted() gave the tablet folders' Paths
    before 2026-11-30 (os.path.normcase: case-insensitive on Windows), so sums over tablets add in the same order."""
    return sorted(pids, key=lambda p: (os.path.normcase(p), p))


def _old_pids(d: Path) -> list[str]:
    t = d / "tablets"
    if not t.is_dir():
        return []
    with os.scandir(t) as it:
        return order(e.name for e in it if e.is_dir() and os.path.isfile(os.path.join(e.path, OLD)))


_CHECKED: set[tuple] = set()       # (run folder, PREDS stamp, tablets folder mtime) found to hold no pred.json


def _mtime_ns(p: Path) -> int | None:
    try:
        return os.stat(p).st_mtime_ns
    except OSError:
        return None


def layout(d: Path) -> str | None:
    """'parquet' (PREDS), 'json' (tablets/<pid>/pred.json) or None (no prediction) for the run folder D. Both stops.
    A run in the new layout is checked for pred.json files once per state of its file and its tablets folder (a
    pred.json written into an existing tablet folder later is seen when either changes)."""
    d = Path(d)
    t = d / "tablets"
    try:
        st = os.stat(d / PREDS)
        key = (str(d), st.st_mtime_ns, st.st_size, _mtime_ns(t))
        if key in _CHECKED:
            return "parquet"
    except OSError:
        key = None
    new = key is not None
    old = False
    if t.is_dir():
        with os.scandir(t) as it:
            old = any(e.is_dir() and os.path.isfile(os.path.join(e.path, OLD)) for e in it)
    if key is not None and not old:
        if len(_CHECKED) > 20000:
            _CHECKED.clear()
        _CHECKED.add(key)
    if new and old:
        raise PredStoreError(f"{d}: holds both {PREDS} and tablets/*/{OLD}: which is the read? (rule 4) Move the old files "
                         f"away or convert the run again (python -m cuneiform.predictions_convert)")
    return "parquet" if new else "json" if old else None


def stamp(d: Path) -> tuple:
    """A value that changes when D's predictions change, for callers' caches: the file's (mtime_ns, size) in the new
    layout; in the old one the tablets folder's mtime_ns and entry count (a pred.json rewritten in place is not seen,
    as before)."""
    d = Path(d)
    try:
        st = os.stat(d / PREDS)
        return ("parquet", st.st_mtime_ns, st.st_size)
    except OSError:
        pass
    try:
        st = os.stat(d / "tablets")
        with os.scandir(d / "tablets") as it:
            return ("json", st.st_mtime_ns, sum(1 for _ in it))
    except OSError:
        return (None,)


def written_at(d: Path) -> float | None:
    """The newest modification time of D's predictions (the file, or the newest pred.json); None without any."""
    d = Path(d)
    lay = layout(d)
    if lay == "parquet":
        return os.stat(d / PREDS).st_mtime
    if lay == "json":
        return max(os.stat(d / "tablets" / p / OLD).st_mtime for p in _old_pids(d))
    return None


# ---- reading ----------------------------------------------------------------------------------------------------

_CACHE: OrderedDict[str, tuple[tuple, dict[str, list[tuple]]]] = OrderedDict()   # run folder -> (stamp, rows by pid)
CACHE_RUNS = 4             # whole runs held as rows (a 5,000-tablet run is ~0.5 GB in Python objects)
_LOCK = threading.Lock()


def _read_rows(f: Path) -> dict[str, list[tuple]]:
    import duckdb
    con = duckdb.connect()
    try:
        rel = con.execute("SELECT * FROM read_parquet(?)", [str(f)])
        names = tuple(c[0] for c in rel.description)
        if names != COLS:
            raise PredStoreError(f"{f}: columns {names} are not the predictions format's {COLS} ({FORMAT})")
        rows = rel.fetchall()
    finally:
        con.close()
    by: dict[str, list[tuple]] = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    for pid, rs in by.items():
        rs.sort(key=lambda r: -1 if r[1] is None else r[1])
        if rs[0][1] is not None or [r[1] for r in rs[1:]] != list(range(len(rs) - 1)):
            raise PredStoreError(f"{f}: tablet {pid}'s rows are not one tablet row and lines 0..n-1")
    return {p: by[p] for p in order(by)}


def _rows(d: Path) -> dict[str, list[tuple]]:
    """The rows of D's preds.parquet by pid, cached per process (the last CACHE_RUNS runs, keyed by the file's stamp)."""
    import duckdb
    f = d / PREDS
    key = str(f)
    for _ in range(5):
        st = stamp(d)
        with _LOCK:
            hit = _CACHE.get(key)
            if hit is not None and hit[0] == st:
                _CACHE.move_to_end(key)
                return hit[1]
        try:
            rows = _read_rows(f)
        except (OSError, duckdb.IOException):   # replaced while opened: read it again
            time.sleep(0.2)
            continue
        if stamp(d) != st:                       # replaced while read
            continue
        with _LOCK:
            _CACHE[key] = (st, rows)
            _CACHE.move_to_end(key)
            while len(_CACHE) > CACHE_RUNS:
                _CACHE.popitem(last=False)
        return rows
    raise PredStoreError(f"{f}: could not be read in 5 tries (a writer replacing it?)")


_LOCAL = threading.local()


def _reader() -> duckdb.DuckDBPyConnection:
    """This thread's DuckDB connection for the listing reads (_heads, _pid_list): a connection costs ~27 ms to open,
    which was most of the time of listing every run's tablets (~760 runs; IDEAS I-378). One per thread, as a DuckDB
    connection is not shared between threads."""
    import duckdb
    con = getattr(_LOCAL, "con", None)
    if con is None:
        con = _LOCAL.con = duckdb.connect()
    return con


_HEADS: OrderedDict[str, tuple[tuple, dict[str, tuple]]] = OrderedDict()   # run folder -> (stamp, tablet rows)
CACHE_HEADS = 2000


def _heads(d: Path) -> dict[str, tuple]:
    """The tablet rows of D's preds.parquet by pid, in order (a read of the tablet columns only: cheap for listings),
    cached per process like _rows."""
    import duckdb
    f = d / PREDS
    key = str(f)
    for _ in range(5):
        st = stamp(d)
        with _LOCK:
            hit = _HEADS.get(key)
            if hit is not None and hit[0] == st:
                _HEADS.move_to_end(key)
                return hit[1]
            hit = _CACHE.get(key)
            if hit is not None and hit[0] == st:
                out = {p: rs[0] for p, rs in hit[1].items()}
                _HEADS[key] = (st, out)
                while len(_HEADS) > CACHE_HEADS:
                    _HEADS.popitem(last=False)
                return out
        try:
            rel = _reader().execute("SELECT * FROM read_parquet(?) WHERE line IS NULL", [str(f)])
            names = tuple(c[0] for c in rel.description)
            rows = rel.fetchall()
        except (OSError, duckdb.IOException):
            time.sleep(0.2)
            continue
        if names != COLS:
            raise PredStoreError(f"{f}: columns {names} are not the predictions format's {COLS} ({FORMAT})")
        if stamp(d) != st:
            continue
        by = {r[0]: r for r in rows}
        out = {p: by[p] for p in order(by)}
        with _LOCK:
            _HEADS[key] = (st, out)
            _HEADS.move_to_end(key)
            while len(_HEADS) > CACHE_HEADS:
                _HEADS.popitem(last=False)
        return out
    raise PredStoreError(f"{f}: could not be read in 5 tries (a writer replacing it?)")


def head(d: Path, pid: str) -> dict:
    """Tablet PID's prediction in run folder D without its "lines" (reader, faces_read, notes, ...): cheap in the
    new layout (the tablet columns only). A missing one stops (FileNotFoundError)."""
    d = Path(d)
    if layout(d) == "parquet":
        h = _heads(d).get(pid)
        if h is None:
            raise FileNotFoundError(f"no prediction for {pid} in {d / PREDS}")
        out = decode([h])
    else:
        out = pred(d, pid)
    out.pop("lines", None)
    return out


def _old_pred(d: Path, pid: str) -> dict:
    return json.loads((d / "tablets" / pid / OLD).read_text(encoding="utf-8", errors="replace"))


_PIDS: OrderedDict[str, tuple[tuple, list[str]]] = OrderedDict()   # run folder -> (stamp, its pids in order)


def _pid_list(d: Path) -> list[str]:
    """The pids of D's preds.parquet, in order: from the cached tablet rows when held, else a read of the pid column
    of the tablet rows only (with the file's columns checked as _heads does). Listing every run's tablets read all the
    columns before (~26 s over ~760 runs; ~1 s this way: IDEAS I-378). Cached per process like _heads."""
    import duckdb
    f = d / PREDS
    key = str(f)
    for _ in range(5):
        st = stamp(d)
        with _LOCK:
            for cache in (_PIDS, _HEADS, _CACHE):
                hit = cache.get(key)
                if hit is not None and hit[0] == st:
                    return list(hit[1])
        con = _reader()
        try:
            names = tuple(c[0] for c in con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(f)]).description)
            got = [r[0] for r in con.execute("SELECT pid FROM read_parquet(?) WHERE line IS NULL", [str(f)]).fetchall()]
        except (OSError, duckdb.IOException):
            time.sleep(0.2)
            continue
        if names != COLS:
            raise PredStoreError(f"{f}: columns {names} are not the predictions format's {COLS} ({FORMAT})")
        if stamp(d) != st:
            continue
        out = order(set(got))
        with _LOCK:
            _PIDS[key] = (st, out)
            while len(_PIDS) > CACHE_HEADS:
                _PIDS.popitem(last=False)
        return list(out)
    raise PredStoreError(f"{f}: could not be read in 5 tries (a writer replacing it?)")


def pids(d: Path) -> list[str]:
    """The tablets with a prediction in run folder D, sorted ([] when none)."""
    d = Path(d)
    lay = layout(d)
    if lay == "parquet":
        return _pid_list(d)
    return _old_pids(d) if lay == "json" else []


def has(d: Path, pid: str) -> bool:
    d = Path(d)
    lay = layout(d)
    if lay == "parquet":
        return pid in _heads(d)
    return lay == "json" and (d / "tablets" / pid / OLD).is_file()


def pred(d: Path, pid: str) -> dict:
    """Tablet PID's prediction in run folder D (the pred.json dict). A missing one stops (FileNotFoundError, naming
    both places it was looked for)."""
    d = Path(d)
    lay = layout(d)
    if lay == "parquet":
        rs = _rows(d).get(pid)
        if rs is not None:
            return decode(rs)
    elif lay == "json":
        p = d / "tablets" / pid / OLD
        if p.is_file():
            return _old_pred(d, pid)
    raise FileNotFoundError(f"no prediction for {pid} in {d} (neither in {d / PREDS} nor {d / 'tablets' / pid / OLD})")


def preds(d: Path, only: Iterable[str] | None = None) -> dict[str, dict]:
    """{pid: prediction} of run folder D, by pid ({} when it has none). ONLY: just these tablets; one without a
    prediction stops."""
    d = Path(d)
    lay = layout(d)
    want = None if only is None else order(set(only))
    if lay == "parquet":
        rows = _rows(d)
        keys = list(rows) if want is None else want
        missing = [p for p in keys if p not in rows]
        if missing:
            raise FileNotFoundError(f"{d / PREDS}: no prediction for {len(missing)} tablets (e.g. {missing[:3]})")
        return {p: decode(rows[p]) for p in keys}
    if lay == "json":
        keys = _old_pids(d) if want is None else want
        return {p: pred(d, p) for p in keys}
    if want:
        raise FileNotFoundError(f"{d}: no predictions (no {PREDS}, no tablets/*/{OLD})")
    return {}


def source_files(d: Path, only: Iterable[str] | None = None) -> list[Path]:
    """The files D's predictions (of the tablets ONLY, default all) are read from, for callers that key a cache on
    their sources: [D/preds.parquet], or the tablets' pred.json files in the old layout."""
    d = Path(d)
    if layout(d) == "parquet":
        return [d / PREDS]
    return [d / "tablets" / p / OLD for p in (pids(d) if only is None else only)]


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _HEADS.clear()


# ---- writing ----------------------------------------------------------------------------------------------------

def _replace(tmp: Path, dst: Path) -> None:
    """os.replace, retried for up to ~20 s while a reader holds DST open (Windows)."""
    for i in range(100):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if i == 99:
                raise
            time.sleep(0.2)


def _q(p: Path) -> str:
    """P as a SQL string literal's body (a quote doubled)."""
    return p.as_posix().replace("'", "''")


def _write_rows(f: Path, rows: list[tuple], schema: tuple[tuple[str, str], ...] = SCHEMA,
                sort: tuple[str, ...] = ("pid", "line"), meta: Mapping[str, str] | None = None) -> None:
    """ROWS (tuples in SCHEMA's column order) as the Parquet file F, written to a temporary file and moved into place;
    META: more key-value metadata for the file's footer (beside "format")."""
    import duckdb
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.tmp{os.getpid()}")
    nd = f.with_name(f"{f.name}.tmp{os.getpid()}.ndjson")
    names = [c for c, _ in schema]
    with open(nd, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(dict(zip(names, r)), ensure_ascii=False, allow_nan=True) + "\n")
    cols = ", ".join(f"{json.dumps(c)}: '{t}'" for c, t in schema)
    order = ", ".join(f'"{c}" NULLS FIRST' for c in sort)
    con = duckdb.connect()
    try:
        # read_json commits two buffers of maximum_object_size bytes: the bound of 1 GiB committed ~2 GB at every write,
        # untouched but charged to the commit limit (IDEAS I-500). No row is longer than the file: its size, at least
        # DuckDB's default of 16 MiB, at most the 1 GiB that bounded a row before.
        con.execute(f"COPY (SELECT * FROM read_json(?, format='newline_delimited', columns={{{cols}}}, "
                    f"maximum_object_size={max(min(nd.stat().st_size + 1, 1 << 30), 1 << 24)}) ORDER BY {order}) "
                    f"TO '{_q(tmp)}' "
                    f"(FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9, KV_METADATA {{{", ".join(f"{k}: '{v}'" for k, v in {"format": FORMAT, **(meta or {})}.items())}}})",
                    [str(nd)])
    finally:
        con.close()
        nd.unlink(missing_ok=True)
    _replace(tmp, f)


def _check_writable(d: Path) -> None:
    if _old_pids(d):
        raise PredStoreError(f"{d}: holds tablets/*/{OLD} (the old layout): convert the run first "
                         f"(uv run python -m cuneiform.predictions_convert {d.name}), never two layouts in one run")


def write(d: Path, by_pid: Mapping[str, dict], replace: bool = False) -> Path:
    """Write run folder D's predictions {pid: pred.json dict} as D/preds.parquet (atomic). Stops on: no prediction
    to write (an empty read is never written as a run), a run in the old layout (convert it first), and a run that
    already has a preds.parquet unless REPLACE (a second batch into one run would silently drop the first; until
    2026-11-30 the per-tablet files of earlier batches stayed)."""
    d = Path(d)
    _check_writable(d)
    if not by_pid:
        raise PredStoreError(f"{d}: no prediction to write (an empty read is not a run)")
    if not replace and (d / PREDS).exists():
        raise PredStoreError(f"{d / PREDS} exists: this would replace every prediction in it. Remove it first if that "
                             f"is meant (or write into a new run)")
    rows = [r for p in order(by_pid) for r in encode(p, by_pid[p])]
    _check_encodable(rows)
    _write_rows(d / PREDS, rows)
    return d / PREDS


def _check_encodable(rows: list[tuple]) -> None:
    """Stops on a value the file cannot hold (a lone surrogate in a string): before anything is written."""
    for r in rows:
        try:
            json.dumps(r, ensure_ascii=False).encode("utf-8")
        except (UnicodeEncodeError, ValueError, TypeError) as e:
            raise PredStoreError(f"tablet {r[0]}: a value cannot be written ({e})") from e


class Writer:
    """Predictions written tablet by tablet (the readers): add(pid, pred) keeps it, and the file is rewritten (whole,
    atomically) at most every FLUSH_S seconds and on close, so a killed read keeps all but its last seconds and a
    reader of the run sees it grow (a flush that took T s waits at least 5 T before the next, so a long read does not
    spend its time rewriting). RESUME keeps the tablets already in the file (has(pid) says which); without it the run
    starts empty: a preds.parquet already there is removed at once (as face_infer.py rewrote every tablet's file
    without RESUME). One writer per run: a file changed by anyone else between this writer's start and a flush, or
    between two flushes, stops."""

    def __init__(self, d: Path, resume: bool = False, flush_s: float = 30.0) -> None:
        self.d = Path(d)
        _check_writable(self.d)
        self.f = self.d / PREDS
        self.flush_s = flush_s
        self.by: dict[str, dict] = preds(self.d) if resume and self.f.is_file() else {}
        if not resume and self.f.is_file():
            self.f.unlink()
        self._expect = self._fstamp()
        self._wait = flush_s
        self._dirty = False
        self._last = time.monotonic()

    def _fstamp(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.f)
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def has(self, pid: str) -> bool:
        return pid in self.by

    def add(self, pid: str, pred: dict) -> None:
        _check_encodable(encode(pid, pred))     # a prediction the format cannot hold stops here, not at the flush
        self.by[pid] = pred
        self._dirty = True
        if time.monotonic() - self._last >= self._wait:
            self.flush()

    def flush(self) -> None:
        if not self._dirty:
            return
        if self._fstamp() != self._expect:
            raise PredStoreError(f"{self.f}: changed by another writer while this one ran (one writer per run)")
        t0 = time.monotonic()
        write(self.d, self.by, replace=True)
        self._expect = self._fstamp()
        self._dirty = False
        self._last = time.monotonic()
        self._wait = max(self.flush_s, 5 * (self._last - t0))

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.close()
        return False


# ---- score cache ------------------------------------------------------------------------------------------------

SCORE_SCHEMA = (("level", "VARCHAR"), ("pid", "VARCHAR"), ("score", "VARCHAR"))


def read_scores(d: Path, level: str) -> dict[str, dict] | None:
    """{pid: score dict} of LEVEL from D's tablet_scores.parquet; None when the run has no table (then the old
    tablets/<pid>/score_<level>.json files are read, if any: {} when none)."""
    d = Path(d)
    f = d / SCORES
    if f.is_file():
        import duckdb
        con = duckdb.connect()
        try:
            rows = con.execute("SELECT pid, score FROM read_parquet(?) WHERE level = ?", [str(f), level]).fetchall()
        finally:
            con.close()
        return {p: json.loads(s) for p, s in sorted(rows)}
    t = d / "tablets"
    if not t.is_dir():
        return None
    files = {x.parent.name: x for x in t.glob(f"*/score_{level}.json")}
    if not files:
        return None
    return {p: json.loads(x.read_text(encoding="utf-8")) for p, x in sorted(files.items())}


def has_score_table(d: Path) -> bool:
    """Whether run folder D has its score cache table (SCORES)."""
    return (Path(d) / SCORES).is_file()


def has_score_cache(d: Path) -> bool:
    """Whether run folder D has a score cache in either layout (SCORES, or an old tablets/<pid>/score_<level>.json);
    stat only. A run merged in from a worktree has none: the cache is derived and not in git (IDEAS I-368)."""
    d = Path(d)
    return has_score_table(d) or next((d / "tablets").glob("*/score_*.json"), None) is not None


def tablet_ids(d: Path) -> list[str]:
    """Every tablet run folder D was given or read: its tablet folders (views, context.json, an old-layout
    pred.json) and the tablets with a prediction, in order. In the old layout these are the tablet folders; a
    new-layout run may have no folders (a read writes none, and git keeps no empty folder), so a script asking which
    tablets a run touched (which a new set must leave out, which a run covers) asks this, never the folders alone."""
    d = Path(d)
    t = d / "tablets"
    names = {e.name for e in os.scandir(t) if e.is_dir()} if t.is_dir() else set()
    return order(names | set(pids(d)))


def tablets_ever(runs_root: Path) -> set[str]:
    """Every tablet any run under RUNS_ROOT was given or read (tablet_ids of each run folder), wherever the archive
    filed it (record/, active/, archive/<yyyy-mm>/, the old _archive/, the top: cuneiform.paths.repo_files.run_dirs): the
    tablets a newly frozen set must know were read before."""
    from cuneiform.paths import repo_files as AR
    return {p for d in AR.live_run_dirs(runs=Path(runs_root)) for p in tablet_ids(d)}


def read_score(d: Path, level: str, pid: str) -> dict | None:
    """Tablet PID's LEVEL score from D's cache (the table, else its tablets/<pid>/score_<level>.json); None when the
    cache has none for it."""
    d = Path(d)
    f = d / SCORES
    if f.is_file():
        import duckdb
        con = duckdb.connect()
        try:
            r = con.execute("SELECT score FROM read_parquet(?) WHERE level = ? AND pid = ?",
                            [str(f), level, pid]).fetchone()
        finally:
            con.close()
        return json.loads(r[0]) if r else None
    x = d / "tablets" / pid / f"score_{level}.json"
    return json.loads(x.read_text(encoding="utf-8")) if x.is_file() else None


def score_files(d: Path, level: str, only: Iterable[str]) -> list[Path]:
    """The files D's LEVEL scores of the tablets ONLY are read from (read_scores), for callers' cache keys."""
    d = Path(d)
    if (d / SCORES).is_file():
        return [d / SCORES]
    return [d / "tablets" / p / f"score_{level}.json" for p in only]


def write_scores(d: Path, level: str, by_pid: Mapping[str, dict], stamp: str) -> None:
    """Replace LEVEL's rows of D's tablet_scores.parquet with BY_PID (the other levels' rows are kept; when the table
    is first made, the other levels' old tablets/<pid>/score_<level>.json files are taken in, so the table never hides
    them), recording STAMP (scorestamp.score_stamp: the gold parse, gold revision and per-tablet scores they were scored
    under) in the file's metadata, read back by scorestamp.read_score_stamp; the other levels' stamps are
    kept. D must exist (a score of no run is never written)."""
    d = Path(d)
    if not d.is_dir():
        raise PredStoreError(f"{d}: no such run folder: no score cache written")
    f = d / SCORES
    keep, stamps = [], {}
    if not f.is_file() and (d / "tablets").is_dir():
        keep = [(lv, x.parent.name, json.dumps(json.loads(x.read_text(encoding="utf-8")), ensure_ascii=False))
                for x in sorted((d / "tablets").glob("*/score_*.json"))
                if (lv := x.name[len("score_"):-len(".json")]) != level]
    if f.is_file():
        import duckdb
        con = duckdb.connect()
        try:
            keep = con.execute("SELECT level, pid, score FROM read_parquet(?) WHERE level <> ?",
                               [str(f), level]).fetchall()
            stamps = dict(con.execute("SELECT decode(key), decode(value) FROM parquet_kv_metadata(?) WHERE "  # kept:
                                      "starts_with(decode(key), 'scored_')", [str(f)]).fetchall())  # the other levels'
        finally:
            con.close()
    rows = keep + [(level, p, json.dumps(s, ensure_ascii=False)) for p, s in sorted(by_pid.items())]
    _write_rows(f, rows, SCORE_SCHEMA, ("level", "pid"), {**stamps, f"scored_{level}": stamp})
