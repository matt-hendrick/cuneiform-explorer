"""The registry's connection and cache (IDEAS I-217): the DuckDB connection and its query methods, and
the Parquet cache every cached table is written through (cached, cached_many, the code-keyed version
dirs, the prune). registry.database.Registry is the whole; its tables are built by registry.tables
and registry.line_tables."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

import duckdb
import pandas as pd

from cuneiform.paths import repo_files as AR
from cuneiform import evalsets as E
from cuneiform.errors import MissingInputError
from cuneiform.registry import cache_dir as RC
from cuneiform.registry.cache_dir import replace_retried as _replace

from cuneiform.registry.code_keys import code_keys
from cuneiform.registry.rows import run_kind
from cuneiform.registry.schema import (
    CACHE_ENV, DEPENDS, ROOT, RUN_TABLES, TABLES, TABLE_PART, UNBUILT_ERRORS, VERSIONS_ENV, _atf_ref, _cols,
    _worker_init
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any


VERSIONS_KEPT = int(os.environ.get(VERSIONS_ENV) or 4)
# worker processes for the cached parts that are slow to compute (line_align, face_scale, photos); each is limited to
# one thread (OMP / MKL / OpenCV), so a GPU job keeps the rest of the machine
WORKERS = int(os.environ.get("REGISTRY_WORKERS") or min(6, max(1, (os.cpu_count() or 2) // 2)))


class _Rows:
    """What sqlite3's execute returned, for the callers moved from the SQLite registry: fetchone, fetchall,
    iteration and description."""

    def __init__(self, cur: duckdb.DuckDBPyConnection) -> None:
        self.description = cur.description
        self._rows = cur.fetchall() if cur.description else []

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._rows)


class RegistryCore:
    """The registry's queries and its Parquet cache (a base class of Registry, whose docstring says what
    the arguments are)."""

    def __init__(self, root: Path | str | None = None, data: Path | str | None = None,
                 cache: Path | str | None = None, quiet: bool = False, frames: dict | None = None) -> None:
        self.root = Path(root) if root else ROOT
        self.data = Path(data) if data else E.data_dir()      # one data root with evalsets (frozen sets, lineage)
        self.cache = Path(cache or os.environ.get(CACHE_ENV) or self.data / "registry" / "cache")
        self.quiet = quiet
        self._data_s = os.path.abspath(self.data).replace("\\", "/").rstrip("/")
        self._root_s = os.path.abspath(self.root).replace("\\", "/").rstrip("/")
        self.con = duckdb.connect()
        self.ready: set[str] = set()
        self.rebuilt: list[str] = []
        # run -> (kind, reason) of each run whose scores part could not be built (IDEAS I-368): the unscored table
        self.score_errors: dict[str, tuple[str, str]] = {}
        self.frames = frames
        if frames is not None:                 # a registry of given tables (tests, fixtures)
            for name in TABLES:
                self._register(name, frames.get(name, pd.DataFrame(columns=[c for c, _ in TABLES[name]])))
            self.ready = set(TABLES)
        self._ogsl()

    @classmethod
    def from_frames(cls, frames: dict[str, Any]) -> Self:
        """A registry holding exactly these DataFrames (missing tables are empty): no sources read."""
        return cls(frames=frames, quiet=True)

    def _ogsl(self) -> None:
        """atf names signs from the OGSL list under <repo>/data/ref; a worktree has it only under the data root."""
        from cuneiform import atf as A
        rel = Path("ogsl") / "ogsl" / "ogsl-sl.json"
        if (self.data / "ref" / rel).exists() and not (A.REF / rel).exists():
            A.REF = self.data / "ref"
            A._osl_index.cache_clear(); A._osl_signs.cache_clear()

    # ---- querying ---------------------------------------------------------------------------------------------------
    def ensure(self, *names: str) -> None:
        for n in names:
            if n in self.ready:
                continue
            if n not in TABLES:
                raise KeyError(f"no table {n!r} (tables: {', '.join(TABLES)})")
            for d in DEPENDS.get(n, ()):
                self.ensure(d)
            k, t0 = len(self.rebuilt), time.time()
            # one builder of a table per cache at a time (the others then find it fresh, I-482); parts deleted by
            # another process between their build and the view: built once more (I-397). A registry of given tables
            # shares no cache with anyone: built without the cache's lock (I-550: -n test workers' synthetic
            # registries waited on each other's held builds through the data root's lock file)
            if self.frames is not None:
                getattr(self, f"_t_{n}")()
            else:
                RC.build_twice(getattr(self, f"_t_{n}"), lambda m, n=n: None if self.quiet else print(
                    f"[registry: {n}: {m}]", file=sys.stderr, flush=True), self.cache, n)
            self.ready.add(n)
            new = self.rebuilt[k:]
            if new and not self.quiet:
                print(f"[registry: {n}: recomputed {len(new)} cached part(s) whose sources changed ({new[0]}"
                      f"{f', and {len(new) - 1} more' if len(new) > 1 else ''}); {time.time() - t0:.1f} s]",
                      file=sys.stderr, flush=True)
            if n in RUN_TABLES:
                self._say_unbuilt(n)
                for t in ("unbuildable", "unscored"):      # listed already: what this table left out is added
                    if t in self.ready:
                        getattr(self, f"_t_{t}")()

    # ---- the runs a table built per run could not build (IDEAS I-368, I-382; RUN_TABLES) -----------------------------
    @property
    def unbuilt(self) -> dict[str, dict[str, tuple[str, str]]]:
        """table -> {run: (kind, reason)} of the runs each table built per run left out; scores' is score_errors
        (I-368). Made on first use, not in __init__: __init__ is in every table's code key (COMMON_CODE)."""
        if "_unbuilt" not in self.__dict__:
            self._unbuilt = {"scores": self.score_errors}
        return self._unbuilt

    def cannot_build(self, tables: tuple[str, ...], runs: list[str], why: BaseException | str) -> None:
        """List RUNS as left out of TABLES with WHY (an exception, or a reason)."""
        if isinstance(why, BaseException) and not isinstance(why, SystemExit):
            why = f"{why.__class__.__name__}: {why}"
        for t in tables:
            for r in runs:
                self.unbuilt.setdefault(t, {})[r] = (run_kind(r), str(why))

    def per_run[T](self, tables: tuple[str, ...], runs: list[str], build: Callable[[], T]) -> T | None:
        """build() for RUNS' part of TABLES: its result, or None when an input of theirs is missing or unreadable
        (UNBUILT_ERRORS), the runs then listed as left out (cannot_build) instead of stopping every other run's rows."""
        try:
            got = build()
        except UNBUILT_ERRORS as e:
            self.cannot_build(tables, runs, e)
            return None
        for t in tables:
            for r in runs:
                self.unbuilt.get(t, {}).pop(r, None)
        return got

    def _say_unbuilt(self, table: str) -> None:
        bad = self.unbuilt.get(table, {})
        if bad and not self.quiet:
            names = sorted(bad)
            print(f"[registry: {table}: {len(bad)} run(s) could not be built and are not in the table: "
                  f"{', '.join(names[:5])}{' ...' if len(names) > 5 else ''} (the unbuildable table says why), "
                  f"e.g. {names[0]}: {bad[names[0]][1]}]", file=sys.stderr, flush=True)

    def require_built(self, table: str, *runs: str) -> None:
        """Stop, naming the reason, when one of RUNS was left out of TABLE (unbuilt): a query of one run's rows never
        reads that as a run with no rows."""
        self.ensure(table)
        bad = self.unbuilt.get(table, {})
        hit = sorted(r for r in set(runs) if r in bad)
        if hit:
            raise MissingInputError(reason="; ".join(f"{r}: not in the {table} table: {bad[r][1]}" for r in hit),
                                    ids=tuple(hit))

    def require_scored(self, *runs: str) -> None:
        """require_built of the scores table: the reason names the command that regenerates the scores."""
        self.require_built("scores", *runs)

    def _t_unbuildable(self) -> None:
        """Every run each table built per run (RUN_TABLES) left out, with the reason."""
        self._register("unbuildable", pd.DataFrame(
            [(t, r, k, why) for t in RUN_TABLES for r, (k, why) in sorted(self.unbuilt.get(t, {}).items())],
            columns=_cols("unbuildable")))

    def tables_in(self, query: str) -> list[str]:
        words = set(re.findall(r"[A-Za-z_]+", query))
        return [t for t in TABLES if t in words]

    def execute(self, query: str, params: list[Any] | tuple[Any, ...] | None = None) -> _Rows:
        self.ensure(*self.tables_in(query))
        return _Rows(self.con.execute(query, params or []))

    def rows(self, query: str, params: list[Any] | tuple[Any, ...] | None = None) -> list[tuple[Any, ...]]:
        return self.execute(query, params).fetchall()

    def df(self, query: str, params: list[Any] | tuple[Any, ...] | None = None) -> pd.DataFrame:
        self.ensure(*self.tables_in(query))
        return self.con.execute(query, params or []).df()

    def note(self, msg: str) -> None:
        """Record a recomputed cache part (ensure prints one line per table)."""
        self.rebuilt.append(msg)

    # ---- registering and caching ------------------------------------------------------------------------------------
    def _register(self, name: str, df: pd.DataFrame) -> None:
        cols = TABLES[name]
        df = df.reindex(columns=[c for c, _ in cols])
        self.con.register(f"_src_{name}", df)
        sel = ", ".join(f'CAST("{c}" AS {t}) AS "{c}"' for c, t in cols)
        self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT {sel} FROM _src_{name}")
        self.con.unregister(f"_src_{name}")

    def _view_parts(self, name: str, files: list[Path]) -> None:
        if not files:
            return self._register(name, pd.DataFrame())
        self.con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet([{RC.parts_sql(files)}])")

    def rel(self, p: Path) -> str:
        """A path as the cache records it: data/... under the data root, else relative to the checkout."""
        s = os.path.abspath(p).replace("\\", "/")
        for base, pre in ((self._data_s, "data/"), (self._root_s, "")):
            if s.lower().startswith(base.lower() + "/"):
                return pre + s[len(base) + 1:]
        return s

    @staticmethod
    def _stat(p: Path) -> list[int] | None:
        try:
            s = os.stat(p)
            return [s.st_size, s.st_mtime_ns]
        except FileNotFoundError:
            return None

    _CODE_KEYS: ClassVar[dict[str, str]] = {}

    def _code_key(self, tables: tuple[str, ...]) -> str:
        """The code key of a part holding TABLES (code_keys: its own code, by content, so two checkouts of one commit
        share a cache)."""
        if not self._CODE_KEYS:
            self._CODE_KEYS.update(code_keys())
        return self._CODE_KEYS[",".join(tables)]

    _USED: ClassVar[set[Path]] = set()

    def _vpath(self, table: str) -> Path:
        """<cache>/<table>/<code key[:16]>: where this code's version of the table's parts lives (nothing created)."""
        return self.cache / table / self._code_key(TABLE_PART[table])[:16]

    def _vdir(self, table: str) -> Path:
        """<cache>/<table>/<code key of the part holding it>: this code's version of the table's parts (VERSIONS_KEPT).
        The first use in a process marks it used (its .used file) and, when it is new, evicts the least recently used
        versions beyond the bound."""
        d = self._vpath(table)
        if d not in self._USED:
            self._USED.add(d)
            new = not d.exists()
            d.mkdir(parents=True, exist_ok=True)
            (d / ".used").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            if new:
                RC.evict_versions(self.cache / table, keep=d, bound=VERSIONS_KEPT)
        return d

    def _own(self, part: str, primary: list[Path], extra: str) -> tuple[str, str]:
        """(part, extra) as stored: a part of this checkout's own files apart (regcache.own_part; IDEAS I-397)."""
        if "_own_top" not in self.__dict__:
            self._own_top = RC.own_tops(self.root, RC.home_of(self.data))
        return RC.own_part(part, extra, (self.rel(p) for p in primary), self.root, self._own_top)

    def cached(self, tables: tuple[str, ...], part: str, primary: list[Path],
               build: Callable[[], tuple[dict[str, pd.DataFrame], list[Path]]], extra: str = "") -> dict[str, Path]:
        """Parquet files <cache>/<table>/<code>/<part>.parquet for each of `tables`, computed by build() -> ({table: df},
        other files it read). Fresh when the recorded files (primary + the others) have the size and mtime recorded,
        `primary` is the same list, the code is unchanged and `extra` is equal; else rebuilt and recorded."""
        part, extra = self._own(part, primary, extra)
        out, why = self._fresh(tables, part, primary, extra)
        if why is None:
            return out
        dfs, others = build()
        self._write(tables, part, out, primary, extra, dfs, others, why)
        return out

    def cached_many(self, tables: tuple[str, ...], items: list[tuple[str, list[Path], str, Callable[..., tuple[dict[str, pd.DataFrame], list[Path]]], tuple[Any, ...]]],
                    workers: int | None = None, runs: list[list[str]] | None = None) -> list[dict[str, Path] | None]:
        """`cached` for many parts at once: items are (part, primary, extra, fn, args), fn(*args) -> ({table: df},
        other files read), a module-level function. The stale parts are computed in a pool of `workers` processes
        (default WORKERS; one thread each), written as each finishes; the result is in item order. runs: for a table
        built per run, the runs of each item: an item whose input is missing or unreadable is None in the result and
        its runs are listed as left out (per_run) instead of stopping every other item; without runs it stops."""
        items = [(own[0], primary, own[1], fn, args) for part, primary, extra, fn, args in items
                 for own in [self._own(part, primary, extra)]]
        outs, todo = [], []
        for k, (part, primary, extra, _fn, _args) in enumerate(items):
            out, why = self._fresh(tables, part, primary, extra)
            outs.append(out)
            if why is not None:
                todo.append((k, why))

        def finish(k: int, why: str | None, result: Callable[[], tuple[dict[str, pd.DataFrame], list[Path]]]) -> None:
            part, primary, extra, _fn, _args = items[k]

            def write() -> dict[str, Path]:
                dfs, others = result()
                self._write(tables, part, outs[k], primary, extra, dfs, others, why)
                return outs[k]
            outs[k] = write() if runs is None else self.per_run(tables, runs[k], write)
        workers = WORKERS if workers is None else workers
        if len(todo) <= 1 or workers <= 1:
            for k, why in todo:
                _part, _primary, _extra, fn, args = items[k]
                finish(k, why, lambda fn=fn, args=args: fn(*args))
            return outs
        from concurrent.futures import as_completed

        from cuneiform.processes import pool as parallel
        # spawn on every OS, as on Windows: Linux's default fork copies a process holding threads (torch, OpenCV, a
        # pytest-xdist worker's) with their locks, and the forked workers hung on one forever (IDEAS I-280, I-284)
        one = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"), "1")
        old = {v: os.environ.get(v) for v in one}
        os.environ.update(one)                     # the spawned workers start with one thread each
        try:
            with parallel.executor(min(workers, len(todo)), initializer=_worker_init,
                                   initargs=(str(_atf_ref()),)) as ex:
                futs = {ex.submit(items[k][3], *items[k][4]): (k, why) for k, why in todo}
                for f in as_completed(futs):
                    k, why = futs[f]
                    finish(k, why, f.result)
        finally:
            for v, x in old.items():
                if x is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = x
        return outs

    def _fresh(self, tables: tuple[str, ...], part: str, primary: list[Path],
               extra: str) -> tuple[dict[str, Path], str | None]:
        """({table: parquet path}, None) when the part is fresh, else (paths, why it must be computed)."""
        safe = RC.part_file(part)
        out = {t: self._vdir(t) / f"{safe}.parquet" for t in tables}
        kf = self._vdir(tables[0]) / f"{safe}.key.json"
        code = self._code_key(tables)
        prim = sorted(self.rel(p) for p in primary)
        why = "not cached yet"
        if any(k.parent != kf.parent for k in kf.parent.parent.glob(f"*/{safe}.key.json")) \
                or (kf.parent.parent / f"{safe}.key.json").exists():     # another code version (or the flat layout)
            why = "its code changed"
        if kf.exists() and all(f.exists() for f in out.values()):
            try:
                k = json.loads(kf.read_text(encoding="utf-8"))
            except ValueError:
                k = {}
            if k.get("code") != code:
                why = "its code changed"
            elif k.get("primary") != prim or k.get("extra") != extra:
                why = "its source list changed"
            else:
                changed = [s for s, st in k.get("sources", {}).items() if self._stat(self._abs(s)) != st]
                if not changed:
                    return out, None
                why = f"{len(changed)} source(s) changed, e.g. {changed[0]}"
        return out, why

    def _write(self, tables: tuple[str, ...], part: str, out: dict[str, Path], primary: list[Path], extra: str,
               dfs: dict[str, pd.DataFrame], others: list[Path], why: str | None) -> None:
        safe = re.sub(r"[^\w.+-]", "_", part)
        kf = self._vdir(tables[0]) / f"{safe}.key.json"
        srcs = {self.rel(p): self._stat(p) for p in [*primary, *others]}
        for t, f in out.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
            df = dfs[t].reindex(columns=[c for c, _ in TABLES[t]])
            self.con.register("_w_df", df)
            sel = ", ".join(f'CAST("{c}" AS {ty}) AS "{c}"' for c, ty in TABLES[t])
            self.con.execute(f"COPY (SELECT {sel} FROM _w_df) TO '{tmp.as_posix()}' (FORMAT parquet)")
            self.con.unregister("_w_df")
            _replace(tmp, f)
        tmp = kf.with_name(f"{kf.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"code": self._code_key(tables), "primary": sorted(self.rel(p) for p in primary),
                                   "extra": extra, "sources": srcs, "built": time.strftime("%Y-%m-%d %H:%M:%S")}),
                       encoding="utf-8")
        _replace(tmp, kf)
        self.note(f"{part}: {why}")

    def _abs(self, rel: str) -> Path:
        if rel.startswith("benchmark/"):            # a stable name or a location (IDEAS I-287)
            return AR.benchmark_path(rel, self.root, must_exist=False)
        return self.data / rel[5:] if rel.startswith("data/") else self.root / rel

    def _prune(self, table: str, keep: set[str]) -> None:
        """Drop the cached parts of this code's version that no checkout needs any more (a deleted face set, run or
        log; KEEP: the parts this registry built). The cache is shared by the checkouts reading one data root: a part
        outside KEEP is deleted only when none of its recorded primary sources exists, in the checkout its extra names,
        else here or in the data root's checkout (regcache; IDEAS I-397)."""
        d = self._vpath(table)
        if d.exists():
            roots = [self.root, RC.home_of(self.data)]
            RC.prune(d, self._vpath(TABLE_PART[table][0]), keep, RC.checkout_of(self.root)[1],
                     lambda f, kf: RC.needed_elsewhere(f, kf, self._source_exists, roots))

    def _source_exists(self, rel: str, roots: list[Path]) -> bool:
        """Whether a recorded source path (Registry.rel) exists under the data root or one of the checkouts ROOTS."""
        if rel.startswith("data/"):
            return (self.data / rel[5:]).exists()
        return any((AR.benchmark_path(rel, r, must_exist=False) if rel.startswith("benchmark/") else r / rel).exists()
                   for r in dict.fromkeys(roots))

    def version(self) -> str:
        """A cheap key that changes when the evaluation-set tables can have changed: the benchmark files, the swap
        lists, the gold directory and the cache's key files (a recomputed part). For a caller that keeps what it read
        (the viewer); a query itself is always current."""
        if self.frames is not None:              # by content
            h = hashlib.sha1()
            for k, v in sorted(self.frames.items()):    # ty: pandas.util's __getattr__ is typed `-> object`
                h.update(k.encode() + (pd.util.hash_pandas_object(v, index=False).values.tobytes()
                                       if isinstance(v, pd.DataFrame) else str(v).encode()))
            return "frames:" + h.hexdigest()
        h = hashlib.sha1()
        keys = [k for t in TABLE_PART for k in self._vpath(t).glob("*.key.json")]
        for p in sorted([*(self.root / "benchmark").rglob("*"), *(self.data / "derived").glob("*_swaps.txt"),
                         self.data / "gold", *keys]):
            h.update(f"{p}|{self._stat(p)}\n".encode())
        return h.hexdigest()

    def built(self) -> str | None:
        """When the tablets cache was last computed (a frames registry: its "built" entry)."""
        if self.frames is not None:
            return self.frames.get("built")
        kf = self._vpath("tablets") / "all.key.json"
        return json.loads(kf.read_text(encoding="utf-8")).get("built") if kf.exists() else None

    def cache_state(self) -> list[dict[str, Any]]:
        """Every cached part of this code's versions: table, part, built, rows of sources (for `reg.py status`)."""
        out = []
        for kf in sorted(k for t in TABLE_PART for k in self._vpath(t).glob("*.key.json")):
            k = json.loads(kf.read_text(encoding="utf-8"))
            out.append({"table": kf.parent.parent.name, "part": kf.name[:-9], "built": k.get("built"),
                        "sources": len(k.get("sources", {}))})
        return out
