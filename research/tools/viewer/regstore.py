"""The viewer's registry store (IDEAS I-333): each page loads only the registry tables it needs, nothing is built in a
request thread, and a page whose tables are not ready yet says so instead of waiting blank.

One registry (cuneiform.registry.database.Registry, an in-process DuckDB) per generation. need(*tables) returns a Reader over
the current generation when those tables are ready; otherwise it queues them for the builder thread, ahead of the
warm-up, and raises Building, which the server answers with HTTP 202 and the build's progress ({"building": {...}});
the page shows "building the registry: scores (3 of 9 tables, 40 s)" and asks again. The server warms the tables of
WARM (the pages' tables, cheapest first; the corpus last) in the background from its start, so a page opened later
finds them ready.

  Reader     df / rows / execute on a DuckDB cursor of the generation's connection (several threads read at once while
             the builder builds), and only over ready tables: a query naming a table not built raises Building
             instead of building it in the request thread. Every other attribute is the Registry's.
  extra      tables the viewer derives (dash's cx: the corpus table reduced for the pivot), {name: (deps, fn(reg))}.
  refresh    a generation is replaced when the registry's version() changes (the benchmark files, swap lists, gold, a
             recomputed cache part: checked at most every CHECK_S seconds) or after TTL seconds: a new registry is
             built in the background with the tables the old one had, while the old one answers; then they swap.
  errors     a table whose build failed is reported (need raises Unavailable with the message: HTTP 503 and the page
             says why), and tried again after RETRY_S seconds; a registry that cannot be made at all likewise.
  sync       without the background thread (tests, scripts: background=False) need() builds what is missing inline,
             as the registry itself would.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import threading
import time
from collections import OrderedDict, deque

from cuneiform.registry import database as RG
from cuneiform.registry import connection as RCON

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

TTL = 600          # seconds a generation answers before it is rebuilt in the background
IDLE_S = 1.5       # the warm-up builds a table only after the server has had no request for this long
_TRAFFIC = {"active": 0, "last": 0.0}         # the server's requests (server.py calls request_started / _ended)
_TRAFFIC_LOCK = threading.Lock()


def request_started() -> None:
    with _TRAFFIC_LOCK:
        _TRAFFIC["active"] += 1
        _TRAFFIC["last"] = time.time()


def request_ended() -> None:
    with _TRAFFIC_LOCK:
        _TRAFFIC["active"] -= 1
        _TRAFFIC["last"] = time.time()


def busy() -> bool:
    """A page is being served, or was within IDLE_S: the warm-up waits (it competes for the interpreter with the
    requests: a page served during a warm-up build took 3 s instead of 0.3 s); a table a page asked for does not."""
    with _TRAFFIC_LOCK:
        return _TRAFFIC["active"] > 0 or time.time() - _TRAFFIC["last"] < IDLE_S
CHECK_S = 5.0      # seconds between version() checks
RETRY_S = 30.0     # seconds before a failed table is tried again


class Building(Exception):
    """The tables are being built: info is the progress the page shows (HTTP 202)."""

    def __init__(self, info: dict[str, Any]):
        super().__init__(info.get("message", "building"))
        self.info = info


class Unavailable(Exception):
    """The registry or a table could not be built (HTTP 503): the message says why."""


class Gen:
    def __init__(self, reg: RG.Registry, n: int):
        self.reg, self.n = reg, n
        # the readers' connection to the same database, made now: a cursor of the builder's busy connection could wait
        # for its query; each request then takes a cursor of this one
        self.rcon = reg.con.cursor()
        self.ready: set[str] = set(reg.ready)          # a registry of given frames has every table
        self.errors: dict[str, tuple[str, float]] = {}
        self.made = time.time()
        self.version: str | None = None
        self.cache: OrderedDict[Any, dict[str, Any]] = OrderedDict()


class Reader:
    """Queries over a generation's ready tables, on a cursor (thread-safe); the Registry's other attributes."""

    def __init__(self, store: Store, gen: Gen):
        self._store, self.gen = store, gen

    def __getattr__(self, k):
        return getattr(self.gen.reg, k)

    @property
    def generation(self) -> int:
        return self.gen.n

    def _check(self, query: str) -> None:
        miss = [t for t in self.gen.reg.tables_in(query) if t not in self.gen.ready]
        if miss:
            self._store.need(*miss)          # builds inline (sync) or raises Building

    def _run(self, query: str, params, how: Callable[[Any], Any]):
        self._check(query)
        cur = self.gen.rcon.cursor()
        try:
            return how(cur.execute(query, params or []))
        finally:
            cur.close()

    def df(self, query: str, params=None):
        return self._run(query, params, lambda c: c.df())

    def rows(self, query: str, params=None) -> list[tuple[Any, ...]]:
        return self._run(query, params, lambda c: c.fetchall())

    def execute(self, query: str, params=None):
        return self._run(query, params, RCON._Rows)

    def ensure(self, *names: str) -> None:
        miss = [n for n in names if n not in self.gen.ready]
        if miss:
            self._store.need(*miss)


class Store:
    def __init__(self, make: Callable[[], RG.Registry], extra: dict[str, Any] | None = None):
        self.make = make
        self.extra = extra or {}               # name -> (deps, fn(reg))
        self.lock = threading.RLock()          # the store's state (never held while building)
        self.build_lock = threading.Lock()     # one build at a time
        self.cur: Gen | None = None
        self.next: Gen | None = None
        self.n = 0
        self.queue: deque[tuple[Gen, str]] = deque()            # (gen, name), requested first, then the warm-up
        self.asked: set[tuple[int, str]] = set()                # (gen number, name) a page asked for: built at once, even while busy
        self.doing: dict[str, Any] | None = None
        self.done: list[dict[str, Any]] = []   # the builds of the current warm-up / refresh: name, seconds, parts
        self.background = False
        self.thread: threading.Thread | None = None
        self.wake = threading.Event()
        self.make_error: tuple[str, float] | None = None
        self.checked = 0.0

    # ---- the generations --------------------------------------------------------------------------------------------
    def _make(self) -> Gen | str:
        """A new generation, or why the registry could not be made (also kept in make_error, with the time)."""
        try:
            reg = self.make()
        except (Exception, SystemExit) as e:  # noqa: BLE001 (a missing source, an unreadable cache: said on the page)
            why = f"{type(e).__name__}: {e}"
            self.make_error = (why, time.time())
            return why
        self.make_error = None
        self.n += 1
        return Gen(reg, self.n)

    def _current(self) -> Gen:
        if self.cur is None:
            if self.make_error and time.time() - self.make_error[1] < RETRY_S and self.background:
                raise Unavailable(f"the registry could not be made ({self.make_error[0]})")
            g = self._make()
            if isinstance(g, str):
                raise Unavailable(f"the registry could not be made ({g})")
            self.cur = g
            self.checked = time.time()
        elif self.next is None and not (self.queue or self.doing is not None)                 and time.time() - self.checked >= (CHECK_S if self.background else 0):
            # never while building: the parts being written change version() (a new generation each check)
            self.checked = time.time()
            self._maybe_refresh(self.cur)
        return self.cur

    def _maybe_refresh(self, g: Gen, *, force: bool = False) -> None:
        """Start a new generation (background), or replace the current one G (sync), when the sources changed."""
        stale = force or time.time() - g.made > TTL
        probe = None
        if not stale:
            try:
                probe = self.make()
                stale = probe.version() != (g.version or g.reg.version())
            except (Exception, SystemExit):  # noqa: BLE001 (the current generation keeps answering)
                return
        if not stale:
            return
        if probe is None:
            ng = self._make()
            if isinstance(ng, str):
                return
        else:
            self.n += 1
            ng = Gen(probe, self.n)
        if not self.background:
            self.cur = ng
            return
        self.next = ng
        self.done = []
        todo = [t for t in self._order(g.ready) if t not in ng.ready]
        for t in todo:
            self.queue.append((ng, t))
        if not todo:
            self._swap()
        self.wake.set()

    def _swap(self) -> None:
        if self.next is not None:
            self.cur, self.next = self.next, None

    def _order(self, names: Iterable[str]) -> list[str]:
        wanted = set(names)
        first: list[str] = [*WARM, *self.extra]
        return [t for t in first if t in wanted] + sorted(wanted - set(first))

    # ---- asking for tables ------------------------------------------------------------------------------------------
    def need(self, *names: str) -> Reader:
        """A Reader over the current generation once NAMES are built; else Building (background) or built now (sync)."""
        with self.lock:
            g = self._current()
            miss = [n for n in names if n not in g.ready]
            if not miss:
                return Reader(self, g)
            for n in miss:
                err = g.errors.get(n)
                if err and time.time() - err[1] < RETRY_S:
                    raise Unavailable(f"registry table {n} could not be built: {err[0]}")
            if self.background:
                ahead = [(g, n) for n in miss]
                self.asked |= {(g.n, n) for n in miss}
                rest = [x for x in self.queue if x not in ahead]
                self.queue.clear()
                self.queue.extend(ahead + rest)
                self.wake.set()
                raise Building(self.progress(miss))
        for n in miss:                                   # sync: build here, as the registry would
            self._build(g, n)
            if n in g.errors:
                raise Unavailable(f"registry table {n} could not be built: {g.errors[n][0]}")
        return Reader(self, g)

    def ready(self, *names: str) -> bool:
        with self.lock:
            return self.cur is not None and all(n in self.cur.ready for n in names)

    def cached(self, reader: Reader, key, fn):
        """fn() once per generation and key (the pivots: one GROUP BY each); a bounded LRU."""
        g = reader.gen
        with self.lock:
            if key in g.cache:
                g.cache.move_to_end(key)
                return {**g.cache[key], "cached": True}
        out = fn()
        with self.lock:
            g.cache[key] = out
            while len(g.cache) > 256:
                g.cache.popitem(last=False)
        return {**out, "cached": False}

    def refresh(self) -> None:
        """Rebuild now (the corpus page's reload): a new generation, built in the background while this one answers."""
        with self.lock:
            if self.cur is None:
                return
            if self.next is None:
                self._maybe_refresh(self.cur, force=True)

    # ---- building ---------------------------------------------------------------------------------------------------
    def _build(self, g: Gen, name: str) -> None:
        with self.build_lock:
            if name in g.ready:
                return
            t0, k = time.time(), len(g.reg.rebuilt)
            with self.lock:
                self.doing = {"table": name, "since": t0, "gen": g.n, "parts0": k}
            try:
                if name in self.extra:
                    deps, fn = self.extra[name]
                    for d in deps:
                        if d not in g.ready:
                            g.reg.ensure(d)
                    fn(g.reg)
                else:
                    g.reg.ensure(name)
            except (Exception, SystemExit) as e:  # noqa: BLE001 (a sys.exit on a missing input too: said on the page)
                with self.lock:
                    g.errors[name] = (f"{type(e).__name__}: {e}", time.time())
                    self.doing = None
                return
            with self.lock:
                g.ready |= set(g.reg.ready) | {name}
                g.errors.pop(name, None)
                g.version = None if g.reg.frames is not None else g.reg.version()
                self.done.append({"table": name, "s": round(time.time() - t0, 1), "parts": len(g.reg.rebuilt) - k,
                                  "gen": g.n})
                self.doing = None

    def _loop(self) -> None:
        while True:
            self.wake.wait(timeout=CHECK_S)
            while True:
                with self.lock:
                    if not self.queue:
                        self.wake.clear()
                        if self.next is not None:
                            self._swap()
                        break
                    g, name = self.queue[0]
                    wait = (g.n, name) not in self.asked and busy()
                    if not wait:
                        self.queue.popleft()
                if wait:                          # the warm-up: only while no page is being served
                    time.sleep(0.25)
                    continue
                with self.lock:
                    if g is not self.cur and g is not self.next:
                        continue
                    if name in g.ready or (name in g.errors and time.time() - g.errors[name][1] < RETRY_S):
                        continue
                self._build(g, name)

    def start(self, warm: list[str] | None = None) -> None:
        """The builder thread, warming WARM (or `warm`) from now: requested tables go ahead of it."""
        with self.lock:
            self.background = True
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, name="registry-builder", daemon=True)
                self.thread.start()
            try:
                g = self._current()
            except Unavailable:
                return
            for t in warm if warm is not None else [*WARM, *self.extra]:
                if t not in g.ready:
                    self.queue.append((g, t))
            self.wake.set()

    # ---- what the pages show ----------------------------------------------------------------------------------------
    def progress(self, need=()) -> dict[str, Any]:
        with self.lock:
            g = self.next or self.cur
            names = list(dict.fromkeys([*(n for _, n in self.queue), *([self.doing["table"]] if self.doing is not None else [])]))
            done = [d for d in self.done if g and d["gen"] == g.n]
            d = self.doing
            doing = None if d is None else {
                "table": d["table"], "s": round(time.time() - d["since"], 1),
                "parts": len(g.reg.rebuilt) - d["parts0"] if g and g.n == d["gen"] else 0}
            n_done = len(done)
            msg = ("building the registry: " + (f"{doing['table']} ({doing['s']:.0f} s"
                                                + (f", {doing['parts']} cached part(s) recomputed" if doing["parts"] else "")
                                                + ")" if doing is not None else "queued")
                   + f"; {n_done} of {n_done + len(names)} tables done"
                   + ("" if not need or (doing is not None and doing["table"] in need) else f"; this page waits for {', '.join(need)}, next"))
            return {"need": list(need), "doing": doing, "queued": [n for n in names if doing is None or n != doing["table"]],
                    "done": done, "of": n_done + len(names), "message": msg,
                    "refreshing": self.next is not None}

    def info(self) -> dict[str, Any]:
        with self.lock:
            g = self.cur
            return {"generation": g.n if g else 0,
                    "built": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(g.made)) if g else None,
                    "ready": sorted(g.ready) if g else [], "ttl_s": TTL, "refreshing": self.next is not None,
                    "background": self.background,
                    "errors": {k: v[0] for k, v in (g.errors.items() if g else [])},
                    "make_error": self.make_error[0] if self.make_error else None,
                    "building": self.progress() if (self.queue or self.doing is not None) else None,
                    # a table a page asked for is still queued or being built (the warm-up aside)
                    "asked": any((qg.n, qn) in self.asked for qg, qn in self.queue)
                    or bool(self.doing and (self.doing["gen"], self.doing["table"]) in self.asked)}


# The tables each page needs (what the warm-up builds, in this order: the cheap pages first, the corpus last). A table
# being built is not interrupted: a page asking for another waits for it (its 202 says so), so the tables that are slow
# to recompute after a code change (scores: one part per run, minutes cold) come after the training tables.
NEEDS = {
    "tablet list": ("tablets", "issues", "labels"),
    "training": ("models", "epochs", "lineage", "comparisons", "vocab"),
    "headlines": ("runs", "records", "record_recipe", "record_scores"),
    "tablet card": ("sets", "faces", "copies", "line_sets", "photo_evidence", "corpus_atf", "ebl_fragments", "scores",
                    "unscored"),
    "corpus": ("corpus",),
}
WARM = list(dict.fromkeys(t for ts in NEEDS.values() for t in ts))
