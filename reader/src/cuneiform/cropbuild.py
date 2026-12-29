"""One tablet of a face-crop build (python -m cuneiform.crop_set_build), and the tablets of a build run on WORKERS processes
(IDEAS I-574: the OB backlog, 17,186 tablets, took ~10 h on one process).

A tablet's work is build(pid): load its photo, choose its faces (the view filter, or bare segment_faces under a legacy
override), write its face crops and edge strips into the set's folders, and return what the manifests record of it (a
Tablet). The crops and strips of one tablet are named by its id, so no two tablets write the same file. The parent
alone holds the manifests, the view filter's record and the checkpoint (build_crops.Partial): it takes the Tablets in
the order of its list (run() takes the results back in that order whatever worker finishes first) and enters each, so the manifests, the
record (an insertion-ordered dict) and every checkpoint are those of one process, tablet for tablet. WORKERS is a speed
setting only (feature_flags: "worker, thread and process counts change no number"); it is not in the builders' strings,
so a build stopped at one count resumes at another. WORKERS=1 runs build() in this process, the same function the
workers run (one pipeline, no second path); a worker that dies stops the run, never falls back to serial (rule 4).

The default count is bounded by memory and cores: min(cpu_count - 2, (free memory - RESERVE_MB) // WORKER_MB), at
least 1; free memory is free_memory.free_mb (on Windows the commit charge left), read when the build starts. WORKER_MB is
a worker's measured peak, rounded up: I-574 measured 1.0-1.65 GB a worker (a spawned interpreter with OpenCV and numpy,
the photo decoded and the segmentation's working copies) on 100 OB backlog photos (8 MB a JPEG on average). A worker
runs OpenCV on cpu_count // WORKERS threads (cv2.setNumThreads), so the processes do not oversubscribe the cores; the
thread count changes no crop (I-574: 1 process on all threads and 4 on 4 threads wrote byte-identical crops, strips and
manifests for those 100 tablets, and the same crops as the OB build's first 1,400; the one order-sensitive call,
connectedComponentsWithStats, gave the same stats at 16, 4 and 1 threads in I-574's review). A caller that caps the CPU
(selftrain_pool.py crops --threads) sets WORKERS=1."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import ConfigError, CuneiformError
from cuneiform import facecrops as FC, imaging as I, viewfilter as VF
from cuneiform.processes import pool as parallel

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

ENV = "WORKERS"
WORKER_MB = 2000          # a worker's peak commit, MB (I-574: at most 1.65 GB on 100 OB backlog photos; rounded up)
RESERVE_MB = 4000         # left free for the GPU job's growth, the agents' shells and the parent's manifests
SPARE_CORES = 2           # cores left to the GPU job's loader and the machine
AHEAD = 4                 # tasks in flight per worker: enough to keep each busy, few to cancel on a stop


@dataclass(frozen=True)
class Spec:
    """What every worker needs to build any tablet of one set (pickled once to each worker)."""
    out: str                                   # the face-crop folder
    builder: str                               # faces.json's builder (CropSet; the worker writes no manifest)
    quality: int
    photos: str                                # <pid>.jpg is here
    vfilter: str | None                        # the view filter's version; None or "": a legacy override, bare faces
    types: Mapping[str, str | None] = field(default_factory=dict)   # pid -> CDLI object_type (the view filter's input)
    edges_out: str | None = None               # the edge-strip folder; None: no edge set (a legacy override)
    edges_builder: str = ""


@dataclass(frozen=True)
class Tablet:
    """What the manifests and the view filter's record hold of one tablet."""
    pid: str
    faces: dict[str, Any]                      # faces.json's entry
    edges: tuple[dict[str, Any], str] | None   # edges.json's entry and photo_sha1 (None without an edge set)
    view_filter: dict[str, Any] | None         # view_filter.json's entry; None: the filter neither changed nor took


class _Worker:
    """A process's Spec and writers (_init)."""

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.cs = FC.CropSet(spec.out, spec.builder, quality=spec.quality)
        self.es = (FC.EdgeSet(spec.edges_out, spec.edges_builder, spec.out, quality=spec.quality)
                   if spec.edges_out is not None else None)


_WORKER: list[_Worker] = []                    # this process's, once _init has run


def _init(spec: Spec, threads: int | None = None) -> None:
    """This process's Spec and writers; THREADS: OpenCV's threads in a worker (None: OpenCV's own, in this process)."""
    if threads is not None:
        import cv2
        cv2.setNumThreads(threads)
    _WORKER[:] = [_Worker(spec)]


def add_edges(es: FC.EdgeSet, pid: str, im: Any, faces: list[I.Face], photo_sha1: str) -> int:
    """One tablet's edge strips (imaging.edge_strips) cut from FACES, the views its face crops were cut from, with the
    size of its obverse crop (imaging.crop of the same box: the crop the face set writes); returns strips written."""
    obv = next((f for f in faces if f.name == "obverse"), None)
    size = None
    if obv is not None:
        h, w = I.crop(im, obv.box).shape[:2]
        size = (w, h)
    strips, absent = I.edge_strips(im, faces)
    return es.add(pid, strips, absent, size, photo_sha1=photo_sha1)


def build(pid: str) -> Tablet:
    """Build one tablet with this process's Spec (_init): write its crops and strips, return its entries."""
    w = _WORKER[0]
    spec, cs, es = w.spec, w.cs, w.es
    ph = Path(spec.photos) / f"{pid}.jpg"
    im = I.load(ph)
    rec = None
    if spec.vfilter not in (None, ""):
        ch = VF.faces(im, spec.types.get(pid), version=spec.vfilter)
        if ch.artefacts or ch.rule not in (None, ""):
            rec = ch.record()
        faces = ch.faces
    else:
        faces = I.segment_faces(im)
    cs.tablets = {}                            # the writers keep one tablet: the parent holds the manifests
    cs.from_segmentation(pid, im, faces)
    edges = None
    if es is not None:
        es.tablets, es.photo_sha1 = {}, {}
        add_edges(es, pid, im, faces, hashlib.sha1(ph.read_bytes()).hexdigest())
        edges = (es.tablets[pid], es.photo_sha1[pid])
    return Tablet(pid, cs.tablets[pid], edges, rec)


def run(spec: Spec, pids: list[str], workers: int) -> Iterator[Tablet]:
    """The Tablets of PIDS in their order: built in this process for WORKERS 1, else on a spawn executor of WORKERS
    processes (one tablet a task, at most AHEAD tasks per worker in flight, taken back in the order of PIDS). A tablet
    that fails raises its own error (as in one process); a worker that dies (killed, out of memory, a native crash)
    breaks the executor and stops the run, never a hang (a multiprocessing.Pool would wait forever on its lost task)
    and never a serial fallback (rule 4). Leaving early (an error, ^C) cancels the tasks not started."""
    if workers == 1:
        _init(spec)
        try:
            yield from map(build, pids)
        finally:
            _WORKER.clear()
        return
    from collections import deque
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    n = min(workers, max(1, len(pids)))
    threads = max(1, (os.cpu_count() or 1) // n)
    ex = parallel.executor(n, initializer=_init, initargs=(spec, threads))
    try:
        todo, flight = iter(pids), deque[Future[Tablet]]()
        for pid in todo:
            flight.append(ex.submit(build, pid))
            if len(flight) >= AHEAD * n:
                break
        while flight:
            t = flight.popleft().result()
            nxt = next(todo, None)
            if nxt is not None:
                flight.append(ex.submit(build, nxt))
            yield t
    except BrokenProcessPool as e:
        raise CuneiformError(subject="crop build", reason=f"a worker of the {n} died ({e}); the build stopped at its last "
                                                          f"checkpoint (RESUME=1 continues it; fewer {ENV} if memory "
                                                          "ran short)") from e
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def default_workers(free_mb: int | None = None, cpus: int | None = None) -> int:
    """min(cpu_count - SPARE_CORES, (free memory - RESERVE_MB) // WORKER_MB), at least 1 (the module doc)."""
    if free_mb is None:
        from cuneiform.processes import free_memory
        free_mb = free_memory.free_mb()
    cpus = os.cpu_count() if cpus is None else cpus
    if cpus is None:
        raise ConfigError(reason=f"os.cpu_count() is unknown: set {ENV} (rule 4)", setting=ENV)
    return max(1, min(cpus - SPARE_CORES, (free_mb - RESERVE_MB) // WORKER_MB))


def workers_setting(env: Mapping[str, str] | None = None) -> tuple[int, str]:
    """(worker count, where it came from): $WORKERS, else default_workers(). A value that is not a positive int stops;
    an empty $WORKERS counts as unset."""
    env = os.environ if env is None else env
    raw = env.get(ENV, "")
    if raw == "":
        return default_workers(), (f"default: min(cpu_count - {SPARE_CORES}, (free memory - {RESERVE_MB} MB) // "
                                   f"{WORKER_MB} MB a worker)")
    if not re.fullmatch(r"[1-9][0-9]*", raw):
        raise ConfigError(subject=f"{ENV}={raw!r}", reason="a positive int is required (rule 4)", setting=ENV)
    return int(raw), ENV
