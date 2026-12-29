"""I-636: the face trainer's loader streams, so that a run resumed at an epoch boundary draws the epochs an
uninterrupted run draws (the same faces in the same batches, the same augmentation), for checkpoints written since.

What an epoch draws from:
- the batch sampler (train_face.EpochBatches: the shuffle, PERIOD_BALANCE's sample, BATCH_SHAPE's grid shift):
  python's random in the main process, which state.pt "rng" keeps. A new multi-worker loader asks the sampler for two
  passes and drops the first, an eager draw. A fresh run keeps that dropped pass (every past run and batch_memory's
  replay drew it); a resume defers it (Deferred), so its next epoch is the pass the uninterrupted run drew next.
- augmentation, in each persistent worker (or the main process with TRAIN_WORKERS=0): python's random and numpy's
  global stream (facectc.augment_face) and the salted generators made from the process's torch seed (MASKING,
  AUGMENT, LINE_CUT: Generators). Every batch carries its worker's streams after it (Collate); state.pt KEY keeps the
  last one per worker, and a resume with the same worker count restores each in its new worker before its first face
  (or, with no workers, numpy's and the generators in the main process; python's comes back from "rng").

A state.pt without KEY (written before I-636) resumes as it always did: the dropped pass is drawn and the workers'
streams start again from their seeds, which the epoch-1 workers had. A changed worker count keeps the sampler's order
but cannot continue the workers' streams: they start from their seeds. Both say so in the log. Nothing here changes a
fresh run's draws. intermediate_ctc (I-454) keeps its own copy of the workers' python and numpy streams only, so an
INTERMEDIATE_CTC resume with MASKING, AUGMENT or LINE_CUT restarts those generators. Not kept at all: torch's global
streams (nothing in training draws from them: no dropout or drop path, and the loader's base seed, drawn after the same
setup, comes out the same), and the GPU kernels' own nondeterminism, which an uninterrupted run has too.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import FunctionType

import numpy as np
import torch

KEY = "loader_streams"


def worker_state() -> tuple[Any, ...]:
    # Plain types only, including the NumPy MT19937 key, so statept can inspect the checkpoint.
    kind, keys, pos, has_gauss, cached = np.random.get_state()  # noqa: NPY002 - augment_photo uses this stream
    # Compact strings avoid thousands of recursive pin_memory calls per batch. Raw bytes
    # would need _codecs.encode in a protocol-2 torch checkpoint, rejected by statept.
    version, words, gauss = random.getstate()
    return ((version, np.asarray(words, dtype="<u4").tobytes().hex(), gauss),
            (kind, keys.tobytes().hex(), pos, has_gauss, cached))


def set_python(py: tuple[int, str, float | None]) -> None:
    random.setstate((py[0], tuple(np.frombuffer(bytes.fromhex(py[1]), dtype="<u4").tolist()), py[2]))


def set_numpy(state: tuple[Any, ...]) -> None:
    kind, keys, *rest = state
    np.random.set_state((kind, np.frombuffer(bytes.fromhex(keys), dtype=np.uint32), *rest))  # noqa: NPY002 - resume augment_photo


class Generators:
    """A loader process's salted generators (facectc.mask_rng, augment_rng, linecut.rng), each made at its first use
    from the process's torch seed (a worker's seed, else torch.initial_seed(): TRAIN_SEED), by the maker's name
    (module and qualified name: each maker a module-level function)."""

    def __init__(self) -> None:
        self.made: dict[str, np.random.Generator] = {}

    def get(self, make: FunctionType) -> np.random.Generator:
        name = f"{make.__module__}.{make.__qualname__}"
        if name not in self.made:
            w = torch.utils.data.get_worker_info()
            self.made[name] = make(w.seed if w is not None else torch.initial_seed())
        return self.made[name]

    def state(self) -> dict[str, Any]:
        return {name: g.bit_generator.state for name, g in sorted(self.made.items())}

    def restore(self, states: dict[str, Any]) -> None:
        for name, s in states.items():
            g = np.random.Generator(getattr(np.random, s["bit_generator"])())
            g.bit_generator.state = s
            self.made[name] = g


def process_state(dataset: Any) -> dict[str, Any]:
    """This loader process's streams: python's and numpy's (worker_state) and DATASET's generators."""
    return {"streams": worker_state(), "generators": dataset.gens.state()}


def worker_process_state() -> dict[str, Any]:
    worker = torch.utils.data.get_worker_info()
    if worker is None:
        raise RuntimeError("worker state requires a loader worker")
    return process_state(worker.dataset)


@dataclass
class Collate:
    """COLLATE's batch, then the worker's id and its streams after the batch (STATE)."""
    collate: Any
    state: Callable[[], Any] = worker_state

    def __call__(self, batch: list[Any]) -> tuple[Any, ...]:
        worker = torch.utils.data.get_worker_info()
        if worker is None:
            raise RuntimeError("worker state requires a loader worker")
        return (*self.collate(batch), worker.id, self.state())


@dataclass
class Deferred:
    sampler: Iterable[list[int]]

    def __iter__(self) -> Iterator[list[int]]:
        yield from self.sampler


@dataclass
class Streams:
    """An ordinary (not INTERMEDIATE_CTC) run's loader streams; train_face reaches it through intermediate_ctc.Probe."""
    workers: int
    states: dict[int, Any] = field(default_factory=dict)
    resumed: bool = False
    dataset: Any = None

    def loader(self, dataset: Any, sampler: Any, collate: Any, start: int) -> dict[str, Any]:
        if not self.workers:
            self.dataset = dataset
            if 0 in self.states:              # numpy's and the generators; python's came back from state.pt "rng"
                set_numpy(self.states[0]["streams"][1])
                dataset.gens.restore(self.states[0]["generators"])
            return {"batch_sampler": sampler, "collate_fn": collate}
        return {"batch_sampler": Deferred(sampler) if start and self.resumed else sampler,
                "collate_fn": Collate(collate, worker_process_state), "worker_init_fn": self.restore}

    def restore(self, index: int) -> None:
        """worker_init_fn: worker INDEX's streams as the run that wrote state.pt left them (none: from its seed)."""
        if index in self.states:
            py, numpy_state = self.states[index]["streams"]
            set_python(py)
            set_numpy(numpy_state)
            worker = torch.utils.data.get_worker_info()
            if worker is None:
                raise RuntimeError("worker_init_fn outside a loader worker")
            cast("Any", worker.dataset).gens.restore(self.states[index]["generators"])

    def batches(self, loader: Any) -> Iterator[Any]:
        if not self.workers:
            yield from loader
            return
        for *batch, worker, state in loader:
            self.states[worker] = state
            yield tuple(batch)

    def state(self) -> dict[str, Any]:
        if not self.workers:
            self.states = {0: process_state(self.dataset)}
        return {KEY: {"workers": self.workers, "states": self.states}}

    def resume(self, state: dict[str, Any]) -> None:
        saved = state.get(KEY)
        if saved is None:
            print("state.pt records no loader streams (written before I-636): resumed as before, so "
                  + ("the sampler skips one pass and " if self.workers else "numpy's stream and ")
                  + "the augmentation streams start again from their seeds", flush=True)
            return
        self.resumed = True
        if saved["workers"] != self.workers:
            print(f"state.pt was written with {saved['workers']} loader workers, this run has {self.workers}: the "
                  "sampler order continues, the augmentation streams start again from their seeds", flush=True)
            return
        self.states = dict(saved["states"])      # a copy: the epochs update it, never the checkpoint read
