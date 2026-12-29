"""GPU memory watch for training (IDEAS I-267, FINDINGS §86 item 108).

Why: on Windows (WDDM) a CUDA allocation that does not fit the card's dedicated memory does not fail; the driver
places it in shared system memory ("sysmem fallback"), and every later kernel that touches it crosses PCIe. PyTorch's
caching allocator frees its cached blocks only when an allocation fails, which then never happens, so after one
outsized batch the process keeps its peak's segments, part of them in system memory, for the rest of the run: the MB
refresh went from 0.13 to 0.6-0.9 s a step at the first batch that set a new memory peak (mb-face-07 epoch 17 step 4,
mb-face-07r1 epoch 1 step 378 and epoch 5 step 184) and never recovered. expandable_segments (which would let the
allocator return memory) is not supported on Windows (torch 2.11).

What `Watch` does (train_face.py and profile_face.py; a no-op off the GPU):
  * the cache release (always on: adopted after the GPU check jobs/2026-11-29_i267-gpu-mem-check.sh, §86 item 108;
    the flag CACHE_RELEASE retired by I-338, its off path deleted): torch.cuda.empty_cache() before and after the epoch-end val pass, and after any training step that leaves
    the allocator holding more than RELEASE_FRAC of the memory this process can use. The caller drops the step's
    tensors first (train_face deletes the logits, log-probabilities, loss and targets), since empty_cache can free
    only segments that hold no live tensor. `budget` = what cudaMemGetInfo calls free at the start of training plus
    what the process holds then; refreshed every progress line but never raised above its start (after a spill,
    reserved counts the shared bytes too, so the sum would grow past the card). Freed cached blocks hold no values
    any later computation reads; the one known channel by which a release can change a number is cuDNN's plan choice,
    which (Conv_v8 heuristics, from the PyTorch source as recalled, not checked here) skips plans whose workspace
    exceeds free memory and the largest cached block: under memory pressure a run with and without releases may pick
    different plans for a shape, a rounding-level difference. GPU training is not bitwise reproducible anyway (CUDA
    CTC's backward), so the check job compares eval-mode logits planned under each arm's memory state. A batch whose
    live tensors exceed the card still spills, for that step only.
  * Records per epoch, reset each epoch: the training part's and the val pass's peak allocated and peak reserved
    memory, the largest padded batch (faces x H/16 x W/4 cells, the shape the trunk and the LSTMs run on), the
    releases, and the allocator's alloc retries and OOMs; meta.json "gpu_memory" (GPU runs only).
  * Warns loudly: peak reserved above WARN_RESERVED of the card; peak allocated above the budget (that batch spilled
    whatever the cache does); releases in more than WARN_RELEASE_SHARE of an epoch's steps, and more than 3 (thrashing: the batches
    themselves fill the budget, or another process holds the card); this process's shared GPU memory (Windows
    performance counter "GPU Process Memory", Shared Usage, read through PDH: under 1 ms, every progress line and
    epoch end) above WARN_SHARED_GB. A counter that cannot be read is said once in the log and counted in the record
    (never read as 0). Pinned host memory (PIN_MEMORY) may count as shared usage: a healthy run's reading is in its
    epoch lines (the check job reports it before the peak).
Spill cannot be read from torch. By hand: Task Manager > Performance > GPU, "Shared GPU memory"; or PowerShell
  Get-Counter '\\GPU Process Memory(pid_<PID>*)\\Shared Usage','\\GPU Process Memory(pid_<PID>*)\\Dedicated Usage'
and in the training log a step time several times the run's earlier blocks with free RAM dropping by about the
shared amount."""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

GB = 2 ** 30
RELEASE_FRAC = 0.85       # release cached blocks when reserved exceeds this share of the budget
WARN_RESERVED = 0.90      # of the card's total memory
WARN_SHARED_GB = 0.5      # this process's shared (system) GPU memory: a spill
WARN_RELEASE_SHARE = 0.05  # releases in more than this share of an epoch's steps: thrashing


def padded_cells(shape: Sequence[int]) -> int:
    """Grid cells the model runs on for an input batch of shape (B[, C], H, W): B x H//16 x W//4 (padding included)."""
    return int(shape[0]) * (int(shape[-2]) // 16) * (int(shape[-1]) // 4)


class SharedCounter:
    """This process's dedicated and shared GPU memory in GB from the Windows performance counters "GPU Process
    Memory" (PDH, English names; summed over the process's adapters). read() is None when it cannot read them (not
    Windows, no counter set: `why` says why; a failed call, an invalid value, or no instance for this pid: `last_error`
    says which), never a guessed 0."""
    PDH_FMT_LARGE = 0x400
    PDH_MORE_DATA = 0x800007D2

    def __init__(self, pid: int | None = None) -> None:
        self.pid = os.getpid() if pid is None else pid
        self.why: str | None = None
        self.last_error: str | None = None
        self._q = None
        if sys.platform != "win32":
            self.why = "not Windows"
            return
        try:
            import ctypes
            self._ct = ctypes
            self._pdh = ctypes.WinDLL("pdh.dll")
            q = ctypes.c_void_p()
            if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(q)):
                raise OSError("PdhOpenQueryW failed")
            self._c = {}
            for k, name in (("dedicated", "Dedicated Usage"), ("shared", "Shared Usage")):
                c = ctypes.c_void_p()
                r = self._pdh.PdhAddEnglishCounterW(q, f"\\GPU Process Memory(*)\\{name}", None, ctypes.byref(c))
                if r:
                    raise OSError(f"PdhAddEnglishCounterW({name}) returned {r & 0xFFFFFFFF:#x}")
                self._c[k] = c
            self._q = q
        except OSError as e:
            self.why = f"GPU Process Memory counters unavailable: {e}"

    def read(self) -> dict[str, float] | None:
        if self._q is None:
            return None
        ct = self._ct

        class Value(ct.Structure):
            _fields_ = [("status", ct.c_uint32), ("large", ct.c_longlong)]  # noqa: RUF012

        class Item(ct.Structure):
            _fields_ = [("name", ct.c_wchar_p), ("value", Value)]  # noqa: RUF012

        def fail(why: str) -> None:
            self.last_error = why
            return

        if r := self._pdh.PdhCollectQueryData(self._q):
            return fail(f"PdhCollectQueryData returned {r & 0xFFFFFFFF:#x}")
        out, pre = {}, f"pid_{self.pid}_"
        for k, c in self._c.items():
            size, n = ct.c_uint32(0), ct.c_uint32(0)
            r = self._pdh.PdhGetFormattedCounterArrayW(c, self.PDH_FMT_LARGE, ct.byref(size), ct.byref(n), None)
            if (r & 0xFFFFFFFF) != self.PDH_MORE_DATA:
                return fail(f"PdhGetFormattedCounterArrayW returned {r & 0xFFFFFFFF:#x}")
            buf = (ct.c_byte * size.value)()
            if r := self._pdh.PdhGetFormattedCounterArrayW(c, self.PDH_FMT_LARGE, ct.byref(size), ct.byref(n), buf):
                return fail(f"PdhGetFormattedCounterArrayW returned {r & 0xFFFFFFFF:#x}")
            items = ct.cast(buf, ct.POINTER(Item))
            mine = [items[i].value for i in range(n.value) if items[i].name and items[i].name.startswith(pre)]
            if not mine:
                return fail(f"no GPU Process Memory instance for pid {self.pid}")
            if any(v.status not in (0, 1) for v in mine):   # PDH_CSTATUS_VALID_DATA / NEW_DATA
                return fail(f"invalid counter status {[hex(v.status) for v in mine]}")
            out[k] = sum(v.large for v in mine) / GB
        self.last_error = None
        return out


class Watch:
    """See the module docstring. `cuda` is torch.cuda (a stand-in in tests); off the GPU every method does nothing
    and record() is None."""

    def __init__(self, on_gpu: bool, cuda: Any = None, counter: Any = None,
                 log: Callable[[str], object] | None = None) -> None:
        self.on = on_gpu
        self.log = log or (lambda m: print(m, flush=True))
        if not on_gpu:
            return
        if cuda is None:
            import torch
            cuda = torch.cuda
        self.cuda = cuda
        self.counter = SharedCounter() if counter is None else counter
        self.card = cuda.get_device_properties(0).total_memory / GB
        self.epochs: dict[int, dict[str, Any]] = {}
        self.warnings: list[str] = []
        self.budget0: float = self._held()
        self.budget = self.budget0
        self.reads, self.reads_failed, self._said_fail = 0, 0, False
        if getattr(self.counter, "why", None):
            self.log(f"GPU memory: {self.counter.why}; spill (shared GPU memory) is not watched: see "
                     "cuneiform/gpumem.py for the manual check")
        self.log(f"GPU memory: card {self.card:.1f} GB, this process can hold {self.budget:.1f} GB; cache release "
                 f"on (cached blocks released at the val pass and above {RELEASE_FRAC:.0%} of that)")
        self._new_epoch()

    def _held(self) -> float:
        """What the process can hold now (GB): free + reserved."""
        free, _total = self.cuda.mem_get_info()
        return (free + self.cuda.memory_reserved()) / GB

    def _budget(self) -> None:
        """What the process can hold now, never above the start's (a spill inflates reserved)."""
        self.budget = min(self._held(), self.budget0)

    def _new_epoch(self) -> None:
        self.cur: dict[str, Any] = {"steps": 0, "releases": 0, "peak_batch": None, "shared_max_gb": None}
        st = self.cuda.memory_stats()
        self._retries0, self._ooms0 = st.get("num_alloc_retries", 0), st.get("num_ooms", 0)
        self.cuda.reset_peak_memory_stats()

    def _empty(self) -> None:
        self.cuda.empty_cache()

    def _shared(self) -> dict[str, float] | None:
        if self.counter is None or getattr(self.counter, "why", None):
            return None
        s = self.counter.read()
        self.reads += 1
        if s is None:
            self.reads_failed += 1
            if not self._said_fail:
                self._said_fail = True
                self.log(f"  GPU memory: the shared-memory counter could not be read "
                         f"({getattr(self.counter, 'last_error', None)}): spill not watched for that reading "
                         "(counted in meta.json gpu_memory shared_reads_failed)")
            return None
        m = self.cur["shared_max_gb"]
        self.cur["shared_max_gb"] = round(max(s["shared"], m or 0.0), 3)
        return s

    def step(self, x_shape: Sequence[int], step: int) -> None:
        """After a training step (input batch shape B, C, H, W, its 1-based index in the epoch), once the caller has
        dropped the step's own tensors (empty_cache frees only segments with no live tensor)."""
        if not self.on:
            return
        self.cur["steps"] += 1
        c = padded_cells(x_shape)
        pb = self.cur["peak_batch"]
        if pb is None or c > pb["cells"]:
            self.cur["peak_batch"] = {"step": step, "faces": int(x_shape[0]), "h": int(x_shape[-2]),
                                      "w": int(x_shape[-1]), "cells": c}
        if self.cuda.memory_reserved() / GB > RELEASE_FRAC * self.budget:
            self._empty()
            self.cur["releases"] += 1

    def note(self) -> str:
        """Suffix for the 200-step progress line: reserved memory and, on Windows, shared (spilled) memory."""
        if not self.on:
            return ""
        self._budget()
        s = self._shared()
        txt = f", GPU reserved {self.cuda.memory_reserved() / GB:.1f} GB"
        if s is not None:
            txt += f", shared {s['shared']:.2f} GB"
            if s["shared"] > WARN_SHARED_GB:
                txt += (f" -- WARNING: {s['shared']:.2f} GB of this process's GPU memory is in shared system memory "
                        "(spilled): steps run several times slower")
        return txt

    def before_val(self, _ep: int) -> None:
        """End of an epoch's training part: its peaks, then a clean pool for the val pass."""
        if not self.on:
            return
        self.cur["train_peak_allocated_gb"] = round(self.cuda.max_memory_allocated() / GB, 3)
        self.cur["train_peak_reserved_gb"] = round(self.cuda.max_memory_reserved() / GB, 3)
        self._empty()
        self.cuda.reset_peak_memory_stats()

    def end_epoch(self, ep: int) -> None:
        """After the val pass (or right after before_val when there is none): log and record the epoch, warn, reset."""
        if not self.on:
            return
        e = self.cur
        e["val_peak_allocated_gb"] = round(self.cuda.max_memory_allocated() / GB, 3)
        e["val_peak_reserved_gb"] = round(self.cuda.max_memory_reserved() / GB, 3)
        self._empty()
        st = self.cuda.memory_stats()
        e["alloc_retries"] = st.get("num_alloc_retries", 0) - self._retries0
        e["ooms"] = st.get("num_ooms", 0) - self._ooms0
        self._shared()
        e["budget_gb"] = round(self.budget, 3)
        pb = e["peak_batch"] or {}
        self.log(f"  ep {ep} GPU memory: train peak allocated {e['train_peak_allocated_gb']:.2f} GB, reserved "
                 f"{e['train_peak_reserved_gb']:.2f} GB; val pass {e['val_peak_allocated_gb']:.2f} / "
                 f"{e['val_peak_reserved_gb']:.2f} GB; largest batch {pb.get('cells')} cells (step {pb.get('step')}, "
                 f"{pb.get('faces')} faces padded to {pb.get('h')}x{pb.get('w')}); releases {e['releases']}"
                 + (f"; shared max {e['shared_max_gb']:.2f} GB" if e["shared_max_gb"] is not None else ""))
        w = []
        peak_res = max(e["train_peak_reserved_gb"], e["val_peak_reserved_gb"])
        if peak_res > WARN_RESERVED * self.card:
            w.append(f"peak reserved {peak_res:.2f} GB is above {WARN_RESERVED:.0%} of the {self.card:.1f} GB card")
        if e["train_peak_allocated_gb"] > self.budget:
            w.append(f"a training batch needed {e['train_peak_allocated_gb']:.2f} GB of live tensors, more than the "
                     f"{self.budget:.1f} GB this process can hold: it spilled to system memory whatever the cache "
                     f"does (largest batch: {pb.get('faces')} faces padded to {pb.get('h')}x{pb.get('w')}; lower "
                     "MAX_CELLS, or see IDEAS I-267 on padding)")
        if e["releases"] > max(3, WARN_RELEASE_SHARE * e["steps"]):
            w.append(f"cache released after {e['releases']} of {e['steps']} steps (> {WARN_RELEASE_SHARE:.0%}): the "
                     "batches themselves fill the budget, or another process holds the card; each release costs a "
                     "device sync and re-allocation")
        if e["shared_max_gb"] is not None and e["shared_max_gb"] > WARN_SHARED_GB:
            w.append(f"{e['shared_max_gb']:.2f} GB of this process's GPU memory was in shared system memory (spill)")
        for m in w:
            self.log(f"  WARNING (GPU memory, epoch {ep}): {m}")
        self.warnings += [f"epoch {ep}: {m}" for m in w]
        self.epochs[ep] = e
        self._new_epoch()

    def record(self) -> dict[str, Any] | None:
        """meta.json "gpu_memory" (this process's epochs; a resumed run records the epochs it trained)."""
        if not self.on:
            return None
        return {"cache_release": True, "card_gb": round(self.card, 3), "budget_gb": round(self.budget0, 3),
                "release_frac": RELEASE_FRAC, "shared_counter_unavailable": getattr(self.counter, "why", None),
                "shared_reads": self.reads, "shared_reads_failed": self.reads_failed,
                "epochs": self.epochs, "warnings": self.warnings}
