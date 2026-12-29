"""Host memory (RAM) of a GPU training run: the preflight's estimate and the trainer's guard (IDEAS I-081 profile,
2026-12-02).

Why. batch_memory.py's replay predicts GPU memory only. mp-face-20 (ENCODER=cnxt) matched its GPU prediction (8.2 GB
predicted, 8.4 reserved), but its trainer grew to 41 GB of private host memory (a 19.75 GB working set). Free RAM
fell to 0.3 GB and the machine swapped at ~2 s/step. Area batching gives nearly every step a new input shape. For each
new shape cuDNN builds an execution plan per convolution and direction, and PyTorch caches up to
TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT (10,000) of them in host memory. The cnn trunk's plans are small. The cnxt trunk's
depthwise convolutions, on cuDNN in channels_last, cost 0.25-1.9 s and several MB each a new shape and made the cache
~31 GB (cnxface.DW_KERNEL now runs them on PyTorch's own kernel). Nothing on the CPU can measure a cuDNN plan's size, so
the estimate takes each encoder's cache cost from a GPU measurement (PLAN_CACHE_GB, python -m cuneiform.encoder_shape_probe)
and refuses an encoder that has none (rule 4).

The estimate (resident memory, which is what swapping is about), for a run with TRAIN_WORKERS loader processes:
  trainer  = TRAINER_CUDA_GB + rows + PLAN_CACHE_GB[encoder]: the CUDA trainer process's working set (CUDA context,
             torch, cuDNN and cuBLAS handles, page-locked batches), the training rows it holds (measured by the replay
             on the CPU), and the per-shape plan cache when full (it fills within a few hundred steps);
  workers  = TRAIN_WORKERS x (worker_base + rows): each spawned loader worker re-imports train_face (torch, cv2) and
             unpickles the dataset. Both are measured by the replay on the CPU: its own resident memory after those
             imports, and the rows' growth.
  budget   = (physical RAM - RESERVE_GB) / MAX_GPU_JOBS: what this machine can give one GPU job beside a second one,
             the operating system and the agents' shells (windows-gpu-job-pitfalls: at most two GPU jobs; one trainer
             with 4 workers is ~7 GB resident, matching this estimate's cnn case).
The trainer's guard (train_face.py, every 200-step progress line) reads its own private and resident memory and the
GPU memory its allocator holds, prints them, records the peaks in meta.json "host_memory", and stops the run when its
host-only private memory (private minus the GPU memory held) passes STOP_HOST_GB. On Windows (WDDM) a process's GPU
allocations count in its private bytes (commit): the fixed mp-face-20 (2026-12-02, I-081) held 12.9 GB private = 8.58
GB dedicated GPU + 0.29 GB shared GPU + ~4.0 GB of host memory, and every jump of its private bytes was a jump of
the allocator's reserved memory, flat between them. So private bytes alone would stop a healthy run whose GPU cache
grows; host-only private is the trainer's own (~4 GB healthy; the first mp-face-20 held 41 - 8.4 ~ 32 GB, and would
have stopped within its first ~400 steps, not after 6 h)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from cuneiform.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

TRAINER_CUDA_GB = 4.0     # a CUDA trainer process's working set without the plan cache (windows-gpu-job-pitfalls,
#                           2026-11-22: "about 8-10 GB of private commit charge while its working set is only about 4
#                           GB"); the trainer's progress line now prints it, to check this constant
RESERVE_GB = 6.0          # the operating system, the user's applications and the agents' shells
MAX_GPU_JOBS = 2          # at most two GPU processes at once on this machine (windows-gpu-job-pitfalls)
STOP_HOST_GB = 12.0       # the trainer stops when its host-only private memory passes this (3x a healthy trainer's ~4)
CACHE_LIMIT = 10000       # PyTorch's TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT default: the plans a process keeps
# The per-shape cuDNN plan cache, full (GB, resident), per trunk and its depthwise kernel ("cnxt:<DW_KERNEL>"), each
# with where the number comes from. None: never measured, so the preflight refuses the run until
# python -m cuneiform.encoder_shape_probe has measured it on the GPU (its "plan cache when full" line).
PLAN_CACHE_GB: dict[str, tuple[float | None, str]] = {
    "cnn": (0.0, ("inside TRAINER_CUDA_GB: mp-face-00 (and every cnn trunk before it) trained 24 epochs with a full "
                 "cache at ~7 GB resident with its 4 workers")),
    "cnxt:cudnn": (31.0, "mp-face-20, 2026-12-02: 41 GB private, ~10 GB of it the CUDA trainer's own"),
    "cnxt:native": (0.1, ("encoder_shape_probe.py, 2026-12-02, 150 new shapes: +0.4 MB/step (cnn +1.0), ~0.1 GB when "
                         "full; its CUDA process held 8.2 GB private against the cnn trunk's 12.0")),
    "r50": (None, "not measured: encoder_shape_probe.py (the ResNet-50 trunk; no host record of the §88 runs)"),
    "r50d2": (None, "not measured: encoder_shape_probe.py (the ResNet-50 trunk; no host record of the §88 runs)"),
}


def plan_key(enc: str) -> str:
    """PLAN_CACHE_GB's key for an encoder: "cnxt:<cnxface.DW_KERNEL>" for cnxt, else the encoder."""
    if enc == "cnxt":
        from cuneiform.reader import convnext_trunk as cnxface
        return f"cnxt:{cnxface.DW_KERNEL}"
    return enc


def machine_gb() -> float:
    """This machine's physical RAM (GB)."""
    import psutil
    return psutil.virtual_memory().total / 2**30


def avail_physical_gb() -> float:
    """Available physical memory in GB (Windows GlobalMemoryStatusEx, else sysconf), for train_face's progress line
    (I-186; moved here from train_face.py unchanged, I-476)."""
    if sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (f, ctypes.c_uint64) for f in ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "xavail")]
        m = MS(); m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 2**30
    import os
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def budget_gb(total_gb: float | None = None) -> float:
    """What one GPU job may hold resident: (physical RAM - RESERVE_GB) / MAX_GPU_JOBS."""
    return ((machine_gb() if total_gb is None else total_gb) - RESERVE_GB) / MAX_GPU_JOBS


def process_gb() -> tuple[float, float]:
    """(private, resident) memory of this process in GB (Windows: private bytes and working set; else uss and rss)."""
    import psutil
    m = psutil.Process().memory_info()
    priv = getattr(m, "private", None)
    if priv is None:
        priv = psutil.Process().memory_full_info().uss
    return priv / 2**30, m.rss / 2**30


def estimate(enc: str, workers: int, rows_gb: float, worker_base_gb: float, total_gb: float | None = None) -> dict[str, Any]:
    """The host-memory estimate of a training run (the module docstring). Never-measured encoders: "plan_gb" None
    and "ok" False, with the reason."""
    key = plan_key(enc)
    if key not in PLAN_CACHE_GB:
        raise ConfigError(subject="hostmem", reason=f"no plan-cache entry for encoder {key!r} (PLAN_CACHE_GB): measure "
                                                    "it with python -m cuneiform.encoder_shape_probe and add it",
                          setting="PLAN_CACHE_GB")
    plan, src = PLAN_CACHE_GB[key]
    budget = budget_gb(total_gb)
    out = {"encoder": key, "plan_cache_gb": plan, "plan_cache_source": src, "rows_gb": round(rows_gb, 3),
           "worker_base_gb": round(worker_base_gb, 3), "workers": workers, "trainer_cuda_gb": TRAINER_CUDA_GB,
           "budget_gb": round(budget, 2), "reserve_gb": RESERVE_GB, "max_gpu_jobs": MAX_GPU_JOBS}
    if plan is None:
        return {**out, "trainer_gb": None, "workers_gb": None, "total_gb": None, "ok": False,
                "why": f"the {key} trunk's per-shape cuDNN plan cache was never measured ({src})"}
    trainer = TRAINER_CUDA_GB + rows_gb + plan
    wk = workers * (worker_base_gb + rows_gb)
    total = trainer + wk
    ok = total <= budget
    return {**out, "trainer_gb": round(trainer, 2), "workers_gb": round(wk, 2), "total_gb": round(total, 2), "ok": ok,
            "why": "" if ok else f"predicted {total:.1f} GB resident > the {budget:.1f} GB one GPU job may hold"}


def describe(e: dict[str, Any]) -> str:
    """One line for the replay's output."""
    head = (f"host memory (resident, predicted): trainer {e['trainer_gb']} GB (CUDA {e['trainer_cuda_gb']} + rows "
            f"{e['rows_gb']} + plan cache {e['plan_cache_gb']} [{e['encoder']}]) + {e['workers']} workers x "
            f"({e['worker_base_gb']} + {e['rows_gb']}) = {e['total_gb']} GB; budget {e['budget_gb']} GB a GPU job"
            if e["total_gb"] is not None else f"host memory: no estimate for {e['encoder']}")
    return head + ("" if e["ok"] else f": REFUSED: {e['why']}")


def replay_check(j: dict[str, Any]) -> tuple[bool, str]:
    """(ok, line) of a batch_memory.py --json's host estimate, for the job library's preflight. A json without one
    (written before the estimate existed) is not ok: rerun the replay."""
    h = j.get("host_memory")
    if not h:
        return False, "host memory: the replay's json has no host estimate (written before hostmem): delete it and rerun"
    return bool(h["ok"]), describe(h)


class Guard:
    """The trainer's host-memory record and stop (the module docstring). check() after a progress line returns the
    note for it; it raises SystemExit when the host-only private memory (private minus `gpu()`, the GB of GPU memory
    the process holds: torch.cuda.memory_reserved on a GPU, 0 on the CPU) passes STOP_HOST_GB (`limit`: tests)."""

    def __init__(self, gpu: Callable[[], float], limit: float = STOP_HOST_GB,
                 read: Callable[[], tuple[float, float]] = process_gb) -> None:
        self.gpu, self.limit, self.read = gpu, limit, read
        self.peak_private = self.peak_resident = self.peak_host = 0.0

    def check(self, where: str) -> str:
        priv, res = self.read()
        host = priv - self.gpu()
        self.peak_private = max(self.peak_private, priv); self.peak_resident = max(self.peak_resident, res)
        self.peak_host = max(self.peak_host, host)
        if host > self.limit:
            print(f"host memory: this trainer holds {host:.1f} GB of host memory ({priv:.1f} GB private less the GPU "
                  f"memory it holds; {res:.1f} GB resident) at {where}, past cuneiform.hostmem.STOP_HOST_GB = "
                  f"{self.limit:g} GB (a healthy trainer holds ~4): stopping rather than swapping the machine (a "
                  "runaway cuDNN plan cache or a leak; python -m cuneiform.encoder_shape_probe measures a trunk's "
                  "per-shape cost)", file=sys.stderr, flush=True)
            raise SystemExit(3)
        return f", host {host:.1f} GB ({priv:.1f} GB private incl. GPU) / {res:.1f} GB resident"

    def record(self) -> dict[str, float]:
        """meta.json "host_memory": the trainer process's peaks at the progress lines (GB)."""
        return {"peak_host_gb": round(self.peak_host, 2), "peak_private_gb": round(self.peak_private, 2),
                "peak_resident_gb": round(self.peak_resident, 2), "stop_host_gb": self.limit}
