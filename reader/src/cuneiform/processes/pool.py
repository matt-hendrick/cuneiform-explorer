"""Process pools that start their workers by spawn on every OS (IDEAS I-284), and whose workers die with their parent
(IDEAS I-433).

Windows can only spawn; Linux's default start method (fork, until Python 3.14) copies the parent process with the
threads it holds (torch, OpenCV, a pytest-xdist worker's) and their locks, and a forked worker can wait on one of
those locks forever: registry.cached_many hung that way on GitHub's Linux runners (IDEAS I-280). Every process pool
under scripts/ and src/ is made here, so a pool behaves on Linux as it does on Windows, where the pipeline runs
(tests/repo/test_parallel.py checks that no other code makes one). A torch DataLoader with workers takes
`multiprocessing_context=parallel.loader_context(n)` (the same test checks every DataLoader that has workers passes
it): on Windows this module's context (spawn, as torch's default there, and guarded), elsewhere None (torch's default,
fork on Linux, unchanged: there is no guard to add there, and a loader's start method stays what WSL benches saw).

What spawn requires of the caller, as on Windows: the worker function (and an initializer) is defined at the top
level of an importable module, its arguments pickle, a script starts the pool under `if __name__ == "__main__"`,
and a worker sees no global state the parent set after import (it re-imports the module; the environment and
sys.path are inherited).
The worker count is required and must be a positive int: Pool(None) would silently mean "every core" (rule 4).

Workers die with their parent (Windows). A spawned worker on Windows can outlive a parent that was killed or crashed,
for good: on 2026-12-02 nine such orphans from earlier days held ~8.4 GB of commit charge. Nothing in multiprocessing
ends a worker whose parent is gone; whether one leaves by itself depends on where it waits (the I-433 probe, a parent
ended by os._exit: two ProcessPoolExecutor workers were still alive 20 s later; Pool and idle DataLoader workers left
within seconds, a DataLoader worker through torch's own parent check between batches, which a worker stuck elsewhere,
e.g. in C code or a blocked pipe write, never reaches). So every process this module's context
starts is put, right after it starts, into one Windows job object per parent process, made with
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, whose only handle the parent holds (not inheritable): when the parent ends, in any
way (a normal exit, an exception, TerminateProcess, a crash, a closed console), Windows closes that handle and ends
every process in the job, the workers and anything they started. Why a job object and not a liveness check in the
worker (a thread polling the parent): the kernel does it, so it also ends a worker that is stuck in C code holding
the GIL, deadlocked, or blocked in a pipe write, needs no polling, and touches neither the worker's code nor its
data path (the data order and results are those of a plain spawn context: tests/repo/test_parallel.py and the
byte-identity check of I-433). Only the workers are put in the job, never the parent itself, so nothing else the
parent starts (git, a job's bash, pueued) is tied to its life. The window between a worker's start and its
assignment is a few system calls; an orphan that slips through it (or one from before this) is listed by
`runner.py status` and stopped by `runner.py cleanup --orphans --stop` (cuneiform.processes.orphans), which knows a worker of this
checkout by WORKER_MARK in its environment: the parent sets it (to its checkout's directory) only while it starts a
worker, so the worker inherits it and nothing else the parent starts does. A failed assignment stops the worker it started and raises (rule 4: no worker
runs unguarded silently); in the calling thread for the workers a pool starts at once, in the pool's own thread for a
replacement worker (Pool maxtasksperchild, executor max_tasks_per_child), where the thread's traceback is printed and
that pool stops making workers. On Linux and macOS there are no job objects: the workers are started as before,
without the guard (the pipeline runs on Windows; Linux runs the tests, WSL the benches)."""
from __future__ import annotations

import multiprocessing.context
import multiprocessing.pool
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING
from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    import ctypes
    from collections.abc import Callable, Iterable
    from typing import Any, TypedDict, Unpack

    class PoolOptions(TypedDict, total=False):
        """pool()'s keyword arguments, passed to multiprocessing.Pool."""
        initializer: Callable[..., object] | None
        initargs: Iterable[Any]
        maxtasksperchild: int | None

    class ExecutorOptions(TypedDict, total=False):
        """executor()'s keyword arguments, passed to ProcessPoolExecutor (mp_context is not one: executor() sets it and
        refuses one given, tests/repo/test_parallel.py)."""
        initializer: Callable[..., object] | None
        initargs: tuple[Any, ...]
        max_tasks_per_child: int | None

Pool = multiprocessing.pool.Pool          # the type pool() returns, for annotations
GUARDED = os.name == "nt"                 # workers die with their parent (a job object); Windows only, as above

WORKER_MARK = "PARALLEL_WORKER_CHECKOUT"  # a guarded worker's environment: the checkout it was started from (orphans)
CHECKOUT = str(REPO)   # the checkout (or venv) holding this code
_JOB: dict[str, int] = {}                 # "handle": this process's job object, made at the first worker's start
_JOB_LOCK = threading.Lock()              # a Pool's handler thread starts replacement workers (maxtasksperchild)
_START_LOCK = threading.Lock()            # WORKER_MARK is in os.environ only while one worker starts


def _kernel32() -> ctypes.WinDLL:
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    k.SetInformationJobObject.restype = wintypes.BOOL
    k.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    k.AssignProcessToJobObject.restype = wintypes.BOOL
    k.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
    k.IsProcessInJob.restype = wintypes.BOOL
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    k.CloseHandle.restype = wintypes.BOOL
    return k


def _win_error(what: str) -> OSError:
    import ctypes
    err = ctypes.get_last_error()
    return OSError(err, f"{what} failed: {ctypes.FormatError(err).strip()} (WinError {err})")


def _make_job() -> int:
    """A new job object whose processes Windows ends when its last handle closes (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE);
    the handle is not inheritable (no security attributes), so only this process holds it."""
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                       "OtherOperationCount", "ReadTransferCount",
                                                       "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k = _kernel32()
    job = k.CreateJobObjectW(None, None)
    if not job:
        raise _win_error("CreateJobObjectW")
    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, and nothing else
    if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):   # ExtendedLimitInformation
        e = _win_error("SetInformationJobObject(KILL_ON_JOB_CLOSE)")
        k.CloseHandle(job)
        raise e
    return job


def job() -> int | None:
    """This process's worker job object (made once, on first use), or None off Windows."""
    if not GUARDED:
        return None
    with _JOB_LOCK:
        if "handle" not in _JOB:
            _JOB["handle"] = _make_job()
        return _JOB["handle"]


def bind(handle: int) -> None:
    """Put the process HANDLE (a started worker's: Process.sentinel, a full-access process handle on Windows) into
    this process's job object; raises OSError when Windows refuses."""
    if not _kernel32().AssignProcessToJobObject(job(), handle):
        raise _win_error("AssignProcessToJobObject")


class GuardedSpawnProcess(multiprocessing.context.SpawnProcess):
    """A spawned process put into its parent's job object as soon as it starts (Windows; the module docstring)."""

    def start(self) -> None:
        if not GUARDED:
            super().start()
            return
        with _START_LOCK:                       # the worker inherits the mark; this process's environment is restored
            old = os.environ.get(WORKER_MARK)
            os.environ[WORKER_MARK] = CHECKOUT
            try:
                super().start()
            finally:
                if old is None:
                    os.environ.pop(WORKER_MARK, None)
                else:
                    os.environ[WORKER_MARK] = old
        try:
            bind(self.sentinel)
        except BaseException:
            self.terminate()                 # never leave a worker running unguarded: stop it, then say why
            self.join()
            raise


class GuardedSpawnContext(multiprocessing.context.SpawnContext):
    """The spawn context, its Process guarded; Pool, ProcessPoolExecutor, Manager and a torch DataLoader start their
    processes through context.Process, so all of them are guarded."""
    Process = GuardedSpawnProcess


_CONTEXT = GuardedSpawnContext()


def context() -> multiprocessing.context.BaseContext:
    """The multiprocessing context every pool uses (spawn; workers die with their parent on Windows)."""
    return _CONTEXT


def loader_context(n: int) -> GuardedSpawnContext | None:
    """A torch DataLoader's multiprocessing_context for N workers: context() when N > 0 on Windows, else None (a
    DataLoader without workers refuses a context; off Windows torch's default start method stays, the module
    docstring)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"DataLoader worker count {n!r}: an int >= 0 is required")
    return _CONTEXT if n and GUARDED else None


def _workers(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"worker count {n!r}: a positive int is required (no default: rule 4)")
    return n


def pool(n: int, **kw: Unpack[PoolOptions]) -> multiprocessing.pool.Pool:
    """multiprocessing.Pool of N spawned workers (kw: initializer, initargs, maxtasksperchild); use it with `with`."""
    return context().Pool(_workers(n), **kw)


def executor(n: int, **kw: Unpack[ExecutorOptions]) -> ProcessPoolExecutor:
    """concurrent.futures.ProcessPoolExecutor of N spawned workers (kw: initializer, initargs, max_tasks_per_child)."""
    if "mp_context" in kw:
        raise ValueError("parallel.executor sets the start method itself (spawn); mp_context is not taken")
    return ProcessPoolExecutor(_workers(n), mp_context=context(), **kw)
