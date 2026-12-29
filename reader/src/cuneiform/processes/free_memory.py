"""The memory free on this machine now (moved from cuneiform.hostmem, which keeps the GPU trainer's host-memory
estimate and guard): a reading of the machine, not of a training run, so the runner and the test passes take it
without the training package (IDEAS I-417)."""
from __future__ import annotations

import sys


def free_mb() -> int:
    """The memory free now, MB: min(physical memory available, on Windows the commit charge left; a process's
    reservations count there before they are touched). The one reading of it: the test worker count
    (cuneiform.pytest_workers), the merge flow, the crop builds' worker count (cuneiform.cropbuild), the test
    passes' admission (cuneiform.runner.pass_admission) and the queue's machine line (cuneiform.runner.queue_commands)."""
    import psutil
    free = psutil.virtual_memory().available >> 20
    if sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        *[(f, ctypes.c_ulonglong) for f in ("total_phys", "avail_phys", "total_page", "avail_page",
                                                            "total_virtual", "avail_virtual", "avail_ext")]]
        ms = MS(dwLength=ctypes.sizeof(MS))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            raise OSError("GlobalMemoryStatusEx failed")
        free = min(free, int(ms.avail_page >> 20))     # int(): ty reads a ctypes field as Any
    return free
