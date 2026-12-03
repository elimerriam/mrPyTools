"""This computer's processors: how many logical CPUs this process may use, and -- on a Mac with
Apple silicon -- how many of them are performance and efficiency cores. For the worker processes
of the pRF fits (analysis/prf/driver.py: their default number, the dialog's row and its log
line) and any later process pool; and the start of such a worker (:func:`worker_start`: its BLAS
threads, set in the worker itself before numpy loads there).

``cpu_info()`` (computed once per process, never raising: what cannot be found is None) gives
a :class:`CpuInfo`; its ``text`` reads '16 cores (12 performance, 4 efficiency)' on such a Mac,
'4 cores' elsewhere, '4 cores usable of 8' where this process may use only some of the
computer's CPUs: a Linux CPU affinity (taskset, a batch system's CPU set) or the CPU quota of
its cgroup (a container's CPU limit, rounded up). Python 3.13's PYTHON_CPU_COUNT (or -X
cpu_count) sets os.cpu_count() as well as os.process_cpu_count(), so it reads '4 cores' there.

This module imports no numpy (nor anything of mrPyTools but its package): a spawned worker
process imports it to run :func:`worker_start`, which must run before numpy is imported there.
"""

from __future__ import annotations

import functools
import importlib
import math
import os
import subprocess
import sys
from dataclasses import dataclass

__all__ = ["CpuInfo", "cpu_info", "usable_cpus", "BLAS_THREAD_VARIABLES", "worker_start",
           "worker_state"]

#: the environment variables that set the threads of numpy's BLAS library -- OpenBLAS, OpenMP
#: (OpenBLAS' OpenMP build, MKL's), MKL, macOS Accelerate (vecLib) -- and of numexpr: set in a
#: worker process by :func:`worker_start`
BLAS_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")

#: (in a worker process :func:`worker_start` began) whether numpy had been imported when it
#: began -- False is what lets its BLAS variables count --; None elsewhere
NUMPY_LOADED_AT_START = None

#: Linux: the cgroup file system and this process' cgroups (:func:`_cgroup_cpu_limit`)
_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_CGROUP = "/proc/self/cgroup"


@dataclass(frozen=True)
class CpuInfo:
    """``usable``: the logical CPUs this process may use (at least 1); ``total``: the computer's
    logical CPUs (os.cpu_count(); None when unknown); ``performance`` / ``efficiency``: macOS'
    hw.perflevel0.physicalcpu / hw.perflevel1.physicalcpu -- Apple silicon's two kinds of core
    -- or None (another system, an Intel Mac, not found)."""
    usable: int
    total: int | None = None
    performance: int | None = None
    efficiency: int | None = None

    @property
    def text(self) -> str:
        """'16 cores (12 performance, 4 efficiency)', '4 cores', '4 cores usable of 8',
        '1 core'."""
        out = "%i core%s" % (self.usable, "" if self.usable == 1 else "s")
        if self.total is not None and self.total > self.usable:
            out += " usable of %i" % self.total
        if self.performance and self.efficiency:
            out += " (%i performance, %i efficiency)" % (self.performance, self.efficiency)
        return out


def _platform() -> str:
    """sys.platform (a function: tests replace it here, not in sys)."""
    return sys.platform


def _read_text(path):
    with open(path) as f:
        return f.read()


def _quota_cpus(quota, period):
    """A CPU quota of ``quota`` per ``period`` microseconds as whole CPUs (rounded up, at least
    1), or None (no quota: 'max', -1; not numbers)."""
    try:
        q, p = int(quota), int(period)
    except (TypeError, ValueError):
        return None
    if q <= 0 or p <= 0:
        return None
    return max(1, math.ceil(q / p))


def _cgroup_cpu_limit():
    """Linux: the CPU quota of this process' cgroup as whole CPUs (rounded up), the smallest of
    its cgroup's and its parents' -- cgroup v2's cpu.max ('quota period'; 'max' is none), cgroup
    v1's cpu.cfs_quota_us / cpu.cfs_period_us (-1 is none) --, read where /proc/self/cgroup puts
    the cgroup and at the cgroup file system's root (what a container sees of its own); None
    when there is none, elsewhere, or anything fails (never raises)."""
    if not _platform().startswith("linux"):
        return None
    try:
        lines = _read_text(_PROC_CGROUP).splitlines()
    except Exception:  # noqa: BLE001  (no /proc: the roots alone)
        lines = []
    v2, v1 = ["/"], ["/"]                 # (the cgroup paths; "/": the root, a container's own)
    for line in lines:
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            v2.append(parts[2])
        elif "cpu" in parts[1].split(","):
            v1.append(parts[2])
    dirs = set()                          # (a cgroup's folder and its parents, is_v2)
    for paths, roots, is_v2 in ((v2, [_CGROUP_ROOT], True),
                                (v1, [os.path.join(_CGROUP_ROOT, "cpu"),
                                      os.path.join(_CGROUP_ROOT, "cpu,cpuacct")], False)):
        for root in roots:
            for path in paths:
                d = os.path.normpath(os.path.join(root, path.lstrip("/")))
                while d == root or d.startswith(root + os.sep):
                    dirs.add((d, is_v2))
                    if d == root:
                        break
                    d = os.path.dirname(d)
    limits = []
    for d, is_v2 in sorted(dirs):
        try:                              # (a missing or unreadable file: no limit from it)
            if is_v2:
                fields = _read_text(os.path.join(d, "cpu.max")).split()
                n = _quota_cpus(fields[0], fields[1]) if len(fields) >= 2 else None
            else:
                n = _quota_cpus(_read_text(os.path.join(d, "cpu.cfs_quota_us")).strip(),
                                _read_text(os.path.join(d, "cpu.cfs_period_us")).strip())
        except Exception:  # noqa: BLE001
            n = None
        if n is not None:
            limits.append(n)
    return min(limits) if limits else None


def usable_cpus() -> int:
    """The logical CPUs this process may use: os.process_cpu_count() (Python 3.13), else the
    size of the process' CPU affinity (Linux), else os.cpu_count(); on Linux at most its
    cgroup's CPU quota (rounded up); at least 1."""
    n = None
    counter = getattr(os, "process_cpu_count", None)
    if counter is not None:
        try:
            n = counter()
        except Exception:  # noqa: BLE001  (never raise: the next way)
            n = None
    if not n and hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
        except Exception:  # noqa: BLE001
            n = None
    if not n:
        try:
            n = os.cpu_count()
        except Exception:  # noqa: BLE001
            n = None
    n = max(1, int(n or 1))
    try:
        quota = _cgroup_cpu_limit()
    except Exception:  # noqa: BLE001  (never raise)
        quota = None
    return min(n, quota) if quota else n


def _sysctl_ctypes(name):
    """sysctlbyname(name) as an integer (libSystem through ctypes), or None."""
    import ctypes
    lib = ctypes.CDLL(None, use_errno=True)
    fn = lib.sysctlbyname
    fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                   ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    buf = (ctypes.c_char * 8)()
    size = ctypes.c_size_t(ctypes.sizeof(buf))
    if fn(name.encode(), buf, ctypes.byref(size), None, 0) != 0 or size.value not in (4, 8):
        return None
    return int.from_bytes(bytes(buf)[:size.value], sys.byteorder, signed=True)


def _sysctl_command(name):
    """`sysctl -n name` as an integer, or None."""
    out = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True,
                         timeout=5)
    s = out.stdout.strip()
    return int(s) if out.returncode == 0 and s.lstrip("-").isdigit() else None


def _sysctl_int(name):
    """A macOS sysctl integer (ctypes, else the sysctl command); None elsewhere, when the name
    does not exist or anything fails."""
    if _platform() != "darwin":
        return None
    for way in (_sysctl_ctypes, _sysctl_command):
        try:
            value = way(name)
        except Exception:  # noqa: BLE001  (never raise: the next way, then None)
            value = None
        if value is not None:
            return value
    return None


@functools.lru_cache(maxsize=None)
def cpu_info() -> CpuInfo:
    """This computer's :class:`CpuInfo` (found once per process; never raises)."""
    usable = usable_cpus()
    try:
        total = os.cpu_count()
    except Exception:  # noqa: BLE001
        total = None
    perf = _sysctl_int("hw.perflevel0.physicalcpu")
    eff = _sysctl_int("hw.perflevel1.physicalcpu")
    return CpuInfo(usable=usable, total=int(total) if total else None,
                   performance=perf if perf and perf > 0 else None,
                   efficiency=eff if eff and eff > 0 else None)


# ---------------------------------------------------------------------- a worker process' start
def worker_start(blas_threads, target, *args):
    """The initializer of a 'spawn' worker process (concurrent.futures' ``initializer``, with
    ``initargs=(blas_threads, target, *args)``): with ``blas_threads`` >= 1 the variables
    :data:`BLAS_THREAD_VARIABLES` set to it in this process' own environment before numpy is
    imported here, so that its BLAS library starts with them (0 or None: the environment left
    as the process inherited it); then ``target`` -- 'module:function', imported only now (a
    function given in initargs would be unpickled, and its module and numpy imported, before
    this runs) -- called with ``args``. A spawned process whose parent's main script is hidden
    (analysis/prf/driver.py _main_hidden) imports this module first of mrPyTools', and nothing
    imports numpy before (:data:`NUMPY_LOADED_AT_START`, :func:`worker_state`). The parent's
    environment is never touched."""
    global NUMPY_LOADED_AT_START
    NUMPY_LOADED_AT_START = "numpy" in sys.modules
    if blas_threads and int(blas_threads) >= 1:
        for name in BLAS_THREAD_VARIABLES:
            os.environ[name] = str(int(blas_threads))
    module, _, name = str(target).partition(":")
    return getattr(importlib.import_module(module), name)(*args)


def worker_state() -> dict:
    """A worker process started by :func:`worker_start`, as a diagnostic run through its
    executor (``executor.submit(cpus.worker_state)``): its process id, whether numpy had been
    imported when worker_start began, and its :data:`BLAS_THREAD_VARIABLES` now (None: not
    set)."""
    return {"pid": os.getpid(), "numpy_loaded_at_start": NUMPY_LOADED_AT_START,
            "env": {k: os.environ.get(k) for k in BLAS_THREAD_VARIABLES}}
