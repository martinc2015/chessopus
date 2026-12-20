"""Ejecuta la etapa 5 en Windows con un límite de CPU para todo el árbol."""

import ctypes
from ctypes import wintypes


WORKERS = 1
CPU_PERCENT = 4
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4
BELOW_NORMAL_PRIORITY_CLASS = 0x4000


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimits),
        ("IoCounters", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class CpuRate(ctypes.Structure):
    _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]


def cap_process_tree():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    process = kernel.GetCurrentProcess
    process.restype = wintypes.HANDLE
    configure = kernel.SetInformationJobObject
    configure.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    query = kernel.QueryInformationJobObject
    query.argtypes = [*configure.argtypes, ctypes.c_void_p]
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    priority = kernel.SetPriorityClass
    priority.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]

    job = create(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not configure(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                         ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

        flags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
        rate = CpuRate(flags, CPU_PERCENT * 100)
        if not configure(job, JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                         ctypes.byref(rate), ctypes.sizeof(rate)):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = CpuRate()
        if not query(job, JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                     ctypes.byref(actual), ctypes.sizeof(actual), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if (actual.ControlFlags, actual.CpuRate) != (flags, rate.CpuRate):
            raise RuntimeError("Windows no confirmó el límite de CPU solicitado")

        current = process()
        if not priority(current, BELOW_NORMAL_PRIORITY_CLASS) or not assign(job, current):
            raise ctypes.WinError(ctypes.get_last_error())
    except BaseException:
        close(job)
        raise

    # Windows conserva el handle hasta que sale el runner y limpia sus hijos.
    print(f"Stage 5: {WORKERS} worker, Windows job CPU hard cap {actual.CpuRate / 100:g}%",
          flush=True)


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-once", action="store_true")
    args = parser.parse_args()
    cap_process_tree()

    from history.stage5 import run

    sys.argv[1:] = ["--workers", str(WORKERS)]
    if args.holdout_once:
        sys.argv.append("--holdout-once")
    run.main()


if __name__ == "__main__":
    main()
