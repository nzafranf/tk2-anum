"""Pengukuran waktu (Tugas vii).

Protokol (dari soal): jam monoton beresolusi tinggi (time.perf_counter_ns); setelah pemanasan,
5 rangkaian x 100 panggilan per model; durasi rangkaian dibagi 100; laporkan MEDIAN dari 5
hasil, untuk pembentukan dan evaluasi terpisah. Di luar pengukuran: baca berkas, cetak,
hitung galat, buat grafik. Catat lingkungan (CPU, OS, versi Python/NumPy) untuk laporan.
"""
from __future__ import annotations

import platform
import sys
import time
from statistics import median

import numpy as np

N_CALLS = 100
N_RUNS = 5
N_WARMUP = 20


def time_callable(fn, n_calls: int = N_CALLS, n_runs: int = N_RUNS, n_warmup: int = N_WARMUP) -> float:
    """Median (dari n_runs) waktu per panggilan dalam detik."""
    for _ in range(n_warmup):
        fn()
    per_call = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        for _ in range(n_calls):
            fn()
        per_call.append((time.perf_counter_ns() - t0) / n_calls / 1e9)
    return median(per_call)


def _cpu_name() -> str:
    """Nama CPU yang terbaca manusia (registri Windows, /proc/cpuinfo Linux, sysctl macOS)."""
    try:
        if sys.platform == "win32":
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def environment_info() -> dict[str, str]:
    import os
    clock = time.get_clock_info("perf_counter")
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "numpy": np.__version__, "os": platform.platform(), "cpu": _cpu_name(),
            "logical_cpus": str(os.cpu_count()), "clock": "time.perf_counter_ns",
            "clock_monotonic": str(clock.monotonic), "clock_resolution_ns": f"{clock.resolution * 1e9:g}"}
