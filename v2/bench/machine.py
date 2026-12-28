"""What the machine is and how busy it is: a snapshot, and a sampler that runs beside a benchmark.

    python v2/bench/machine.py          # prints one snapshot as JSON

Everything here only reads. It never stops, slows or changes any other process.

The numbers come from `psutil` when it is installed (`pip install "./v2[bench]"`).
Without it, on Windows, the same numbers come from the operating system directly:
GlobalMemoryStatusEx for the memory, CallNtPowerInformation for the nominal CPU frequency
and GetLogicalProcessorInformation for the physical cores. Without psutil on another system,
the CPU utilization, the frequency and the physical core count are None, and a report
says so.

On Windows the CPU utilization always comes from the system counter "% Processor Time",
the number that Performance Monitor shows, and the CPU frequency from "% Processor
Performance", the clock as a share of the nominal one.

GPU numbers come from `nvidia-smi`. A field that the driver does not support is None.
"""

import ctypes
import json
import os
import platform
import subprocess
import sys
import threading
import time

try:
    import psutil
except ImportError:
    psutil = None

WINDOWS = sys.platform == "win32"

GPU_FIELDS = ("name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw", "clocks_throttle_reasons.active")
# The bits of clocks_throttle_reasons.active that mean the GPU was slowed down: hardware
# slowdown, software thermal slowdown, hardware thermal slowdown, power brake. The other
# bits (idle, a clock setting, the power cap) are recorded but do not raise the flag.
GPU_SLOWDOWN_BITS = 0x8 | 0x20 | 0x40 | 0x80


class _PDH_VALUE(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("value", ctypes.c_double)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("total_page", ctypes.c_uint64), ("available_page", ctypes.c_uint64), ("total_virtual", ctypes.c_uint64),
                ("available_virtual", ctypes.c_uint64), ("available_extended", ctypes.c_uint64)]


class _PROCESSOR_POWER_INFORMATION(ctypes.Structure):
    _fields_ = [("number", ctypes.c_uint32), ("max_mhz", ctypes.c_uint32), ("current_mhz", ctypes.c_uint32), ("mhz_limit", ctypes.c_uint32),
                ("max_idle_state", ctypes.c_uint32), ("current_idle_state", ctypes.c_uint32)]


class _LOGICAL_PROCESSOR_INFORMATION(ctypes.Structure):
    _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_uint32), ("detail", ctypes.c_uint64 * 2)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("page_faults", ctypes.c_uint32), ("peak_working_set", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t), ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t), ("pagefile", ctypes.c_size_t),
                ("peak_pagefile", ctypes.c_size_t)]


CPU_TIME_COUNTER = r"\Processor(_Total)\% Processor Time"
CPU_CLOCK_COUNTER = r"\Processor Information(_Total)\% Processor Performance"


def _windows_counters(paths: tuple[str, ...], seconds: float) -> list[float | None]:
    """System counters read together over `seconds`. One that the system does not have is None."""
    pdh = ctypes.windll.pdh
    pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
    pdh.PdhGetFormattedCounterValue.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(_PDH_VALUE)]
    pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return [None] * len(paths)
    try:
        counters = [ctypes.c_void_p() for _ in paths]
        added = [pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) == 0 for path, counter in zip(paths, counters)]
        pdh.PdhCollectQueryData(query)
        time.sleep(seconds)
        pdh.PdhCollectQueryData(query)
        # Values above 100 are kept: a boosted clock is above its nominal one.
        format_double_uncapped = 0x200 | 0x8000
        values = []
        for counter, present in zip(counters, added):
            value = _PDH_VALUE()
            read = present and pdh.PdhGetFormattedCounterValue(counter, format_double_uncapped, None, ctypes.byref(value)) == 0
            values.append(float(value.value) if read else None)
        return values
    finally:
        pdh.PdhCloseQuery(query)


def cpu_load(seconds: float = 1.0) -> tuple[float | None, float | None]:
    """Over the next `seconds`: the share of all cores' time that was not idle, in percent,
    and the CPU's clock as a share of its nominal one, above 1 when it boosts.

    The clock is None where only `cpu_frequency_mhz` can give one."""
    # On Windows the counter is used even with psutil. On the development machine
    # GetSystemTimes, which psutil reads, once returned an idle time that did not advance.
    if WINDOWS:
        busy, clock = _windows_counters((CPU_TIME_COUNTER, CPU_CLOCK_COUNTER), seconds)
        return busy, None if clock is None else clock / 100
    if psutil:
        return psutil.cpu_percent(interval=seconds), None
    return None, None


def available_ram_gb() -> float | None:
    if psutil:
        return psutil.virtual_memory().available / 2**30
    if not WINDOWS:
        return None
    status = _MEMORYSTATUSEX()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available / 2**30


def cpu_frequency_mhz() -> tuple[float | None, float | None]:
    """The current and the maximum CPU frequency. On Windows the current value is what the
    power manager reports, which on some machines never leaves the nominal frequency, so
    `snapshot` replaces it by the clock of `cpu_load`."""
    if psutil:
        try:
            freq = psutil.cpu_freq()
        except (NotImplementedError, OSError):
            freq = None
        return (freq.current, freq.max or None) if freq else (None, None)
    if not WINDOWS:
        return None, None
    count = os.cpu_count() or 1
    rows = (_PROCESSOR_POWER_INFORMATION * count)()
    if ctypes.windll.powrprof.CallNtPowerInformation(11, None, 0, rows, ctypes.sizeof(rows)) != 0:
        return None, None
    return sum(row.current_mhz for row in rows) / count, float(max(row.max_mhz for row in rows))


def physical_cores() -> int | None:
    if psutil:
        return psutil.cpu_count(logical=False)
    if not WINDOWS:
        return None
    size = ctypes.c_uint32(0)
    ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(size))
    rows = (_LOGICAL_PROCESSOR_INFORMATION * (size.value // ctypes.sizeof(_LOGICAL_PROCESSOR_INFORMATION)))()
    if not ctypes.windll.kernel32.GetLogicalProcessorInformation(rows, ctypes.byref(size)):
        return None
    return sum(1 for row in rows if row.relationship == 0) or None


def cpu_model() -> str:
    if WINDOWS:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def peak_process_ram_gb() -> float | None:
    """The most memory this process has held at once."""
    if WINDOWS:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.size = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            return counters.peak_working_set / 2**30
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


def process_ram_gb() -> float | None:
    """The memory this process holds now."""
    if psutil:
        return psutil.Process().memory_info().rss / 2**30
    if not WINDOWS:
        return None
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.size = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        return counters.working_set / 2**30
    return None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _query_gpus(fields: tuple[str, ...]) -> list[list[str]] | None:
    try:
        done = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return [[cell.strip() for cell in line.split(",")] for line in done.stdout.strip().splitlines() if line.strip()]


_supported_gpu_fields: tuple[str, ...] | None = None


def gpus() -> list[dict]:
    """One record per GPU, or an empty list without nvidia-smi. A field the driver does not report is None."""
    global _supported_gpu_fields
    if _supported_gpu_fields is None:
        # nvidia-smi rejects the whole query for one unknown field, so the fields are tried one by one, once.
        if _query_gpus(GPU_FIELDS) is not None:
            _supported_gpu_fields = GPU_FIELDS
        else:
            _supported_gpu_fields = tuple(f for f in GPU_FIELDS if _query_gpus((f,)) is not None)
    if not _supported_gpu_fields:
        return []
    rows = _query_gpus(_supported_gpu_fields) or []
    out = []
    for row in rows:
        cells = dict(zip(_supported_gpu_fields, row))
        reasons = cells.get("clocks_throttle_reasons.active", "")
        try:
            reason_bits = int(reasons, 16)
        except ValueError:
            reason_bits = None
        out.append({
            "name": cells.get("name"),
            "utilization_percent": _number(cells.get("utilization.gpu", "")),
            "memory_used_gb": None if _number(cells.get("memory.used", "")) is None else _number(cells["memory.used"]) / 1024,
            "memory_total_gb": None if _number(cells.get("memory.total", "")) is None else _number(cells["memory.total"]) / 1024,
            "temperature_c": _number(cells.get("temperature.gpu", "")),
            "power_w": _number(cells.get("power.draw", "")),
            "throttle_reasons": reason_bits,
        })
    return out


def static() -> dict:
    """What does not change during a run."""
    return {
        "cpu_model": cpu_model(),
        "physical_cores": physical_cores(),
        "logical_cores": os.cpu_count(),
        "platform": platform.platform(),
        "source": "psutil" if psutil else ("windows api" if WINDOWS else "none"),
    }


def snapshot(cpu_seconds: float = 1.0) -> dict:
    """How busy the machine is now. Takes `cpu_seconds`, the time over which the CPU utilization is measured."""
    utilization, clock = cpu_load(cpu_seconds)
    current, maximum = cpu_frequency_mhz()
    if clock is not None and maximum is not None:
        current = clock * maximum
    return {
        "time": time.time(),
        "cpu_utilization_percent": utilization,
        "available_ram_gb": available_ram_gb(),
        "cpu_frequency_mhz": current,
        "cpu_frequency_max_mhz": maximum,
        "gpus": gpus(),
    }


class Sampler:
    """Takes a snapshot about once a second on its own thread while a benchmark runs.

        with Sampler() as sampler:
            ...the timed work...
        sampler.samples, sampler.summary()
    """

    def __init__(self, period_s: float = 1.0):
        self.period_s = period_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="machine-sampler", daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            # The CPU measurement is the wait between samples.
            self.samples.append(snapshot(self.period_s))

    def __enter__(self) -> "Sampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        def column(read):
            return [value for value in (read(sample) for sample in self.samples) if value is not None]

        def gpu_column(key):
            return [gpu[key] for sample in self.samples for gpu in sample["gpus"] if gpu[key] is not None]

        cpu = column(lambda s: s["cpu_utilization_percent"])
        ram = column(lambda s: s["available_ram_gb"])
        frequency = column(lambda s: s["cpu_frequency_mhz"] / s["cpu_frequency_max_mhz"]
                           if s["cpu_frequency_mhz"] and s["cpu_frequency_max_mhz"] else None)
        reasons = 0
        for bits in gpu_column("throttle_reasons"):
            reasons |= int(bits)

        def mean(values):
            return sum(values) / len(values) if values else None

        busy, power, temperature = gpu_column("utilization_percent"), gpu_column("power_w"), gpu_column("temperature_c")
        return {
            "samples": len(self.samples),
            "cpu_utilization_percent_mean": mean(cpu),
            "cpu_utilization_percent_max": max(cpu, default=None),
            "available_ram_gb_min": min(ram, default=None),
            "cpu_frequency_share_min": min(frequency, default=None),
            "cpu_frequency_share_first": frequency[0] if frequency else None,
            "cpu_frequency_share_last": frequency[-1] if frequency else None,
            "gpu_utilization_percent_mean": mean(busy),
            "gpu_utilization_percent_max": max(busy, default=None),
            "gpu_memory_used_gb_max": max(gpu_column("memory_used_gb"), default=None),
            "gpu_temperature_c_first": temperature[0] if temperature else None,
            "gpu_temperature_c_last": temperature[-1] if temperature else None,
            "gpu_temperature_c_max": max(temperature, default=None),
            "gpu_power_w_mean": mean(power),
            "gpu_power_w_max": max(power, default=None),
            "gpu_throttle_reasons": reasons,
        }


if __name__ == "__main__":
    print(json.dumps({"machine": static(), "now": snapshot()}, indent=1))
