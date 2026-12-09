"""Device state that explains an on-device latency number (D89, D92).

A Pi 5 run is only comparable to another when the clock governor, SoC
temperature and throttle flags are known: a thermally capped or under-volted
board is slower for reasons the pipeline does not control. Every probe returns
"unknown" (or "absent" for the Hailo HAT) on failure, so provenance never
breaks a run and the same call works on the Mac.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

UNKNOWN = "unknown"
_CPUFREQ = "sys/devices/system/cpu/cpu0/cpufreq"


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip("\x00\n ")
    except OSError:
        return UNKNOWN


def _mem_total_kb(root: Path) -> str:
    for line in _read(root / "proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            return line.split()[1]
    return UNKNOWN


def _soc_temp_c(root: Path) -> str:
    raw = _read(root / "sys/class/thermal/thermal_zone0/temp")
    try:
        return f"{int(raw) / 1000:.1f}"
    except ValueError:
        return UNKNOWN


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except Exception:  # noqa: BLE001 - provenance must never break a run
        return None


def _throttled() -> str:
    out = _run(["vcgencmd", "get_throttled"])
    if out is None or "=" not in out:
        return UNKNOWN
    return out.strip().split("=", 1)[1]


def _hailo() -> str:
    out = _run(["hailortcli", "fw-control", "identify"])
    if out is None:
        return "absent"
    for line in out.splitlines():
        if line.startswith("Board Name"):
            return line.split(":", 1)[1].strip()
    return UNKNOWN


def device_info(root: Path = Path("/")) -> dict[str, str]:
    """Board model, memory, clock policy, temperature, throttle and HAT state."""
    return {
        "model": _read(root / "proc/device-tree/model"),
        "mem_total_kb": _mem_total_kb(root),
        "governor": _read(root / _CPUFREQ / "scaling_governor"),
        "cpu_max_khz": _read(root / _CPUFREQ / "cpuinfo_max_freq"),
        "soc_temp_c": _soc_temp_c(root),
        "throttled": _throttled(),
        "hailo": _hailo(),
    }


def throttle_problem(value: str) -> bool:
    """True when `vcgencmd get_throttled` reports any flag (bad latency run)."""
    try:
        return int(value, 16) != 0
    except ValueError:
        return False
