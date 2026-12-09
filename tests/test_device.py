from pathlib import Path

from onevoice.device import device_info, throttle_problem


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_device_info_reads_fake_sysfs(tmp_path: Path) -> None:
    _write(tmp_path, "proc/device-tree/model", "Raspberry Pi 5 Model B Rev 1.1\x00")
    _write(tmp_path, "proc/meminfo", "MemTotal:       16608000 kB\nMemFree: 1 kB\n")
    cpufreq = "sys/devices/system/cpu/cpu0/cpufreq"
    _write(tmp_path, f"{cpufreq}/scaling_governor", "ondemand\n")
    _write(tmp_path, f"{cpufreq}/cpuinfo_max_freq", "2400000\n")
    _write(tmp_path, "sys/class/thermal/thermal_zone0/temp", "61234\n")

    info = device_info(tmp_path)

    assert info["model"] == "Raspberry Pi 5 Model B Rev 1.1"
    assert info["mem_total_kb"] == "16608000"
    assert info["governor"] == "ondemand"
    assert info["cpu_max_khz"] == "2400000"
    assert info["soc_temp_c"] == "61.2"


def test_device_info_empty_root_is_unknown(tmp_path: Path) -> None:
    info = device_info(tmp_path)

    assert set(info) == {
        "model", "mem_total_kb", "governor", "cpu_max_khz",
        "soc_temp_c", "throttled", "hailo",
    }
    for key in ("model", "mem_total_kb", "governor", "cpu_max_khz", "soc_temp_c"):
        assert info[key] == "unknown"


def test_throttle_problem() -> None:
    assert throttle_problem("0x0") is False
    assert throttle_problem("0x50005") is True
    assert throttle_problem("unknown") is False
