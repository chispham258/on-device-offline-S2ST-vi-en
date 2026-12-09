from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.compare_runs import compare, main


def _rec(uid: str, i: int, hyp: str = "hello", with_audio: bool = True) -> dict:
    timing = {
        "speech_end": 100.0 + i,
        "asr_flush_ms": 1000.0 + 100 * i,
        "mt_flush_ms": 500.0 + 50 * i,
        "tts_process_ms": 300.0 + 10 * i,
    }
    if with_audio:
        timing["tts_first_audio"] = 100.0 + i + 1.0 + 0.1 * i
    return {
        "utt_id": uid,
        "hyp_text": hyp,
        "status": "ok",
        "audio_duration_s": 5.0,
        "timing": timing,
    }


def _write(d: Path, rows: list[dict], device: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if device is not None:
        (d / "device_run.json").write_text(json.dumps(device))
    return d


def _rows() -> list[dict]:
    return [_rec(f"u{i}", i) for i in (1, 2, 3)]


def test_identical_runs(tmp_path: Path) -> None:
    a = _write(tmp_path / "a", _rows())
    b = _write(tmp_path / "b", _rows())
    r = compare(a, b)
    assert r["identical_hyp"] == r["n"] == 3
    assert r["missing"] == []
    assert all(v["drop"] == 0.0 for v in r["stage_p50"].values())
    assert r["valid"] is True
    assert r["invalid_reasons"] == []


def test_faster_candidate(tmp_path: Path) -> None:
    cand = _rows()
    for row in cand:
        row["timing"]["asr_flush_ms"] *= 0.7
    r = compare(_write(tmp_path / "a", _rows()), _write(tmp_path / "b", cand))
    assert r["stage_p50"]["asr_flush_ms"]["drop"] == pytest.approx(0.30)


def test_missing_utterance_fails(tmp_path: Path) -> None:
    r = compare(
        _write(tmp_path / "a", _rows()), _write(tmp_path / "b", _rows()[:2])
    )
    assert r["missing"] == ["u3"]
    assert r["valid"] is False


def test_none_latency_excluded(tmp_path: Path) -> None:
    base = [_rec(f"u{i}", i) for i in (1, 2, 3, 4)]  # base e2s 1100..1400 ms
    cand = [_rec(f"u{i}", i) for i in (1, 2, 3, 4)]
    cand[0] = _rec("u1", 1, with_audio=False)  # u1 has no latency in cand
    # u2 unchanged, u3 and u4 +100 ms.
    for row in cand[2:]:
        row["timing"]["tts_first_audio"] += 0.1
    r = compare(_write(tmp_path / "a", base), _write(tmp_path / "b", cand))
    # Paired ids are u2..u4: base p50 1300, cand [1200,1400,1500] p50 1400 -> 100.
    # If u1 were kept as 0 ms, cand p50 of [0,1200,1400,1500] would be 1200 and
    # base p50 of [1100..1400] 1200, giving delta 0 instead.
    assert r["e2s_p50_delta"]["delta"] == pytest.approx(100.0)


def test_throttled_marks_invalid(tmp_path: Path) -> None:
    a = _write(tmp_path / "a", _rows())
    b = _write(tmp_path / "b", _rows(), {"throttle_warning": True})
    r = compare(a, b)
    assert r["valid"] is False
    assert any("throttle" in s for s in r["invalid_reasons"])


def test_empty_hyp_counted(tmp_path: Path) -> None:
    cand = _rows()
    cand[1]["hyp_text"] = ""
    r = compare(_write(tmp_path / "a", _rows()), _write(tmp_path / "b", cand))
    assert r["empty_or_error"] == 1
    assert r["identical_hyp"] == 2


def _dev(governor: str | None) -> dict:
    snap = {} if governor is None else {"governor": governor}
    if governor == "null":
        snap = {"governor": None}
    return {"before": snap, "after": snap, "throttle_warning": False}


def test_governor_not_performance_invalid(tmp_path: Path) -> None:
    a = _write(tmp_path / "a", _rows(), _dev("performance"))
    b = _write(tmp_path / "b", _rows(), _dev("ondemand"))
    r = compare(a, b)
    assert r["valid"] is False
    assert any("governor" in s for s in r["invalid_reasons"])


@pytest.mark.parametrize("gov", ["unknown", None, "null", "performance"])
def test_governor_unknown_allowed(tmp_path: Path, gov: str | None) -> None:
    a = _write(tmp_path / "a", _rows(), _dev(gov))
    b = _write(tmp_path / "b", _rows(), _dev(gov))
    assert compare(a, b)["valid"] is True


def test_cli_exit_code(tmp_path: Path) -> None:
    a = _write(tmp_path / "a", _rows())
    ok = _write(tmp_path / "ok", _rows())
    bad = _write(tmp_path / "bad", _rows()[:2])
    assert main([str(a), str(ok)]) == 0
    assert main([str(a), str(bad)]) == 1
