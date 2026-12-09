"""Tests for YAAL streaming lagging and VAD false-trigger rate metrics."""

from __future__ import annotations

import math

import pytest

from onevoice.eval.metrics.streaming import (
    vad_false_trigger_rate,
    yaal,
    yaal_summary,
)


def test_yaal_ideal_schedule_is_zero() -> None:
    # 2 units emitted at t=1.0 and t=2.0 over a 2.0s utterance -> lag = 0
    assert yaal([1.0, 2.0], 2.0) == pytest.approx(0.0)


def test_yaal_empty_or_nonpositive_returns_nan() -> None:
    assert math.isnan(yaal([], 2.0))
    assert math.isnan(yaal([1.0], 0.0))


def test_yaal_summary_computes_ms_percentiles() -> None:
    res = yaal_summary([([1.5, 2.5], 2.0), ([1.0, 2.0], 2.0)])
    assert res.name == "yaal_ms"
    assert res.value == pytest.approx(0.0)
    assert res.detail["p95"] == pytest.approx(500.0)
    assert res.detail["measured"] == 2


def test_vad_false_trigger_rate() -> None:
    res = vad_false_trigger_rate(
        [False, True, False, False], total_noise_duration_s=120.0
    )
    assert res.name == "vad_false_trigger_rate"
    assert res.value == pytest.approx(0.25)
    assert res.detail["triggered"] == 1
    assert res.detail["triggers_per_min"] == pytest.approx(0.5)
