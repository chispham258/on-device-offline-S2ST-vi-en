"""Streaming & VAD metrics: YAAL lagging and VAD false-trigger rate."""

from __future__ import annotations

import math

from onevoice.eval.metrics.base import MetricResult
from onevoice.eval.metrics.timing import _percentile


def yaal(
    emit_times: list[float],
    audio_duration_s: float,
    target_len: int | None = None,
) -> float:
    """Yet Another Average Lagging in seconds for one utterance.

    For N emitted units at times d_1..d_N over speech duration T, the ideal
    schedule is t*_i = (i / N) * T. Averages (d_i - t*_i) over units emitted
    before T (or all units if none precede T).
    """
    if not emit_times or audio_duration_s <= 0:
        return math.nan
    n_total = target_len if target_len and target_len > 0 else len(emit_times)
    lags = [
        d - (i / n_total) * audio_duration_s
        for i, d in enumerate(emit_times, start=1)
        if d <= audio_duration_s
    ]
    if not lags:
        lags = [
            d - (i / n_total) * audio_duration_s
            for i, d in enumerate(emit_times, start=1)
        ]
    return sum(lags) / len(lags)


def yaal_summary(utterances: list[tuple[list[float], float]]) -> MetricResult:
    """Summarize YAAL (ms) across utterances."""
    values_ms = [
        v * 1000.0 for times, dur in utterances if not math.isnan(v := yaal(times, dur))
    ]
    if not values_ms:
        return MetricResult(
            name="yaal_ms",
            value=math.nan,
            detail={"p50": math.nan, "p95": math.nan, "measured": 0},
        )
    values_ms.sort()
    p50 = _percentile(values_ms, 0.50)
    p95 = _percentile(values_ms, 0.95)
    return MetricResult(
        name="yaal_ms",
        value=p50,
        detail={"p50": p50, "p95": p95, "measured": len(values_ms)},
    )


def vad_false_trigger_rate(
    triggered_flags: list[bool],
    total_noise_duration_s: float,
) -> MetricResult:
    """Clip-level false-alarm rate and triggers/minute on noise-only audio."""
    if not triggered_flags:
        return MetricResult(
            name="vad_false_trigger_rate",
            value=math.nan,
            detail={"triggered": 0, "total_clips": 0, "triggers_per_min": math.nan},
        )
    triggered = sum(1 for f in triggered_flags if f)
    rate = triggered / len(triggered_flags)
    tpm = (
        triggered / (total_noise_duration_s / 60.0)
        if total_noise_duration_s > 0
        else math.nan
    )
    return MetricResult(
        name="vad_false_trigger_rate",
        value=rate,
        detail={
            "triggered": triggered,
            "total_clips": len(triggered_flags),
            "triggers_per_min": round(tpm, 4) if not math.isnan(tpm) else math.nan,
        },
    )
