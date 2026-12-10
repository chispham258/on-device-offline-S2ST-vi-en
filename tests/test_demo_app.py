"""Unit tests for scripts/demo_app.py (no model downloads required)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.demo_app import (
    DIRECTIONS,
    NOISE_PRESETS,
    generate_noise,
    mix_audio_with_noise,
    preview_mixed_audio,
    resample_linear,
    resolve_direction,
    to_mono_float32,
)


def test_to_mono_float32_int16_stereo() -> None:
    stereo = np.array([[16384, -16384], [32767, 32767]], dtype=np.int16)
    mono = to_mono_float32(stereo)
    assert mono.dtype == np.float32
    assert mono.shape == (2,)
    assert abs(mono[0]) < 1e-3
    assert mono[1] == pytest.approx(1.0, abs=1e-3)


def test_resample_linear_changes_length() -> None:
    x = np.sin(np.linspace(0, 2 * np.pi, 48000, endpoint=False)).astype(np.float32)
    y = resample_linear(x, orig_sr=48000, target_sr=16000)
    assert len(y) == 16000
    assert y.dtype == np.float32


@pytest.mark.parametrize("preset", NOISE_PRESETS)
def test_generate_noise_deterministic_and_unit_rms(preset: str) -> None:
    n1 = generate_noise(preset, 8000, seed=42)
    n2 = generate_noise(preset, 8000, seed=42)
    assert n1.shape == (8000,)
    np.testing.assert_array_equal(n1, n2)
    if preset == "Clean (No Noise)":
        assert float(np.max(np.abs(n1))) == 0.0
    else:
        rms = float(np.sqrt(np.mean(n1**2)))
        assert rms == pytest.approx(1.0, rel=1e-2)


def test_mix_audio_with_noise_respects_active_snr_and_negative_snr() -> None:
    t = np.arange(16000, dtype=np.float32) / 16000.0
    # Half speech, half silence: active-speech RMS must ignore the silence
    speech = 0.05 * np.sin(2.0 * np.pi * 220.0 * t[:8000]).astype(np.float32)
    clean = np.concatenate([speech, np.zeros(8000, dtype=np.float32)])

    mixed_clean = mix_audio_with_noise(clean, 16000, "Clean (No Noise)", None)
    np.testing.assert_allclose(mixed_clean, clean, atol=1e-6)

    mixed_neg5 = mix_audio_with_noise(clean, 16000, "White Noise", -5.0, seed=7)
    diff = mixed_neg5 - clean
    active_sig_rms = float(np.sqrt(np.mean(speech**2)))
    noise_rms = float(np.sqrt(np.mean(diff**2)))
    measured_snr = 20.0 * np.log10(active_sig_rms / noise_rms)
    assert measured_snr == pytest.approx(-5.0, abs=0.4)
    assert float(np.max(np.abs(mixed_neg5))) <= 0.98


def test_preview_mixed_audio_returns_int16_16k() -> None:
    sr = 16000
    pcm = (0.2 * np.sin(np.linspace(0, 100, 4000))).astype(np.float32)
    out = preview_mixed_audio((sr, pcm), "Fan Noise (Tiếng quạt)", "0 dB (Loud)")
    assert out is not None
    out_sr, out_pcm = out
    assert out_sr == 16000
    assert out_pcm.dtype == np.int16
    assert len(out_pcm) == 4000


def test_resolve_direction_manual_and_auto_lid() -> None:
    class _FakeLID:
        def __init__(self, lang: str) -> None:
            self.lang = lang

        def detect(self, pcm: np.ndarray, sample_rate: int = 16000):
            vi_p = 0.9 if self.lang == "vi" else 0.1
            en_p = 0.9 if self.lang == "en" else 0.1
            return self.lang, {"vi": vi_p, "en": en_p}

    pcm = np.zeros(1600, dtype=np.float32)
    assert resolve_direction(DIRECTIONS[1], pcm) == ("vi", "en", "manual")
    assert resolve_direction(DIRECTIONS[2], pcm) == ("en", "vi", "manual")

    src, tgt, note = resolve_direction(DIRECTIONS[0], pcm, lid=_FakeLID("en"))
    assert (src, tgt) == ("en", "vi")
    assert "LID en" in note
