"""Unit tests for WhisperLID (uses a lightweight fake model, no downloads)."""

from __future__ import annotations

import numpy as np

from onevoice.components.whisper_lid import WhisperLID


class _FakeWhisperModel:
    def __init__(self, probs: list[tuple[str, float]]) -> None:
        self._probs = probs
        self.last_len: int | None = None

    def detect_language(self, seg: np.ndarray):
        self.last_len = len(seg)
        top_lang, top_prob = self._probs[0]
        return top_lang, top_prob, self._probs


def test_whisper_lid_picks_highest_allowed_lang() -> None:
    # Even if 'ja' is top-1 overall, binary {vi, en} picks 'vi' over 'en'
    fake = _FakeWhisperModel([("ja", 0.45), ("vi", 0.35), ("en", 0.10)])
    lid = WhisperLID(window_s=2.0, model=fake)
    audio = np.ones(48000, dtype=np.float32)

    lang, scores = lid.detect(audio, sample_rate=16000)

    assert lang == "vi"
    assert scores == {"vi": 0.35, "en": 0.10}
    assert fake.last_len == 32000


def test_whisper_lid_detects_english() -> None:
    fake = _FakeWhisperModel([("en", 0.92), ("vi", 0.03)])
    lid = WhisperLID(window_s=1.5, model=fake)
    audio = np.ones(16000, dtype=np.float32)

    lang, scores = lid.detect(audio, sample_rate=16000)

    assert lang == "en"
    assert scores["en"] > scores["vi"]
    assert fake.last_len == 16000


def test_whisper_lid_empty_audio_returns_fallback() -> None:
    fake = _FakeWhisperModel([("en", 0.99)])
    lid = WhisperLID(fallback_lang="vi", model=fake)

    lang, scores = lid.detect(np.array([], dtype=np.float32))

    assert lang == "vi"
    assert scores == {}
    assert fake.last_len is None
