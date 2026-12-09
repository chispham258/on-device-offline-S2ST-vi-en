"""Tests for lazy-imported speech-quality and BLASER 2.0 metrics."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from onevoice.eval.metrics import blaser, speech_quality


def test_missing_dependencies_raise_helpful_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    for mod in ("faster_whisper", "pystoi", "nisqa", "sonar", "fairseq2"):
        monkeypatch.setitem(sys.modules, mod, None)

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")

    with pytest.raises(RuntimeError, match="faster-whisper"):
        speech_quality.tts_asr_wer([wav], ["hello"])
    with pytest.raises(RuntimeError, match="pystoi"):
        speech_quality.stoi_score([wav], [wav])
    with pytest.raises(RuntimeError, match="nisqa"):
        speech_quality.nisqa_score([wav])
    with pytest.raises(RuntimeError, match="sonar-space"):
        blaser.blaser2([wav], [wav])


def test_tts_asr_wer_with_mocked_faster_whisper(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    class FakeWhisperModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, path: str, **kwargs):
            return [SimpleNamespace(text="Hello world.")], None

    fw_mod = types.ModuleType("faster_whisper")
    fw_mod.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_mod)

    wav = tmp_path / "tts.wav"
    wav.write_bytes(b"RIFF")
    res = speech_quality.tts_asr_wer([wav], ["hello world"])
    assert res.name == "tts_asr_wer"
    assert res.value == pytest.approx(0.0)
