"""GipformerASR: sherpa-onnx Zipformer/Gipformer RNN-T wrapper tests."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from onevoice.types import AudioChunk


def _install_fake_sherpa(
    monkeypatch: pytest.MonkeyPatch,
    offline_text: str = "Xin Chào Thế Giới",
    online_steps: list[str] | None = None,
) -> list[dict]:
    calls: list[dict] = []
    steps = list(online_steps or ["xin", "xin chào", "xin chào thế giới"])

    class FakeOfflineStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text=offline_text)

        def accept_waveform(self, sr: int, pcm) -> None:
            calls.append({"offline_accept": (sr, len(pcm))})

    class FakeOfflineRecognizer:
        @classmethod
        def from_transducer(cls, **kwargs):
            calls.append({"offline_init": kwargs})
            return cls()

        def create_stream(self):
            return FakeOfflineStream()

        def decode_stream(self, stream) -> None:
            calls.append({"offline_decode": True})

    class FakeOnlineStream:
        def __init__(self) -> None:
            self.idx = -1

        def accept_waveform(self, sr: int, pcm) -> None:
            self.idx = min(self.idx + 1, len(steps) - 1)
            calls.append({"online_accept": (sr, len(pcm))})

        def input_finished(self) -> None:
            self.idx = len(steps) - 1
            calls.append({"online_finished": True})

    class FakeOnlineRecognizer:
        @classmethod
        def from_transducer(cls, **kwargs):
            calls.append({"online_init": kwargs})
            return cls()

        def create_stream(self):
            return FakeOnlineStream()

        def is_ready(self, stream) -> bool:
            return False

        def decode_stream(self, stream) -> None:
            pass

        def get_result(self, stream) -> str:
            return steps[max(0, stream.idx)]

    sherpa_mod = types.ModuleType("sherpa_onnx")
    sherpa_mod.OfflineRecognizer = FakeOfflineRecognizer
    sherpa_mod.OnlineRecognizer = FakeOnlineRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", sherpa_mod)

    hf_mod = types.ModuleType("huggingface_hub")
    hf_mod.hf_hub_download = lambda repo, fname: f"/fake/{repo}/{fname}"
    hf_err = types.ModuleType("huggingface_hub.errors")
    hf_err.EntryNotFoundError = FileNotFoundError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", hf_err)
    monkeypatch.setitem(sys.modules, "sentencepiece", types.ModuleType("sentencepiece"))
    return calls


def test_gipformer_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR
    from onevoice.registry import resolve

    assert resolve("asr", "gipformer") is GipformerASR


def test_offline_push_buffers_and_flush_transcribes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_sherpa(monkeypatch, offline_text="Xin Chào Thế Giới")
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(decoding_method="greedy_search", num_threads=4)
    c1 = AudioChunk(
        pcm=np.zeros(1600, dtype=np.float32), sample_rate=16000, t_start=0.0
    )
    c2 = AudioChunk(
        pcm=np.ones(1600, dtype=np.float32), sample_rate=16000, t_start=0.1
    )

    assert asr.push(c1) == []
    assert asr.push(c2) == []

    events = asr.flush()
    assert len(events) == 1
    assert events[0].text == "xin chào thế giới"
    assert events[0].is_final is True
    assert calls[0]["offline_init"]["decoding_method"] == "greedy_search"


def test_streaming_push_emits_word_safe_deltas_and_flush_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sherpa(
        monkeypatch, online_steps=["xin", "xin chào", "xin chào thế giới"]
    )
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(streaming=True)
    c1 = AudioChunk(
        pcm=np.zeros(1600, dtype=np.float32), sample_rate=16000, t_start=0.0
    )
    c2 = AudioChunk(
        pcm=np.zeros(1600, dtype=np.float32), sample_rate=16000, t_start=0.1
    )

    assert asr.push(c1) == []
    ev = asr.push(c2)
    assert len(ev) == 1
    assert ev[0].is_final is False
    assert ev[0].text == "xin"

    tail = asr.flush()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert tail[0].text == "chào thế giới"


def test_empty_audio_flush_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR()
    assert asr.flush() == []


def test_push_after_flush_raises_until_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR()
    chunk = AudioChunk(
        pcm=np.zeros(800, dtype=np.float32), sample_rate=16000, t_start=0.0
    )
    asr.push(chunk)
    asr.flush()
    with pytest.raises(RuntimeError):
        asr.push(chunk)
    asr.reset()
    assert asr.push(chunk) == []


def test_provenance_records_sherpa_params(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(decoding_method="greedy_search", num_threads=2, streaming=True)
    prov = asr.provenance()
    assert prov["backend"] == "sherpa_onnx"
    assert prov["decoding_method"] == "greedy_search"
    assert prov["num_threads"] == 2
    assert prov["streaming"] is True


def test_missing_dependency_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    from onevoice.components.gipformer_asr import GipformerASR

    with pytest.raises(RuntimeError, match="sherpa-onnx"):
        GipformerASR()


def test_custom_onnx_filenames_passed_to_hf_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    GipformerASR(
        model_name="hynt/Zipformer-30M-RNNT-Streaming-6000h",
        streaming=True,
        encoder_file="encoder-chunk-16.fp16.onnx",
        decoder_file="decoder-chunk-16.fp16.onnx",
        joiner_file="joiner-chunk-16.fp16.onnx",
    )
    init = calls[0]["online_init"]
    assert init["encoder"].endswith("encoder-chunk-16.fp16.onnx")
    assert init["decoder"].endswith("decoder-chunk-16.fp16.onnx")
    assert init["joiner"].endswith("joiner-chunk-16.fp16.onnx")


def test_streaming_min_emit_words_batches_partials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sherpa(
        monkeypatch,
        online_steps=[
            "một hai",
            "một hai ba",
            "một hai ba bốn năm",
        ],
    )
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(streaming=True, min_emit_words=3)
    c = AudioChunk(
        pcm=np.zeros(1600, dtype=np.float32), sample_rate=16000, t_start=0.0
    )
    assert asr.push(c) == []  # safe_end=1 < 3
    assert asr.push(c) == []  # safe_end=2 < 3
    ev = asr.push(c)  # safe_end=4 >= 3
    assert len(ev) == 1
    assert ev[0].is_final is False
    assert ev[0].text == "một hai ba bốn"

    tail = asr.flush()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert tail[0].text == "năm"


def test_auto_gain_off_leaves_quiet_audio_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(streaming=True, auto_gain=False)
    quiet = np.full(1600, 0.001, dtype=np.float32)
    out = asr._apply_agc(quiet, streaming=True)
    np.testing.assert_array_equal(out, quiet)


def test_auto_gain_boosts_quiet_streaming_audio_and_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sherpa(monkeypatch)
    from onevoice.components.gipformer_asr import GipformerASR

    asr = GipformerASR(streaming=True, auto_gain=True, target_rms=0.08, max_gain=60.0)
    quiet = np.full(1600, 0.001, dtype=np.float32)
    boosted = asr._apply_agc(quiet, streaming=True)
    assert float(np.sqrt(np.mean(boosted * boosted))) > 0.05
    assert float(np.max(np.abs(boosted))) <= 0.95
    assert asr._agc_rms > 0.0

    asr.reset()
    assert asr._agc_rms == 0.0
