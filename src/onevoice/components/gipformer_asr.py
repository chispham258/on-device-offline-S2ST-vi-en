"""Sherpa-ONNX Zipformer/Gipformer RNN-T ASR wrapper (offline + online streaming)."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from onevoice.interfaces import BaseASR
from onevoice.registry import register
from onevoice.types import AsrEvent, AudioChunk

DEFAULT_MODEL = "g-group-ai-lab/gipformer1.5-68M-rnnt"
_TARGET_SR = 16000


def _pick_onnx(directory: Path, stem: str) -> str:
    for candidate in (f"{stem}.int8.onnx", f"{stem}.onnx"):
        path = directory / candidate
        if path.is_file():
            return str(path)
    matches = sorted(directory.glob(f"{stem}*.onnx"))
    if matches:
        return str(matches[0])
    raise FileNotFoundError(f"Missing {stem}*.onnx in {directory}")


def _resolve_files(
    model_name: str,
    model_dir: str | None,
    encoder_file: str | None = None,
    decoder_file: str | None = None,
    joiner_file: str | None = None,
) -> tuple[str, str, str, str]:
    if model_dir is not None:
        root = Path(model_dir)
        tokens = root / "tokens.txt"
        if not tokens.is_file():
            raise FileNotFoundError(f"Missing tokens.txt in {root}")

        def _local_or_pick(explicit: str | None, stem: str) -> str:
            if explicit is not None:
                p = root / explicit
                if not p.is_file():
                    raise FileNotFoundError(f"Missing {explicit} in {root}")
                return str(p)
            return _pick_onnx(root, stem)

        return (
            _local_or_pick(encoder_file, "encoder"),
            _local_or_pick(decoder_file, "decoder"),
            _local_or_pick(joiner_file, "joiner"),
            str(tokens),
        )

    import sentencepiece as spm
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    enc = hf_hub_download(model_name, encoder_file or "encoder.onnx")
    dec = hf_hub_download(model_name, decoder_file or "decoder.onnx")
    joi = hf_hub_download(model_name, joiner_file or "joiner.onnx")
    try:
        tokens = hf_hub_download(model_name, "tokens.txt")
    except EntryNotFoundError:
        sp = spm.SentencePieceProcessor(
            model_file=hf_hub_download(model_name, "bpe.model")
        )
        out = Path(tempfile.mkdtemp(prefix="sherpa-")) / "tokens.txt"
        out.write_text(
            "".join(
                f"{sp.id_to_piece(i)} {i}\n" for i in range(sp.get_piece_size())
            ),
            encoding="utf-8",
        )
        tokens = str(out)
    return enc, dec, joi, tokens


@register("asr", "gipformer")
class GipformerASR(BaseASR):
    """Zipformer/Gipformer RNN-T ASR via sherpa-onnx (CPU, no KenLM)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model_dir: str | None = None,
        src_lang: str = "vi",
        decoding_method: str = "greedy_search",
        max_active_paths: int = 4,
        num_threads: int = 4,
        streaming: bool = False,
        min_emit_words: int = 1,
        encoder_file: str | None = None,
        decoder_file: str | None = None,
        joiner_file: str | None = None,
        auto_gain: bool = False,
        target_rms: float = 0.08,
        max_gain: float = 60.0,
    ) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "gipformer requires sherpa-onnx, which is not installed. "
                "Install it in an isolated env: pip install sherpa-onnx"
            ) from exc

        self._model_name = model_name
        self._model_dir = model_dir
        self._src_lang = src_lang
        self._decoding_method = decoding_method
        self._max_active_paths = max_active_paths
        self._num_threads = num_threads
        self._streaming = streaming
        self._min_emit_words = max(1, min_emit_words)
        self._auto_gain = auto_gain
        self._target_rms = target_rms
        self._max_gain = max_gain

        enc, dec, joi, tokens = _resolve_files(
            model_name, model_dir, encoder_file, decoder_file, joiner_file
        )
        factory = (
            sherpa_onnx.OnlineRecognizer.from_transducer
            if streaming
            else sherpa_onnx.OfflineRecognizer.from_transducer
        )
        self._rec = factory(
            encoder=enc,
            decoder=dec,
            joiner=joi,
            tokens=tokens,
            num_threads=num_threads,
            sample_rate=_TARGET_SR,
            feature_dim=80,
            decoding_method=decoding_method,
            max_active_paths=max_active_paths,
        )
        self._chunks: list[np.ndarray] = []
        self._t_last = 0.0
        self._stream = None
        self._emitted_words = 0
        self._agc_rms = 0.0

    def _apply_agc(self, pcm: np.ndarray, *, streaming: bool) -> np.ndarray:
        """Boost ultra-quiet audio toward target_rms when auto_gain is enabled."""
        if not self._auto_gain or pcm.size == 0:
            return pcm
        if streaming:
            c_rms = float(np.sqrt(np.mean(pcm * pcm)))
            if c_rms > 1e-4:
                if self._agc_rms == 0.0:
                    self._agc_rms = c_rms
                else:
                    alpha = 0.3 if c_rms > self._agc_rms else 0.02
                    self._agc_rms = alpha * c_rms + (1.0 - alpha) * self._agc_rms
            if self._agc_rms <= 1e-6:
                return pcm
            gain = min(self._max_gain, max(1.0, self._target_rms / self._agc_rms))
        else:
            peak = float(np.max(np.abs(pcm)))
            if peak <= 1e-8:
                return pcm
            active = pcm[np.abs(pcm) > 0.05 * peak]
            target = active if active.size >= 160 else pcm
            active_rms = float(np.sqrt(np.mean(target * target)))
            if active_rms <= 1e-6:
                return pcm
            gain = min(self._max_gain, max(1.0, self._target_rms / active_rms))
        out = pcm * gain
        out_peak = float(np.max(np.abs(out)))
        if out_peak > 0.95:
            out = out * (0.95 / out_peak)
        return out.astype(np.float32)

    def push(self, chunk: AudioChunk) -> Sequence[AsrEvent]:
        self._check_not_flushed()
        if len(chunk.pcm) == 0:
            return []
        if chunk.sample_rate != _TARGET_SR:
            raise ValueError(
                f"GipformerASR requires {_TARGET_SR} Hz, got {chunk.sample_rate}"
            )
        pcm = np.asarray(chunk.pcm, dtype=np.float32)
        self._t_last = chunk.t_start + len(pcm) / float(chunk.sample_rate)
        if not self._streaming:
            self._chunks.append(pcm)
            return []

        if self._stream is None:
            self._stream = self._rec.create_stream()
        pcm = self._apply_agc(pcm, streaming=True)
        self._stream.accept_waveform(_TARGET_SR, pcm)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        words = self._rec.get_result(self._stream).lower().strip().split()
        # Hold back the trailing word while streaming to avoid mid-word splits.
        safe_end = len(words) - 1
        if safe_end - self._emitted_words >= self._min_emit_words:
            delta = " ".join(words[self._emitted_words : safe_end])
            self._emitted_words = safe_end
            return [
                AsrEvent(
                    text=delta,
                    is_final=False,
                    confidence=None,
                    t_audio_end=self._t_last,
                    t_wall=0.0,
                )
            ]
        return []

    def flush(self) -> Sequence[AsrEvent]:
        self._mark_flushed()
        if self._streaming:
            if self._stream is None:
                return []
            self._stream.accept_waveform(
                _TARGET_SR, np.zeros(int(0.3 * _TARGET_SR), dtype=np.float32)
            )
            self._stream.input_finished()
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)
            words = self._rec.get_result(self._stream).lower().strip().split()
            tail = " ".join(words[self._emitted_words :])
            if not tail:
                return []
            return [
                AsrEvent(
                    text=tail,
                    is_final=True,
                    confidence=None,
                    t_audio_end=self._t_last,
                    t_wall=0.0,
                )
            ]

        if not self._chunks:
            return []
        pcm = self._apply_agc(np.concatenate(self._chunks), streaming=False)
        stream = self._rec.create_stream()
        stream.accept_waveform(_TARGET_SR, pcm)
        self._rec.decode_stream(stream)
        text = stream.result.text.lower().strip()
        if not text:
            return []
        return [
            AsrEvent(
                text=text,
                is_final=True,
                confidence=None,
                t_audio_end=self._t_last,
                t_wall=0.0,
            )
        ]

    def reset(self) -> None:
        super().reset()
        self._chunks = []
        self._t_last = 0.0
        self._stream = None
        self._emitted_words = 0
        self._agc_rms = 0.0

    def provenance(self) -> dict[str, object]:
        return {
            "component": "asr",
            "implementation": type(self).__name__,
            "model_id": self._model_name,
            "backend": "sherpa_onnx",
            "src_lang": self._src_lang,
            "decoding_method": self._decoding_method,
            "max_active_paths": self._max_active_paths,
            "num_threads": self._num_threads,
            "streaming": self._streaming,
            "auto_gain": self._auto_gain,
        }
