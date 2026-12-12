"""Real-time WebSocket S2ST session engine for the OneVoice Web Demo.

Supports two live voice modes (plus a lightweight 'dummy' mode for tests):
- 'offline': SileroVAD -> Gipformer1.5 (vi) or faster-whisper base.en (en) -> EnViT5
- 'streaming': SileroVAD -> Zipformer-30M (vi) or faster-whisper base.en -> EnViT5 LA-2

Supports direction='auto' (WhisperLID binary {vi, en}), 'vi-en', or 'en-vi'.
"""

from __future__ import annotations

import base64
import io
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from onevoice.components.dummy.echo_asr import EchoASR
from onevoice.components.dummy.energy_vad import EnergyVAD
from onevoice.components.dummy.identity_mt import IdentityMT
from onevoice.components.dummy.silence_tts import SilenceTTS
from onevoice.config import build, load_config
from onevoice.lookback import LookbackBuffer
from onevoice.types import AudioChunk

SAMPLE_RATE = 16000
LID_WINDOW_SAMPLES = int(2.0 * SAMPLE_RATE)

DIRECTION_CONFIGS: dict[tuple[str, str], str] = {
    ("offline", "vi-en"): "configs/full_vi_en_gipformer.yaml",
    ("streaming", "vi-en"): "configs/full_vi_en_zipformer_streaming.yaml",
    ("offline", "en-vi"): "configs/full_en_vi_faster_whisper.yaml",
    ("streaming", "en-vi"): "configs/full_en_vi_faster_whisper.yaml",
}


def pcm_to_wav_b64(pcm: np.ndarray, sample_rate: int) -> str:
    """Encode float32 [-1, 1] mono audio to base64 16-bit PCM WAV."""
    clipped = np.clip(pcm, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _register_components() -> None:
    """Import real component modules so their @register decorators run (D7)."""
    import onevoice.components.faster_whisper_asr  # noqa: F401
    import onevoice.components.gipformer_asr  # noqa: F401
    import onevoice.components.language_router_tts  # noqa: F401
    import onevoice.components.piper_tts  # noqa: F401
    import onevoice.components.silero_vad  # noqa: F401
    import onevoice.components.t5_mt  # noqa: F401


class S2STPool:
    """Caches heavy VAD/LID/ASR/MT/TTS components across WebSocket sessions."""

    def __init__(self, root: Path, models_dir: Path) -> None:
        self.root = root
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._pipelines: dict[tuple[str, str], dict[str, Any]] = {}
        self._vads: dict[str, Any] = {}
        self._lid: Any | None = None

    def get_lid(self) -> Any:
        with self._lock:
            if self._lid is None:
                from onevoice.components.whisper_lid import WhisperLID

                self._lid = WhisperLID(
                    model_size="tiny",
                    compute_type="int8",
                    cpu_threads=4,
                    window_s=2.0,
                )
            return self._lid

    def get_vad(self, mode: str) -> Any:
        if mode == "dummy":
            return EnergyVAD(threshold=0.01)
        if mode not in ("offline", "streaming"):
            raise ValueError(f"Unsupported S2ST mode: {mode!r}")

        with self._lock:
            if mode in self._vads:
                return self._vads[mode]
            _register_components()
            cfg = load_config(self.root / DIRECTION_CONFIGS[(mode, "vi-en")])
            vad = build("vad", cfg.vad)
            self._vads[mode] = vad
            return vad

    def get_pipeline(self, mode: str, direction: str) -> dict[str, Any]:
        if mode == "dummy":
            return {
                "asr": EchoASR(),
                "mt": IdentityMT(),
                "tts": SilenceTTS(),
                "streaming": False,
                "src_lang": "vi" if direction != "en-vi" else "en",
                "tgt_lang": "en" if direction != "en-vi" else "vi",
            }

        if (mode, direction) not in DIRECTION_CONFIGS:
            raise ValueError(
                f"Unsupported S2ST (mode={mode!r}, direction={direction!r})"
            )

        key = (mode, direction)
        with self._lock:
            if key in self._pipelines:
                return self._pipelines[key]

            _register_components()
            cfg = load_config(self.root / DIRECTION_CONFIGS[key])

            ct2_dir = self.models_dir / "envit5-ct2-int8"
            if ct2_dir.is_dir():
                cfg.mt.params["ct2_model_dir"] = str(ct2_dir)
            else:
                cfg.mt.params.pop("ct2_model_dir", None)
                cfg.mt.params.pop("compute_type", None)
                cfg.mt.params.pop("local_agreement", None)

            asr = build("asr", cfg.asr, languages=cfg.languages)
            mt = build("mt", cfg.mt, languages=cfg.languages)
            tts = build("tts", cfg.tts, languages=cfg.languages)

            bundle = {
                "asr": asr,
                "mt": mt,
                "tts": tts,
                "streaming": bool(cfg.asr.params.get("streaming", False)),
                "src_lang": cfg.languages.src,
                "tgt_lang": cfg.languages.tgt,
            }
            self._pipelines[key] = bundle
            return bundle

    def warm(self, mode: str, direction_mode: str) -> None:
        """Preload VAD, LID (if auto), and target pipeline(s)."""
        self.get_vad(mode)
        if direction_mode == "auto":
            if mode != "dummy":
                self.get_lid()
            self.get_pipeline(mode, "vi-en")
            self.get_pipeline(mode, "en-vi")
        else:
            self.get_pipeline(mode, direction_mode)


class S2STSession:
    """Stateful per-WebSocket-connection S2ST processor with optional Auto-LID."""

    def __init__(
        self,
        pool: S2STPool,
        mode: str,
        direction_mode: str = "auto",
        lid_override: Any | None = None,
    ) -> None:
        self.pool = pool
        self.mode = mode
        self.direction_mode = direction_mode
        self._lid_override = lid_override

        self.vad = pool.get_vad(mode)
        self.lookback = LookbackBuffer(window_ms=600)
        self._speaking = False
        self._sample_cursor = 0
        self._speech_samples = 0
        self._speech_chunks: list[AudioChunk] = []
        self._active_bundle: dict[str, Any] | None = None
        self._asr_parts: list[str] = []
        self._mt_parts: list[str] = []
        self._compute_s = 0.0
        self.reset_all()

    def reset_all(self) -> None:
        self.vad.reset()
        self.lookback = LookbackBuffer(window_ms=600)
        self._speaking = False
        self._speech_samples = 0
        self._speech_chunks.clear()
        self._asr_parts.clear()
        self._mt_parts.clear()
        self._compute_s = 0.0
        if self.direction_mode != "auto":
            self._active_bundle = self.pool.get_pipeline(self.mode, self.direction_mode)
            self._reset_bundle(self._active_bundle)
        else:
            self._active_bundle = None

    @staticmethod
    def _reset_bundle(bundle: dict[str, Any]) -> None:
        bundle["asr"].reset()
        bundle["mt"].reset()
        bundle["tts"].reset()

    def _run_lid(self, events_out: list[dict[str, Any]]) -> dict[str, Any]:
        """Detect language from buffered speech chunks and select pipeline."""
        if self._active_bundle is not None:
            return self._active_bundle

        pcm = (
            np.concatenate([c.pcm for c in self._speech_chunks])
            if self._speech_chunks
            else np.zeros(0, dtype=np.float32)
        )
        if self.mode == "dummy" and self._lid_override is None:
            detected, scores = "vi", {"vi": 1.0, "en": 0.0}
        else:
            lid = self._lid_override or self.pool.get_lid()
            detected, scores = lid.detect(pcm, sample_rate=SAMPLE_RATE)

        direction = "en-vi" if detected == "en" else "vi-en"
        bundle = self.pool.get_pipeline(self.mode, direction)
        self._reset_bundle(bundle)
        self._active_bundle = bundle
        events_out.append(
            {
                "type": "lid",
                "src_lang": bundle["src_lang"],
                "tgt_lang": bundle["tgt_lang"],
                "scores": {k: round(v, 3) for k, v in scores.items()},
            }
        )
        return bundle

    def process_pcm(self, pcm: np.ndarray) -> list[dict[str, Any]]:
        """Push 16kHz float32 PCM through VAD -> (LID) -> ASR -> (optional MT)."""
        if pcm.size == 0:
            return []

        events_out: list[dict[str, Any]] = []
        t_start = self._sample_cursor / float(SAMPLE_RATE)
        self._sample_cursor += len(pcm)
        chunk = AudioChunk(pcm=pcm, sample_rate=SAMPLE_RATE, t_start=t_start)
        self.lookback.append(chunk)

        vad_events = self.vad.push(chunk)
        started_this_chunk = False
        ended_this_chunk = False

        for vev in vad_events:
            if vev.kind == "speech_start" and not self._speaking:
                self._speaking = True
                started_this_chunk = True
                self._speech_samples = 0
                self._speech_chunks.clear()
                self._asr_parts.clear()
                self._mt_parts.clear()
                self._compute_s = 0.0
                if self.direction_mode == "auto":
                    self._active_bundle = None
                else:
                    self._active_bundle = self.pool.get_pipeline(
                        self.mode, self.direction_mode
                    )
                    self._reset_bundle(self._active_bundle)
                events_out.append({"type": "vad", "state": "speech_start"})

                t0 = time.perf_counter()
                for past_chunk in self.lookback.since(vev.t_audio):
                    self._consume_speech_chunk(past_chunk, events_out)
                self._compute_s += time.perf_counter() - t0

            elif vev.kind == "speech_end" and self._speaking:
                ended_this_chunk = True

        if self._speaking and not started_this_chunk:
            t0 = time.perf_counter()
            self._consume_speech_chunk(chunk, events_out)
            self._compute_s += time.perf_counter() - t0

        if ended_this_chunk:
            events_out.extend(self.finish_utterance())

        return events_out

    def _consume_speech_chunk(
        self, chunk: AudioChunk, events_out: list[dict[str, Any]]
    ) -> None:
        self._speech_samples += len(chunk.pcm)
        self._speech_chunks.append(chunk)

        # In Auto-LID streaming mode, wait up to 2.0s before locking language.
        if self._active_bundle is None:
            if self.mode == "streaming" and self._speech_samples >= LID_WINDOW_SAMPLES:
                bundle = self._run_lid(events_out)
                for c in self._speech_chunks:
                    self._push_asr_chunk(bundle, c, events_out)
            return

        self._push_asr_chunk(self._active_bundle, chunk, events_out)

    def _push_asr_chunk(
        self,
        bundle: dict[str, Any],
        chunk: AudioChunk,
        events_out: list[dict[str, Any]],
    ) -> None:
        streaming: bool = bundle["streaming"]
        asr = bundle["asr"]
        mt = bundle["mt"]
        for aev in asr.push(chunk):
            if aev.text:
                if streaming:
                    self._asr_parts.append(aev.text)
                    events_out.append(
                        {"type": "asr_partial", "text": " ".join(self._asr_parts)}
                    )
                    for mev in mt.push(aev.text, is_final=False):
                        if mev.text:
                            self._mt_parts.append(mev.text)
                            events_out.append(
                                {
                                    "type": "mt_partial",
                                    "text": " ".join(self._mt_parts),
                                }
                            )
                else:
                    self._asr_parts.append(aev.text)

    def finish_utterance(self) -> list[dict[str, Any]]:
        """Run LID if pending, flush ASR -> MT -> TTS, and emit results + metrics."""
        if not self._speaking:
            return []

        events_out: list[dict[str, Any]] = [{"type": "vad", "state": "speech_end"}]
        t_e2s_start = time.perf_counter()

        # If Auto-LID hasn't resolved yet (offline or <2s utterance), resolve now.
        if self._active_bundle is None:
            bundle = self._run_lid(events_out)
            for c in self._speech_chunks:
                self._push_asr_chunk(bundle, c, events_out)
        else:
            bundle = self._active_bundle

        asr = bundle["asr"]
        mt = bundle["mt"]
        tts = bundle["tts"]
        streaming: bool = bundle["streaming"]

        # 1. Flush ASR
        t0 = time.perf_counter()
        for aev in asr.flush():
            if aev.text:
                self._asr_parts.append(aev.text)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        asr_text = " ".join(p.strip() for p in self._asr_parts if p.strip()).strip()
        events_out.append({"type": "asr_final", "text": asr_text})

        # 2. MT
        t1 = time.perf_counter()
        if asr_text:
            if not streaming:
                for mev in mt.push(asr_text, is_final=True):
                    if mev.text:
                        self._mt_parts.append(mev.text)
            for mev in mt.flush():
                if mev.text:
                    self._mt_parts.append(mev.text)
        mt_ms = (time.perf_counter() - t1) * 1000.0
        mt_text = " ".join(p.strip() for p in self._mt_parts if p.strip()).strip()
        events_out.append({"type": "mt_final", "text": mt_text})

        # 3. TTS
        t2 = time.perf_counter()
        tts_chunks: list[np.ndarray] = []
        tts_sr = 22050
        if mt_text:
            for tev in tts.push(mt_text, is_final=True):
                if tev.pcm.size > 0:
                    tts_chunks.append(tev.pcm)
                    tts_sr = tev.sample_rate
            for tev in tts.flush():
                if tev.pcm.size > 0:
                    tts_chunks.append(tev.pcm)
                    tts_sr = tev.sample_rate
        tts_ms = (time.perf_counter() - t2) * 1000.0

        if tts_chunks:
            audio = np.concatenate(tts_chunks)
            events_out.append(
                {
                    "type": "tts_audio",
                    "wav_b64": pcm_to_wav_b64(audio, tts_sr),
                    "sample_rate": tts_sr,
                }
            )

        e2s_ms = (time.perf_counter() - t_e2s_start) * 1000.0
        total_compute_s = self._compute_s + (e2s_ms / 1000.0)
        audio_s = self._speech_samples / float(SAMPLE_RATE)
        rtf = (total_compute_s / audio_s) if audio_s > 0 else 0.0

        events_out.append(
            {
                "type": "metrics",
                "e2s_ms": round(e2s_ms, 1),
                "rtf": round(rtf, 3),
                "asr_ms": round(asr_ms, 1),
                "mt_ms": round(mt_ms, 1),
                "tts_ms": round(tts_ms, 1),
                "audio_s": round(audio_s, 2),
            }
        )

        self._reset_bundle(bundle)
        self._speaking = False
        self._speech_samples = 0
        self._speech_chunks.clear()
        self._asr_parts.clear()
        self._mt_parts.clear()
        self._compute_s = 0.0
        return events_out
