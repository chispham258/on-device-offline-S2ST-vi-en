"""Real-time WebSocket S2ST session engine for the OneVoice Web Demo.

Supports two live voice modes (plus a lightweight 'dummy' mode for tests):
- 'offline': SileroVAD -> Gipformer1.5-68M -> EnViT5 CT2 int8 -> PiperTTS
- 'streaming': SileroVAD -> Zipformer-30M-Streaming -> EnViT5 LA-2 -> PiperTTS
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

MODE_CONFIGS: dict[str, str] = {
    "offline": "configs/full_vi_en_gipformer.yaml",
    "streaming": "configs/full_vi_en_zipformer_streaming.yaml",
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
    import onevoice.components.gipformer_asr  # noqa: F401
    import onevoice.components.language_router_tts  # noqa: F401
    import onevoice.components.piper_tts  # noqa: F401
    import onevoice.components.silero_vad  # noqa: F401
    import onevoice.components.t5_mt  # noqa: F401


class S2STPool:
    """Caches heavy VAD/ASR/MT/TTS components per (mode, src_lang, tgt_lang)."""

    def __init__(self, root: Path, models_dir: Path) -> None:
        self.root = root
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get_components(
        self, mode: str, src_lang: str, tgt_lang: str
    ) -> dict[str, Any]:
        if mode == "dummy":
            return {
                "vad": EnergyVAD(threshold=0.01),
                "asr": EchoASR(),
                "mt": IdentityMT(),
                "tts": SilenceTTS(),
                "streaming": False,
            }

        if mode not in MODE_CONFIGS:
            raise ValueError(f"Unsupported S2ST mode: {mode!r}")

        key = (mode, src_lang, tgt_lang)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

            _register_components()
            cfg_path = self.root / MODE_CONFIGS[mode]
            cfg = load_config(cfg_path)
            cfg.languages.src = src_lang
            cfg.languages.tgt = tgt_lang

            # Point CT2 model dir to resolved models_dir if available
            ct2_dir = self.models_dir / "envit5-ct2-int8"
            if ct2_dir.is_dir():
                cfg.mt.params["ct2_model_dir"] = str(ct2_dir)
            else:
                cfg.mt.params.pop("ct2_model_dir", None)
                cfg.mt.params.pop("compute_type", None)
                cfg.mt.params.pop("local_agreement", None)

            vad = build("vad", cfg.vad, languages=cfg.languages)
            asr = build("asr", cfg.asr, languages=cfg.languages)
            mt = build("mt", cfg.mt, languages=cfg.languages)
            tts = build("tts", cfg.tts, languages=cfg.languages)

            bundle = {
                "vad": vad,
                "asr": asr,
                "mt": mt,
                "tts": tts,
                "streaming": bool(cfg.asr.params.get("streaming", False)),
            }
            self._cache[key] = bundle
            return bundle


class S2STSession:
    """Stateful per-WebSocket-connection S2ST processor."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.vad = bundle["vad"]
        self.asr = bundle["asr"]
        self.mt = bundle["mt"]
        self.tts = bundle["tts"]
        self.streaming: bool = bundle["streaming"]

        self.lookback = LookbackBuffer(window_ms=600)
        self._speaking = False
        self._sample_cursor = 0
        self._speech_samples = 0
        self._asr_parts: list[str] = []
        self._mt_parts: list[str] = []
        self._compute_s = 0.0
        self.reset_all()

    def reset_all(self) -> None:
        self.vad.reset()
        self.asr.reset()
        self.mt.reset()
        self.tts.reset()
        self.lookback = LookbackBuffer(window_ms=600)
        self._speaking = False
        self._speech_samples = 0
        self._asr_parts.clear()
        self._mt_parts.clear()
        self._compute_s = 0.0

    def process_pcm(self, pcm: np.ndarray) -> list[dict[str, Any]]:
        """Push a 16kHz float32 PCM chunk through VAD -> ASR -> (optional MT)."""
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
                self._asr_parts.clear()
                self._mt_parts.clear()
                self._compute_s = 0.0
                events_out.append({"type": "vad", "state": "speech_start"})

                t0 = time.perf_counter()
                for past_chunk in self.lookback.since(vev.t_audio):
                    self._speech_samples += len(past_chunk.pcm)
                    self._push_asr_chunk(past_chunk, events_out)
                self._compute_s += time.perf_counter() - t0

            elif vev.kind == "speech_end" and self._speaking:
                ended_this_chunk = True

        if self._speaking and not started_this_chunk:
            self._speech_samples += len(chunk.pcm)
            t0 = time.perf_counter()
            self._push_asr_chunk(chunk, events_out)
            self._compute_s += time.perf_counter() - t0

        if ended_this_chunk:
            events_out.extend(self.finish_utterance())

        return events_out

    def _push_asr_chunk(
        self, chunk: AudioChunk, events_out: list[dict[str, Any]]
    ) -> None:
        for aev in self.asr.push(chunk):
            if aev.text:
                if self.streaming:
                    self._asr_parts.append(aev.text)
                    events_out.append(
                        {"type": "asr_partial", "text": " ".join(self._asr_parts)}
                    )
                    for mev in self.mt.push(aev.text, is_final=False):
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
        """Flush ASR -> MT -> TTS and emit final text, audio, and metrics."""
        if not self._speaking:
            return []

        events_out: list[dict[str, Any]] = [{"type": "vad", "state": "speech_end"}]
        t_e2s_start = time.perf_counter()

        # 1. Flush ASR
        t0 = time.perf_counter()
        for aev in self.asr.flush():
            if aev.text:
                self._asr_parts.append(aev.text)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        asr_text = " ".join(p.strip() for p in self._asr_parts if p.strip()).strip()
        events_out.append({"type": "asr_final", "text": asr_text})

        # 2. MT
        t1 = time.perf_counter()
        if asr_text:
            if not self.streaming:
                for mev in self.mt.push(asr_text, is_final=True):
                    if mev.text:
                        self._mt_parts.append(mev.text)
            for mev in self.mt.flush():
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
            for tev in self.tts.push(mt_text, is_final=True):
                if tev.pcm.size > 0:
                    tts_chunks.append(tev.pcm)
                    tts_sr = tev.sample_rate
            for tev in self.tts.flush():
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

        # Reset for next continuous utterance
        self.asr.reset()
        self.mt.reset()
        self.tts.reset()
        self._speaking = False
        self._speech_samples = 0
        self._asr_parts.clear()
        self._mt_parts.clear()
        self._compute_s = 0.0
        return events_out
