"""Piper TTS — the primary Vietnamese baseline (D23).

Piper is the only Vietnamese TTS candidate that ships ONNX, the format
Qualcomm's runtime consumes, so it needs no conversion step before Phase 6.
`piper-tts` bundles its own espeak-ng data and native bridge, so no system
`espeak-ng` install is required.

Batch-shaped in the sense that matters: by default one `push` synthesizes the
whole text and emits one event. With `sentence_chunking=True`, `push`
synthesizes only the first chunk and `flush` emits the rest, so the driver can
stamp TTS_FIRST_AUDIO before the whole utterance is synthesized. The default
stays off so existing configs keep their exact behaviour.

The sample rate is read from the voice's own JSON, never hardcoded. The
Vietnamese baseline runs at 22050 Hz while the fixtures are 16000 Hz; assuming
16000 would stretch every utterance by 1.38x and drop its pitch, and nothing
downstream would flag it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from onevoice.interfaces import BaseTTS
from onevoice.provenance import params_hash
from onevoice.registry import register
from onevoice.types import TtsEvent

DEFAULT_VOICE = "vi_VN-vais1000-medium"

#: Where voice files live. Override with ONEVOICE_PIPER_VOICES.
VOICES_DIR = Path(
    os.environ.get("ONEVOICE_PIPER_VOICES", Path.home() / ".cache/onevoice/piper")
)

_INSTALL_HINT = (
    "piper-tts is not installed. Install it with: uv sync --extra tts-piper. "
    "It bundles its own espeak-ng data, so no system espeak-ng is needed."
)


def voice_paths(voice: str, voices_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Return the (onnx, config) paths for a voice name.

    Pure path arithmetic — safe to call with nothing installed, which is why the
    structural tests can use it.
    """
    root = Path(voices_dir) if voices_dir is not None else VOICES_DIR
    return root / f"{voice}.onnx", root / f"{voice}.onnx.json"


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_BOUNDARY = re.compile(r"(?<=[,;:])\s+")


def _split_words(segment: str, max_chars: int) -> list[str]:
    words = segment.split()
    if not words:
        return []
    chunks: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            chunks.append(current)
            current = word
    chunks.append(current)
    return chunks


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    if len(segment) <= max_chars:
        return [segment]
    clauses = [part for part in _CLAUSE_BOUNDARY.split(segment) if part]
    if len(clauses) <= 1:
        return _split_words(segment, max_chars)

    chunks: list[str] = []
    current = ""
    for clause in clauses:
        if not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        else:
            chunks.extend(_split_words(current, max_chars))
            current = clause
    if current:
        chunks.extend(_split_words(current, max_chars))
    return chunks


def split_text_chunks(text: str, max_chars: int = 100) -> list[str]:
    """Split text for incremental synthesis.

    Prefer sentence boundaries, then clause punctuation, then word boundaries.
    A non-positive ``max_chars`` disables splitting.
    """
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if max_chars <= 0:
        return [normalized]

    chunks: list[str] = []
    for sentence in _SENTENCE_BOUNDARY.split(normalized):
        chunks.extend(_split_long_segment(sentence, max_chars))
    return [chunk for chunk in chunks if chunk.strip()]


@register("tts", "piper")
class PiperTTS(BaseTTS):
    """Synthesizes with a Piper ONNX voice."""

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        tgt_lang: str = "vi",
        voices_dir: str | Path | None = None,
        sentence_chunking: bool = False,
        max_chunk_chars: int = 100,
    ) -> None:
        try:
            from piper import PiperVoice
        except ImportError as exc:  # pragma: no cover - exercised without extra
            raise RuntimeError(_INSTALL_HINT) from exc

        if sentence_chunking and max_chunk_chars < 20:
            raise ValueError("max_chunk_chars must be at least 20")
        self.voice = voice
        self.tgt_lang = tgt_lang
        self._voices_dir = voices_dir
        self.sentence_chunking = sentence_chunking
        self.max_chunk_chars = max_chunk_chars
        self._pending_chunks: list[str] = []

        onnx_path, config_path = voice_paths(voice, voices_dir)
        if not onnx_path.is_file() or not config_path.is_file():
            raise RuntimeError(
                f"Piper voice {voice!r} not found at {onnx_path.parent}. "
                f"Fetch it with: uv run python scripts/fetch_piper_voice.py {voice}"
            )

        # The voice declares its own rate; never assume the pipeline's.
        self.sample_rate = int(
            json.loads(config_path.read_text(encoding="utf-8"))["audio"]["sample_rate"]
        )
        self._voice = PiperVoice.load(onnx_path, config_path)

    def provenance(self) -> dict[str, object]:
        """D46: exactly which voice produced this run's audio.

        Piper loads a file, not a Hub checkpoint, so there is no library-
        reported commit. The weight hash is the anchor the schema requires and
        is the stronger identity: it pins the exact bytes rather than a ref.

        Voice selection is part of the experiment as much as the model is - two
        Piper voices differ more than two checkpoints of one voice would.
        """
        onnx_path, _ = voice_paths(self.voice, self._voices_dir)
        return {
            "component": "piper",
            "implementation": f"{type(self).__module__}.{type(self).__qualname__}",
            "model_id": "rhasspy/piper-voices",
            "revision": "default",
            "weight_hash": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "params_hash": params_hash(
                {
                    "voice": self.voice,
                    "tgt_lang": self.tgt_lang,
                    "sentence_chunking": self.sentence_chunking,
                    "max_chunk_chars": self.max_chunk_chars,
                }
            ),
            "invocation": {
                "voice": self.voice,
                "tgt_lang": self.tgt_lang,
                "sample_rate": self.sample_rate,
                "sentence_chunking": self.sentence_chunking,
                "max_chunk_chars": self.max_chunk_chars,
            },
            "weight_bytes": onnx_path.stat().st_size,
        }

    def _synthesize(
        self, text: str, is_final: bool
    ) -> TtsEvent | None:
        parts = [
            np.asarray(chunk.audio_float_array, dtype=np.float32)
            for chunk in self._voice.synthesize(text)
        ]
        if not parts:
            return None

        pcm = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return TtsEvent(
            pcm=np.clip(pcm, -1.0, 1.0).astype(np.float32),
            sample_rate=self.sample_rate,
            t_wall=0.0,
            is_final=is_final,
        )

    def push(self, text: str, is_final: bool = False) -> Sequence[TtsEvent]:
        self._check_not_flushed()
        if not text.strip():
            return []

        if not self.sentence_chunking:
            event = self._synthesize(text, is_final)
            return [] if event is None else [event]

        chunks = split_text_chunks(text, self.max_chunk_chars)
        if not chunks:
            return []

        # A second push before flush must not reorder audio: hold the new
        # chunks behind the pending ones and emit them all in flush().
        if self._pending_chunks:
            self._pending_chunks.extend(chunks)
            return []

        first, *rest = chunks
        self._pending_chunks.extend(rest)
        event = self._synthesize(first, is_final=is_final and not rest)
        return [] if event is None else [event]

    def flush(self) -> Sequence[TtsEvent]:
        self._mark_flushed()
        chunks = self._pending_chunks
        self._pending_chunks = []
        events: list[TtsEvent] = []
        for index, chunk in enumerate(chunks):
            event = self._synthesize(
                chunk, is_final=index == len(chunks) - 1
            )
            if event is not None:
                events.append(event)
        return events

    def reset(self) -> None:
        super().reset()
        self._pending_chunks = []
