"""Lightweight Language Identification (LID) using faster-whisper int8."""

from __future__ import annotations

from typing import Any

import numpy as np


class WhisperLID:
    """Binary/multi-language speech LID on the first `window_s` seconds.

    Defaults match the `exp_lid_bench.py` benchmark (`tiny`, `int8`, 4 threads,
    2.0 s window, ~284 ms p50 on Apple M1 CPU).
    """

    def __init__(
        self,
        model_size: str = "tiny",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        window_s: float = 2.0,
        allowed_langs: tuple[str, ...] = ("vi", "en"),
        fallback_lang: str = "vi",
        model: Any | None = None,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.window_s = window_s
        self.allowed_langs = allowed_langs
        self.fallback_lang = fallback_lang
        self._model = model

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def detect(
        self, pcm: np.ndarray, sample_rate: int = 16000
    ) -> tuple[str, dict[str, float]]:
        """Detect spoken language from the leading speech window.

        Returns `(best_lang, scores_by_allowed_lang)`.
        """
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.size == 0:
            return self.fallback_lang, {}

        win_samples = max(1, int(round(self.window_s * sample_rate)))
        seg = arr[:win_samples]
        model = self._ensure_model()
        _top_lang, _top_prob, all_probs = model.detect_language(seg)
        pmap = dict(all_probs)
        scores = {lang: float(pmap.get(lang, 0.0)) for lang in self.allowed_langs}
        if not scores:
            return self.fallback_lang, {}
        best = max(self.allowed_langs, key=lambda lang: scores[lang])
        return best, scores
