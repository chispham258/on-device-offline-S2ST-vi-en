"""Speech-quality metrics (D7 lazy): TTS ASR-WER, STOI, DNSMOS P.835, UTMOS, NISQA."""

from __future__ import annotations

from pathlib import Path

from onevoice.eval.metrics.base import MetricResult
from onevoice.eval.metrics.error_rate import wer_normalized


def _can_import(module: str) -> bool:
    try:
        __import__(module)
    except Exception:
        return False
    return True


def tts_asr_wer_available() -> bool:
    return _can_import("faster_whisper")


def stoi_available() -> bool:
    return _can_import("pystoi") and _can_import("soundfile")


def dnsmos_available() -> bool:
    return (
        _can_import("onnxruntime")
        and _can_import("soundfile")
        and _can_import("librosa")
    )


def utmos_available() -> bool:
    return _can_import("torch") and _can_import("torchaudio")


def nisqa_available() -> bool:
    return _can_import("nisqa")


def tts_asr_wer(
    audio_paths: list[str | Path],
    expected_texts: list[str],
    language: str = "en",
    model_size: str = "tiny",
) -> MetricResult:
    """Round-trip intelligibility: transcribe TTS WAVs and score WERn."""
    if len(audio_paths) != len(expected_texts):
        raise ValueError(
            f"length mismatch: audio={len(audio_paths)} text={len(expected_texts)}"
        )
    if not tts_asr_wer_available():
        raise RuntimeError("tts_asr_wer requires faster-whisper (not installed).")
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    hyps: list[str] = []
    for path in audio_paths:
        segments, _ = model.transcribe(str(path), language=language, beam_size=1)
        hyps.append(" ".join(seg.text.strip() for seg in segments).strip())
    res = wer_normalized(hyps, expected_texts)
    return MetricResult(
        name="tts_asr_wer",
        value=res.value,
        detail={"model_size": model_size, "language": language, "n": len(audio_paths)},
    )


def stoi_score(
    clean_paths: list[str | Path],
    degraded_paths: list[str | Path],
    extended: bool = False,
) -> MetricResult:
    """STOI or ESTOI intelligibility between clean and degraded/enhanced WAVs."""
    if len(clean_paths) != len(degraded_paths):
        raise ValueError(
            f"length mismatch: clean={len(clean_paths)} degraded={len(degraded_paths)}"
        )
    if not stoi_available():
        raise RuntimeError("stoi_score requires pystoi and soundfile.")
    import numpy as np
    import soundfile as sf
    from pystoi import stoi

    scores: list[float] = []
    for cp, dp in zip(clean_paths, degraded_paths, strict=True):
        c, sr_c = sf.read(str(cp), dtype="float32")
        d, sr_d = sf.read(str(dp), dtype="float32")
        if sr_c != sr_d:
            raise ValueError(f"sample rate mismatch: {sr_c} vs {sr_d}")
        n = min(len(c), len(d))
        scores.append(
            float(stoi(np.asarray(c[:n]), np.asarray(d[:n]), sr_c, extended=extended))
        )
    mean_val = sum(scores) / len(scores) if scores else 0.0
    return MetricResult(
        name="estoi" if extended else "stoi",
        value=mean_val,
        detail={"extended": extended, "n": len(scores)},
    )


def dnsmos_p835(
    audio_paths: list[str | Path],
    model_path: str | Path,
) -> MetricResult:
    """Non-intrusive DNSMOS P.835 (SIG, BAK, OVRL) via Microsoft ONNX model."""
    if not dnsmos_available():
        raise RuntimeError("dnsmos_p835 requires onnxruntime, soundfile, and librosa.")
    import librosa
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    target_len = int(9.01 * 16000)

    sigs, baks, ovrls = [], [], []
    for path in audio_paths:
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        if len(audio) < target_len:
            audio = np.tile(audio, int(np.ceil(target_len / max(1, len(audio)))))
        audio = audio[:target_len]
        in_shape = sess.get_inputs()[0].shape
        if len(in_shape) == 2 and in_shape[1] == target_len:
            feed = audio[None, :].astype(np.float32)
        else:
            stft = (
                np.abs(librosa.stft(audio, n_fft=320, hop_length=160, win_length=320))
                ** 2
            )
            feed = np.log10(np.maximum(stft, 1e-12)).T[None, :, :].astype(np.float32)
        sig, bak, ovrl = sess.run(None, {in_name: feed})[0][0]
        sigs.append(float(sig))
        baks.append(float(bak))
        ovrls.append(float(ovrl))
    n = len(ovrls)
    mean_ovrl = sum(ovrls) / n if n else 0.0
    return MetricResult(
        name="dnsmos_p835",
        value=mean_ovrl,
        detail={
            "sig": round(sum(sigs) / n, 4) if n else 0.0,
            "bak": round(sum(baks) / n, 4) if n else 0.0,
            "ovrl": round(mean_ovrl, 4),
            "n": n,
        },
    )


def utmos_score(audio_paths: list[str | Path]) -> MetricResult:
    """UTMOSv2/UTMOS22 predicted MOS via tarepan/SpeechMOS."""
    if not utmos_available():
        raise RuntimeError("utmos_score requires torch and torchaudio.")
    import soundfile as sf
    import torch

    predictor = torch.hub.load(
        "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
    )
    scores: list[float] = []
    with torch.no_grad():
        for path in audio_paths:
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            wav = torch.from_numpy(audio).unsqueeze(0)
            scores.append(float(predictor(wav, sr).item()))
    return MetricResult(
        name="utmos",
        value=sum(scores) / len(scores) if scores else 0.0,
        detail={"n": len(scores)},
    )


def nisqa_score(audio_paths: list[str | Path]) -> MetricResult:
    """NISQA predicted MOS (requires optional `nisqa` package)."""
    if not nisqa_available():
        raise RuntimeError(
            "nisqa_score requires optional `nisqa` (recommended on Kaggle GPU)."
        )
    import nisqa  # type: ignore[import-not-found]  # noqa: F401

    raise NotImplementedError("Use nisqa CLI or Kaggle script for batch NISQA scoring.")
