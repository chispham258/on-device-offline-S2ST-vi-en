"""Screen English ASR candidates on fleurs_en_vi_200 (N=200) offline."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(ROOT / ".venv-sherpa" / "lib" / "python3.11" / "site-packages"))

import numpy as np  # noqa: E402
import sherpa_onnx  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from onevoice.eval.metrics.error_rate import cer_normalized, wer_normalized  # noqa: E402

OUT_JSON = Path(__file__).parent / "exp_en_asr_screen.json"
REFS_PATH = ROOT / "corpora" / "fleurs_en_vi_200" / "refs.jsonl"
SR = 16000


def _load_refs() -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in REFS_PATH.read_text().splitlines() if x.strip()]
    out = []
    for r in rows:
        wav = (REFS_PATH.parent / r["audio_path"]).resolve()
        audio, sr = sf.read(str(wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        out.append({"utt_id": r["utt_id"], "text": r["src_text"], "audio": audio, "sr": sr})
    return out


def _summarize(name: str, refs: list[str], hyps: list[str], lats: list[float], durs: list[float], mb: float) -> dict[str, Any]:
    rtfs = [lat / max(1e-6, dur) for lat, dur in zip(lats, durs, strict=True)]
    res = {
        "name": name,
        "n": len(refs),
        "wer_norm": round(wer_normalized(hyps, refs).value, 4),
        "cer_norm": round(cer_normalized(hyps, refs).value, 4),
        "empty": sum(1 for h in hyps if not h.strip()),
        "lat_p50_ms": round(float(np.percentile(lats, 50)) * 1000, 1),
        "lat_p95_ms": round(float(np.percentile(lats, 95)) * 1000, 1),
        "rtf_p50": round(float(np.percentile(rtfs, 50)), 4),
        "model_mb": round(mb, 1),
    }
    print(json.dumps(res), flush=True)
    return res


def _run_offline_zipformer(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    repo = "k2-fsa/sherpa-onnx-zipformer-gigaspeech-2023-12-12"
    suf = ".int8.onnx" if variant == "int8" else ".onnx"
    enc = hf_hub_download(repo, f"encoder-epoch-30-avg-1{suf}")
    dec = hf_hub_download(repo, f"decoder-epoch-30-avg-1{suf}")
    joi = hf_hub_download(repo, f"joiner-epoch-30-avg-1{suf}")
    tok = hf_hub_download(repo, "tokens.txt")
    mb = sum(Path(p).stat().st_size for p in (enc, dec, joi)) / 1e6
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=enc,
        decoder=dec,
        joiner=joi,
        tokens=tok,
        num_threads=4,
        sample_rate=SR,
        feature_dim=80,
        decoding_method="greedy_search",
    )
    hyps, lats, durs = [], [], []
    for r in rows:
        t0 = time.perf_counter()
        s = rec.create_stream()
        s.accept_waveform(r["sr"], r["audio"])
        rec.decode_stream(s)
        lats.append(time.perf_counter() - t0)
        hyps.append(s.result.text.strip())
        durs.append(len(r["audio"]) / r["sr"])
    return _summarize(f"zipformer_en_offline_{variant}", [r["text"] for r in rows], hyps, lats, durs, mb)


def _run_streaming_zipformer(rows: list[dict[str, Any]], variant: str, method: str) -> dict[str, Any]:
    repo = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"
    suf = ".int8.onnx" if variant == "int8" else ".onnx"
    enc = hf_hub_download(repo, f"encoder-epoch-99-avg-1-chunk-16-left-128{suf}")
    dec = hf_hub_download(repo, f"decoder-epoch-99-avg-1-chunk-16-left-128{suf}")
    joi = hf_hub_download(repo, f"joiner-epoch-99-avg-1-chunk-16-left-128{suf}")
    tok = hf_hub_download(repo, "tokens.txt")
    mb = sum(Path(p).stat().st_size for p in (enc, dec, joi)) / 1e6
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=enc,
        decoder=dec,
        joiner=joi,
        tokens=tok,
        num_threads=4,
        sample_rate=SR,
        feature_dim=80,
        decoding_method=method,
        max_active_paths=4,
    )
    hyps, lats, durs = [], [], []
    step = 1600
    for r in rows:
        w = r["audio"]
        t0 = time.perf_counter()
        s = rec.create_stream()
        for i in range(0, len(w), step):
            s.accept_waveform(r["sr"], w[i : i + step])
            while rec.is_ready(s):
                rec.decode_stream(s)
        s.accept_waveform(r["sr"], np.zeros(int(0.3 * SR), dtype=np.float32))
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        lats.append(time.perf_counter() - t0)
        hyps.append(rec.get_result(s).strip())
        durs.append(len(w) / r["sr"])
    tag = "beam4" if method == "modified_beam_search" else "greedy"
    return _summarize(f"zipformer_en_stream_{variant}_{tag}", [r["text"] for r in rows], hyps, lats, durs, mb)


def _run_faster_whisper(rows: list[dict[str, Any]], model_size: str) -> dict[str, Any]:
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=4)
    hyps, lats, durs = [], [], []
    for r in rows:
        t0 = time.perf_counter()
        segs, _ = model.transcribe(r["audio"], language="en", beam_size=1, vad_filter=False)
        txt = " ".join(s.text for s in segs).strip()
        lats.append(time.perf_counter() - t0)
        hyps.append(txt)
        durs.append(len(r["audio"]) / r["sr"])
    mb = 75.0 if "base" in model_size else 244.0
    return _summarize(f"faster_whisper_{model_size}", [r["text"] for r in rows], hyps, lats, durs, mb)


def main() -> None:
    rows = _load_refs()
    results = [
        _run_offline_zipformer(rows, "fp32"),
        _run_offline_zipformer(rows, "int8"),
        _run_streaming_zipformer(rows, "int8", "modified_beam_search"),
        _run_streaming_zipformer(rows, "fp32", "modified_beam_search"),
        _run_faster_whisper(rows, "base.en"),
        _run_faster_whisper(rows, "small"),
    ]
    OUT_JSON.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
