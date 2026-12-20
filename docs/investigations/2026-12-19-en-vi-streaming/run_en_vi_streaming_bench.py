"""Benchmark en -> vi streaming: Zipformer-EN (with AGC) & Faster-Whisper base.en."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
for sp in sorted((ROOT / ".venv-sherpa" / "lib").glob("python*/site-packages")):
    if str(sp) not in sys.path:
        sys.path.append(str(sp))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import onevoice.components.faster_whisper_asr  # noqa: E402, F401
import onevoice.components.faster_whisper_asr_streaming  # noqa: E402, F401
import onevoice.components.gipformer_asr  # noqa: E402, F401
import onevoice.components.language_router_tts  # noqa: E402, F401
import onevoice.components.piper_tts  # noqa: E402, F401
import onevoice.components.silero_vad  # noqa: E402, F401
import onevoice.components.t5_mt  # noqa: E402, F401
from onevoice.async_pipeline import build_async_components, run_utterance_async  # noqa: E402
from onevoice.components.gipformer_asr import GipformerASR  # noqa: E402
from onevoice.config import load_config  # noqa: E402
from onevoice.eval.manifest import read_refs  # noqa: E402
from onevoice.eval.metrics.error_rate import cer_normalized, wer_normalized  # noqa: E402
from onevoice.eval.metrics.text import bleu, chrf, chrfpp, ter, term_accuracy  # noqa: E402
from onevoice.eval.metrics.timing import (  # noqa: E402
    end_to_speech_ms,
    pipeline_rtf,
    signed_end_to_speech_ms,
    tail_latency_ms,
)
from onevoice.types import AudioChunk, SystemClock, TimingTrace  # noqa: E402

CORPUS_DIR = ROOT / "corpora" / "fleurs_en_vi_200"
REFS_PATH = CORPUS_DIR / "refs.jsonl"
OUT_JSON = Path(__file__).parent / "exp_en_vi_streaming.json"


def _load_json() -> dict[str, Any]:
    if OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {}


def _save_json(data: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _pct(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 2) if vals else None


def run_stage1_asr_agc() -> dict[str, Any]:
    refs = read_refs(REFS_PATH)
    asr = GipformerASR(
        model_name="csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        decoding_method="modified_beam_search",
        max_active_paths=4,
        num_threads=4,
        streaming=True,
        auto_gain=True,
        min_emit_words=1,
        encoder_file="encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        decoder_file="decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        joiner_file="joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    )
    hyps, lats, rtfs = [], [], []
    step = 1600
    for r in refs:
        wav, sr = sf.read(CORPUS_DIR / r.audio_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        asr.reset()
        t0 = time.perf_counter()
        parts: list[str] = []
        for i in range(0, len(wav), step):
            evs = asr.push(AudioChunk(pcm=wav[i : i + step], sample_rate=sr, t_start=i / sr))
            for ev in evs:
                if ev.text.strip():
                    parts.append(ev.text.strip())
        for ev in asr.flush():
            if ev.text.strip():
                parts.append(ev.text.strip())
        lat = time.perf_counter() - t0
        dur = len(wav) / sr
        lats.append(lat * 1000.0)
        rtfs.append(lat / max(1e-6, dur))
        hyps.append(" ".join(parts).strip())

    src_refs = [r.src_text for r in refs]
    return {
        "arm": "en_vi_zipformer_stream_int8_beam4_agc",
        "n": len(refs),
        "empty": sum(1 for h in hyps if not h),
        "wer_norm": round(wer_normalized(hyps, src_refs).value, 4),
        "cer_norm": round(cer_normalized(hyps, src_refs).value, 4),
        "lat_p50_ms": _pct(lats, 50),
        "lat_p95_ms": _pct(lats, 95),
        "rtf_p50": round(float(np.percentile(rtfs, 50)), 4),
    }


async def _run_e2e_arm(
    arm_name: str,
    config_rel: str,
    limit: int | None = None,
    real_time: bool = False,
) -> dict[str, Any]:
    cfg = load_config(ROOT / config_rel)
    refs = read_refs(REFS_PATH)
    if limit is not None:
        refs = refs[:limit]

    vad, components, _ = build_async_components(cfg)
    out_dir = Path(tempfile.mkdtemp(prefix=f"ov_{arm_name}_"))
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)

    records = []
    t_wall0 = time.perf_counter()
    for idx, ref in enumerate(refs, 1):
        trace = TimingTrace(SystemClock())
        trace.stamp("stream_start")
        with contextlib.redirect_stdout(io.StringIO()):
            rec = await run_utterance_async(
                ref, vad, components, trace, out_dir, CORPUS_DIR, real_time=real_time
            )
        records.append(rec)
        if idx % 50 == 0 or idx == len(refs):
            print(f"[{arm_name}] {idx}/{len(refs)} done", flush=True)
    wall_s = round(time.perf_counter() - t_wall0, 1)

    hyps_mt = [r.hyp_text for r in records]
    hyps_asr = [r.asr_text for r in records]
    ref_mt = [r.ref_text for r in refs]
    ref_asr = [r.src_text for r in refs]

    e2s = [v for r in records if (v := end_to_speech_ms(r)) is not None]
    rtfs = [v for r in records if (v := pipeline_rtf(r)) is not None]
    signed_e2s = [v for r in records if (v := signed_end_to_speech_ms(r)) is not None]
    tails = [v for r in records if (v := tail_latency_ms(r)) is not None]

    out: dict[str, Any] = {
        "arm": arm_name,
        "config": config_rel,
        "n": len(records),
        "n_ok": sum(1 for r in records if r.status == "ok"),
        "empty_asr": sum(1 for h in hyps_asr if not h.strip()),
        "empty_mt": sum(1 for h in hyps_mt if not h.strip()),
        "wer_norm": round(wer_normalized(hyps_asr, ref_asr).value, 4),
        "cer_norm": round(cer_normalized(hyps_asr, ref_asr).value, 4),
        "bleu": round(bleu(hyps_mt, ref_mt, tgt_lang="vi").value, 2),
        "chrf": round(chrf(hyps_mt, ref_mt).value, 2),
        "chrfpp": round(chrfpp(hyps_mt, ref_mt).value, 2),
        "ter": round(ter(hyps_mt, ref_mt).value, 2),
        "term_accuracy": round(term_accuracy(hyps_mt, ref_mt).value, 4),
        "e2s_p50_ms": _pct(e2s, 50),
        "e2s_p95_ms": _pct(e2s, 95),
        "pipeline_rtf_p50": round(float(np.percentile(rtfs, 50)), 4) if rtfs else None,
        "pipeline_rtf_p95": round(float(np.percentile(rtfs, 95)), 4) if rtfs else None,
        "wall_s": wall_s,
    }
    if real_time:
        before = sum(1 for x in signed_e2s if x < 0.0)
        out["signed_e2s_p50_ms"] = _pct(signed_e2s, 50)
        out["signed_e2s_p95_ms"] = _pct(signed_e2s, 95)
        out["before_speech_end_count"] = before
        out["before_speech_end_pct"] = round(100.0 * before / max(1, len(signed_e2s)), 1)
        out["tail_latency_p50_ms"] = _pct(tails, 50)
        out["tail_latency_p95_ms"] = _pct(tails, 95)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1", "2", "2b", "3", "all"), default="all")
    args = parser.parse_args()

    data = _load_json()
    if args.stage in ("1", "all"):
        print("=== Stage 1: ASR-only N=200 AGC ===", flush=True)
        data["stage1_asr_agc"] = run_stage1_asr_agc()
        _save_json(data)
        print(json.dumps(data["stage1_asr_agc"], indent=2), flush=True)

    if args.stage in ("2", "all"):
        print("=== Stage 2: Full-200 E2E Fast-Feed ===", flush=True)
        s2 = data.get("stage2_e2e_fast_feed", {})
        for arm, cfg in (
            ("en_vi_zipformer_streaming_agc", "configs/full_en_vi_zipformer_streaming.yaml"),
            ("en_vi_faster_whisper_base_en_streaming", "configs/full_en_vi_faster_whisper_streaming.yaml"),
        ):
            s2[arm] = asyncio.run(_run_e2e_arm(arm, cfg, limit=None, real_time=False))
            data["stage2_e2e_fast_feed"] = s2
            _save_json(data)
            print(json.dumps(s2[arm], indent=2), flush=True)

    if args.stage in ("2b", "all"):
        print("=== Stage 2b: Fast-Feed Latency (N=22) ===", flush=True)
        s2b = data.get("stage2b_fast_feed_latency_22", {})
        for arm, cfg in (
            ("en_vi_zipformer_streaming_agc", "configs/full_en_vi_zipformer_streaming.yaml"),
            ("en_vi_faster_whisper_base_en_streaming", "configs/full_en_vi_faster_whisper_streaming.yaml"),
        ):
            s2b[arm] = asyncio.run(_run_e2e_arm(arm, cfg, limit=22, real_time=False))
            data["stage2b_fast_feed_latency_22"] = s2b
            _save_json(data)
            print(json.dumps(s2b[arm], indent=2), flush=True)

    if args.stage in ("3", "all"):
        print("=== Stage 3: Real-Time 1.0x Paced (N=12) ===", flush=True)
        s3 = data.get("stage3_realtime_12", {})
        for arm, cfg in (
            ("en_vi_faster_whisper_base_en_offline", "configs/full_en_vi_faster_whisper.yaml"),
            ("en_vi_zipformer_streaming_agc", "configs/full_en_vi_zipformer_streaming.yaml"),
            ("en_vi_faster_whisper_base_en_streaming", "configs/full_en_vi_faster_whisper_streaming.yaml"),
        ):
            s3[arm] = asyncio.run(_run_e2e_arm(arm, cfg, limit=12, real_time=True))
            data["stage3_realtime_12"] = s3
            _save_json(data)
            print(json.dumps(s3[arm], indent=2), flush=True)


if __name__ == "__main__":
    main()
