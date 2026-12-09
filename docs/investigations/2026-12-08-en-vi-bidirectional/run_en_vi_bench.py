"""Smoke, Full-200 E2E, and Group A/B evaluation for en -> vi configs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

CONFIGS = {
    "en_vi_gipformer_int8": ROOT / "configs" / "full_en_vi_gipformer.yaml",
    "en_vi_faster_whisper_base": ROOT / "configs" / "full_en_vi_faster_whisper.yaml",
}

REFS_SMOKE = ROOT / "corpora" / "fleurs_en_vi_200" / "refs_test5.jsonl"
REFS_FULL = ROOT / "corpora" / "fleurs_en_vi_200" / "refs.jsonl"
RUN_ROOT = ROOT / "runs" / "en_vi_bench"
OUT_JSON = Path(__file__).parent / "exp_en_vi_full200.json"


def _bridge_sherpa() -> None:
    sp = str(ROOT / ".venv-sherpa" / "lib" / "python3.11" / "site-packages")
    if sp not in sys.path:
        sys.path.append(sp)


def _run_e2e(refs_path: Path, sub_dir: str) -> None:
    _bridge_sherpa()
    import onevoice.components.faster_whisper_asr  # noqa: F401
    import onevoice.components.gipformer_asr  # noqa: F401
    import onevoice.components.language_router_tts  # noqa: F401
    import onevoice.components.piper_tts  # noqa: F401
    import onevoice.components.silero_vad  # noqa: F401
    import onevoice.components.t5_mt  # noqa: F401
    from onevoice.async_pipeline import run_benchmark_async

    for name, cfg in CONFIGS.items():
        out_dir = RUN_ROOT / sub_dir / name
        t0 = time.monotonic()
        res = asyncio.run(
            run_benchmark_async(
                cfg, refs_path, out_dir, experiment=f"{sub_dir}_{name}", resume=True
            )
        )
        wall = round(time.monotonic() - t0, 1)
        m = res.table.metrics
        c = res.table.counts
        wer_v = round(m["wer_normalized"].value, 4) if "wer_normalized" in m else None
        bleu_v = round(m["bleu"].value, 2) if "bleu" in m else None
        e2s_p50 = (
            m["end_to_speech_ms"].detail.get("p50")
            if "end_to_speech_ms" in m
            else None
        )
        rtf_p50 = m["pipeline_rtf"].detail.get("p50") if "pipeline_rtf" in m else None
        print(
            f"[{sub_dir}][{name}] ok={c.get('scored')}/{c.get('total')} "
            f"empty={c.get('empty_outputs')} wer_n={wer_v} bleu={bleu_v} "
            f"e2s_p50={e2s_p50} rtf_p50={rtf_p50} wall={wall}s",
            flush=True,
        )
        if sub_dir == "smoke":
            for line in (out_dir / "run.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                print(
                    f"  utt={r['utt_id']} asr={r['asr_text']!r}"
                    f" -> hyp={r['hyp_text']!r}",
                    flush=True,
                )
                assert r["status"] == "ok", f"Error on {r['utt_id']}: {r.get('error')}"
                assert r["hyp_text"].strip(), f"Empty hyp on {r['utt_id']}"
                assert not r["hyp_text"].startswith(("vi:", "en:")), (
                    f"Tag leak on {r['utt_id']}: {r['hyp_text']}"
                )


def _vi_tts_roundtrip_wer(wavs: list[Path], expected_texts: list[str]) -> float:
    _bridge_sherpa()
    import librosa
    import sherpa_onnx
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    from onevoice.eval.metrics.error_rate import wer_normalized

    repo = "g-group-ai-lab/gipformer1.5-68M-rnnt"
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=hf_hub_download(repo, "encoder.onnx"),
        decoder=hf_hub_download(repo, "decoder.onnx"),
        joiner=hf_hub_download(repo, "joiner.onnx"),
        tokens=hf_hub_download(repo, "tokens.txt"),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )
    hyps = []
    for p in wavs:
        audio, sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        s = rec.create_stream()
        s.accept_waveform(16000, audio)
        rec.decode_stream(s)
        hyps.append(s.result.text.strip())
    return round(wer_normalized(hyps, expected_texts).value, 4)


def score_full200() -> None:
    import soundfile as sf

    from onevoice.eval.manifest import RunRecord
    from onevoice.eval.metrics.comet import comet
    from onevoice.eval.metrics.error_rate import cer_normalized, wer_normalized
    from onevoice.eval.metrics.speech_quality import dnsmos_p835, utmos_score
    from onevoice.eval.metrics.text import bleu, chrf, chrfpp, ter, term_accuracy
    from onevoice.eval.metrics.timing import (
        latency_summary,
        pipeline_rtf_summary,
        streaming_cost_summary,
    )

    t0 = time.monotonic()
    refs_list = [json.loads(x) for x in REFS_FULL.read_text().splitlines() if x.strip()]
    refs_by_id = {r["utt_id"]: r for r in refs_list}
    dnsmos_model = ROOT / "models" / "dnsmos" / "sig_bak_ovr.onnx"
    results: dict[str, Any] = {"runs": {}}

    for name in CONFIGS:
        run_dir = RUN_ROOT / "full200" / name
        all_recs = [
            RunRecord(**json.loads(x))
            for x in (run_dir / "run.jsonl").read_text().splitlines()
            if x.strip()
        ]
        ok_recs = [r for r in all_recs if r.status == "ok"]
        meta = json.loads((run_dir / "metadata.json").read_text())

        srcs = [refs_by_id[r.utt_id]["src_text"] for r in ok_recs]
        asr_hyps = [r.asr_text for r in ok_recs]
        hyps = [r.hyp_text for r in ok_recs]
        golds = [refs_by_id[r.utt_id]["ref_text"] for r in ok_recs]

        e2s = latency_summary(ok_recs)
        prtf = pipeline_rtf_summary(ok_recs)
        scost = streaming_cost_summary(ok_recs)
        ta = term_accuracy(hyps, golds)
        c_res = comet(srcs, hyps, golds)

        valid_wavs, wer_wavs, wer_texts = [], [], []
        for r in ok_recs:
            p = run_dir / r.hyp_audio_path
            if p.exists() and sf.info(str(p)).frames > 0:
                valid_wavs.append(p)
                if r.hyp_text.strip():
                    wer_wavs.append(p)
                    wer_texts.append(r.hyp_text)

        entry = {
            "n_total": len(all_recs),
            "n_ok": len(ok_recs),
            "n_empty_asr": sum(1 for r in ok_recs if not r.asr_text.strip()),
            "n_empty_mt": sum(1 for r in ok_recs if not r.hyp_text.strip()),
            "wall_s": meta.get("duration_seconds"),
            "wer_norm": round(wer_normalized(asr_hyps, srcs).value, 4),
            "cer_norm": round(cer_normalized(asr_hyps, srcs).value, 4),
            "bleu": round(bleu(hyps, golds, "vi").value, 2),
            "chrf": round(chrf(hyps, golds).value, 2),
            "chrfpp": round(chrfpp(hyps, golds).value, 2),
            "ter": round(ter(hyps, golds).value, 2),
            "term_accuracy": round(ta.value, 4),
            "critical_error_rate": ta.detail["critical_error_rate"],
            "comet": round(c_res.value, 4),
            "tts_vi_asr_wer": _vi_tts_roundtrip_wer(wer_wavs, wer_texts),
            "utmos": round(utmos_score(valid_wavs).value, 4),
            "dnsmos_p835": dnsmos_p835(valid_wavs, dnsmos_model).detail,
            "e2s_p50_ms": round(e2s.detail.get("p50", 0.0), 1),
            "e2s_p95_ms": round(e2s.detail.get("p95", 0.0), 1),
            "pipeline_rtf_p50": round(prtf.detail.get("p50", 0.0), 4),
            "pipeline_rtf_p95": round(prtf.detail.get("p95", 0.0), 4),
            "streaming_cost_p50": round(scost.detail.get("p50", 0.0), 4),
        }
        results["runs"][name] = entry
        print(f"SCORED [{name}]:", json.dumps(entry), flush=True)

    results["score_wall_s"] = round(time.monotonic() - t0, 1)
    results["score_max_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1
    )
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("smoke", "run", "score", "all"), default="all"
    )
    args = parser.parse_args()
    if args.stage in ("smoke", "all"):
        _run_e2e(REFS_SMOKE, "smoke")
    if args.stage in ("run", "all"):
        _run_e2e(REFS_FULL, "full200")
    if args.stage in ("score", "all"):
        score_full200()


if __name__ == "__main__":
    main()
