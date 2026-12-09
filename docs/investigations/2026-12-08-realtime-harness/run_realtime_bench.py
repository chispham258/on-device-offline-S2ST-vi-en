"""Paired real-time (1.0x) benchmark: Version A vs Version B on screen22."""

from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(ROOT / ".venv-sherpa" / "lib" / "python3.11" / "site-packages"))

import onevoice.components.gipformer_asr  # noqa: E402, F401
import onevoice.components.language_router_tts  # noqa: E402, F401
import onevoice.components.piper_tts  # noqa: E402, F401
import onevoice.components.silero_vad  # noqa: E402, F401
import onevoice.components.t5_mt  # noqa: E402, F401
from onevoice.async_pipeline import read_run, run_benchmark_async  # noqa: E402
from onevoice.eval.metrics.error_rate import wer_normalized  # noqa: E402
from onevoice.eval.metrics.text import bleu, chrf  # noqa: E402
from onevoice.eval.metrics.timing import (  # noqa: E402
    first_audio_from_speech_start_ms,
    latency_summary,
    signed_end_to_speech_ms,
    signed_latency_summary,
    tail_latency_ms,
    tail_latency_summary,
)

REFS_PATH = ROOT / "corpora" / "fleurs_vi_en_200" / "refs_screen22.jsonl"
RUN_ROOT = ROOT / "runs" / "realtime_bench" / "screen22"
OUT_JSON = Path(__file__).parent / "exp_realtime_screen22.json"

CONFIGS = {
    "gipformer_offline": ROOT / "configs" / "full_vi_en_gipformer.yaml",
    "zipformer_streaming": ROOT / "configs" / "full_vi_en_zipformer_streaming.yaml",
}


def _bootstrap_median_ci(
    deltas: list[float], n_resamples: int = 2000, seed: int = 0
) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(deltas)
    meds = sorted(
        statistics.median(rng.choices(deltas, k=n)) for _ in range(n_resamples)
    )
    return {
        "median": round(statistics.median(deltas), 1),
        "ci95_low": round(meds[int(0.025 * n_resamples)], 1),
        "ci95_high": round(meds[int(0.975 * n_resamples)], 1),
    }


def main() -> None:
    refs = [json.loads(x) for x in REFS_PATH.read_text().splitlines() if x.strip()]
    refs_by_id = {r["utt_id"]: r for r in refs}

    summary: dict[str, Any] = {"versions": {}}
    records_by_ver: dict[str, dict[str, Any]] = {}

    for name, cfg in CONFIGS.items():
        out_dir = RUN_ROOT / name
        t0 = time.monotonic()
        asyncio.run(
            run_benchmark_async(
                cfg,
                REFS_PATH,
                out_dir,
                experiment=f"rt_screen22_{name}",
                resume=True,
                real_time=True,
            )
        )
        wall_s = round(time.monotonic() - t0, 1)
        recs = [r for r in read_run(out_dir / "run.jsonl") if r.status == "ok"]
        records_by_ver[name] = {r.utt_id: r for r in recs}

        srcs = [refs_by_id[r.utt_id]["src_text"] for r in recs]
        golds = [refs_by_id[r.utt_id]["ref_text"] for r in recs]
        hyps = [r.hyp_text for r in recs]
        asrs = [r.asr_text for r in recs]

        signed = signed_latency_summary(recs)
        tail = tail_latency_summary(recs)
        legacy = latency_summary(recs)
        from_start = [
            v for r in recs if (v := first_audio_from_speech_start_ms(r)) is not None
        ]
        summary["versions"][name] = {
            "n_ok": len(recs),
            "empty_mt": sum(1 for h in hyps if not h.strip()),
            "wer_norm": round(wer_normalized(asrs, srcs).value, 4),
            "bleu": round(bleu(hyps, golds, "en").value, 2),
            "chrf": round(chrf(hyps, golds).value, 2),
            "signed_e2s": {
                k: round(v, 1) if isinstance(v, float) else v
                for k, v in signed.detail.items()
            },
            "tail_latency": {
                k: round(v, 1) if isinstance(v, float) else v
                for k, v in tail.detail.items()
            },
            "first_audio_from_speech_start_p50_ms": round(
                statistics.median(from_start), 1
            )
            if from_start
            else None,
            "legacy_e2s_p50_ms": round(legacy.detail["p50"], 1),
            "wall_s": wall_s,
        }
        print(f"[{name}] {json.dumps(summary['versions'][name])}", flush=True)

    a_recs = records_by_ver["gipformer_offline"]
    b_recs = records_by_ver["zipformer_streaming"]
    paired_ids = sorted(set(a_recs) & set(b_recs))
    e2s_deltas = [
        signed_end_to_speech_ms(b_recs[u]) - signed_end_to_speech_ms(a_recs[u])
        for u in paired_ids
        if signed_end_to_speech_ms(a_recs[u]) is not None
        and signed_end_to_speech_ms(b_recs[u]) is not None
    ]
    tail_deltas = [
        tail_latency_ms(b_recs[u]) - tail_latency_ms(a_recs[u])
        for u in paired_ids
        if tail_latency_ms(a_recs[u]) is not None
        and tail_latency_ms(b_recs[u]) is not None
    ]

    p50_a = summary["versions"]["gipformer_offline"]["signed_e2s"]["p50"]
    p50_b = summary["versions"]["zipformer_streaming"]["signed_e2s"]["p50"]
    lead_ms = round(p50_a - p50_b, 1)
    summary["paired_b_minus_a"] = {
        "n_paired": len(paired_ids),
        "signed_e2s_ms": _bootstrap_median_ci(e2s_deltas),
        "tail_latency_ms": _bootstrap_median_ci(tail_deltas),
        "p50_lead_a_minus_b_ms": lead_ms,
        "gate_300ms_pass": lead_ms >= 300.0,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("PAIRED:", json.dumps(summary["paired_b_minus_a"]), flush=True)


if __name__ == "__main__":
    main()
