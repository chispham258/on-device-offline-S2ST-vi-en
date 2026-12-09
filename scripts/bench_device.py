#!/usr/bin/env python3
"""On-device D80 latency run: verify models, run offline, record device state.

    .venv/bin/python -m scripts.bench_device \\
        --refs corpora/fleurs_vi_en_200/refs_1utt.jsonl --out runs/device/pi5_1utt
    .venv/bin/python -m scripts.bench_device --out runs/device/pi5_full200

Same `run_benchmark_async` path as the D80 reference run, so hypotheses must
match it and only latency may differ. `device_run.json` records the device
before and after: a non-zero throttle flag marks the latency invalid.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from pathlib import Path

# Before any model import: a flaky network must not re-download mid-run.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Registry entries are created by importing component modules.
import onevoice.components.faster_whisper_asr_streaming  # noqa: E402, F401
import onevoice.components.gipformer_asr  # noqa: E402, F401
import onevoice.components.language_router_tts  # noqa: E402, F401
import onevoice.components.piper_tts  # noqa: E402, F401
import onevoice.components.silero_vad  # noqa: E402, F401
import onevoice.components.t5_mt  # noqa: E402, F401
from onevoice.async_pipeline import run_benchmark_async  # noqa: E402
from onevoice.device import device_info, throttle_problem  # noqa: E402
from scripts.model_lock import LOCK, verify  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/full_vi_en_gipformer.yaml")
    parser.add_argument("--refs", default="corpora/fleurs_vi_en_200/refs.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--real-time", action="store_true")
    args = parser.parse_args()

    if not args.skip_verify:
        errors = verify(json.loads(LOCK.read_text())["files"], Path("."))
        if errors:
            print("\n".join(f"FAIL {e}" for e in errors), file=sys.stderr)
            return 1

    before = device_info()
    t0 = time.monotonic()
    result = asyncio.run(
        run_benchmark_async(
            args.config,
            args.refs,
            args.out,
            experiment=Path(args.out).name,
            real_time=args.real_time,
        )
    )
    wall_s = time.monotonic() - t0
    after = device_info()

    throttled = throttle_problem(before["throttled"]) or throttle_problem(
        after["throttled"]
    )
    summary = {
        "before": before,
        "after": after,
        # Linux reports ru_maxrss in KiB (macOS in bytes).
        "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        // (1024 if sys.platform == "darwin" else 1),
        "wall_s": round(wall_s, 1),
        "throttle_warning": throttled,
    }
    Path(args.out, "device_run.json").write_text(json.dumps(summary, indent=1) + "\n")

    for name in ("end_to_speech_ms", "pipeline_rtf", "bleu"):
        metric = result.table.metrics.get(name)
        if metric is not None:
            d = metric.detail
            print(f"{name}: {metric.value:.4g} p50={d.get('p50')} p95={d.get('p95')}")
    if args.real_time:
        from onevoice.eval.manifest import read_run
        from onevoice.eval.metrics.timing import (
            signed_latency_summary,
            tail_latency_summary,
        )

        recs = [r for r in read_run(result.manifest_path) if r.status == "ok"]
        for metric in (signed_latency_summary(recs), tail_latency_summary(recs)):
            d = metric.detail
            print(
                f"{metric.name}: {metric.value:.4g} "
                f"p50={d.get('p50')} p95={d.get('p95')}"
            )
    print(f"max_rss_kb={summary['max_rss_kb']} wall_s={summary['wall_s']}")
    print(f"temp {before['soc_temp_c']} -> {after['soc_temp_c']} C")
    if throttled:
        print(
            f"WARNING throttled {before['throttled']} -> {after['throttled']}: "
            "latency invalid (power or cooling)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
