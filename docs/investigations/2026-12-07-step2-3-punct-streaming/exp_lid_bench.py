"""Benchmark Language ID (LID) latency & accuracy for bidirectional vi <-> en."""

from __future__ import annotations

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

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from onevoice.components.silero_vad import SileroVAD  # noqa: E402
from onevoice.types import AudioChunk  # noqa: E402

OUT_JSON = Path(__file__).parent / "exp_lid_bench.json"
SR = 16000


def _load_manifest(path: Path, lang: str, base_dir: Path | None) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    out = []
    for r in rows:
        ap = Path(r["audio_path"])
        if not ap.is_absolute() and base_dir is not None:
            ap = (base_dir / ap).resolve()
        out.append({"utt_id": r["utt_id"], "wav": str(ap), "lang": lang})
    return out


def _load_all_datasets() -> tuple[dict[str, list[dict]], dict[str, int]]:
    specs = [
        (
            "fleurs_vi_200",
            ROOT / "corpora/fleurs_vi_en_200/refs.jsonl",
            "vi",
            ROOT / "corpora/fleurs_vi_en_200",
        ),
        (
            "fleurs_en_200",
            ROOT / "corpora/fleurs_en_vi_200/refs.jsonl",
            "en",
            ROOT / "corpora/fleurs_en_vi_200",
        ),
        (
            "zalo_100",
            ROOT / "runs/multi_dataset_bench/manifests/zalo_100.jsonl",
            "vi",
            None,
        ),
        (
            "fleurs50_snr5",
            ROOT / "runs/multi_dataset_bench/manifests/fleurs50_snr5.jsonl",
            "vi",
            None,
        ),
        (
            "fleurs50_snr0",
            ROOT / "runs/multi_dataset_bench/manifests/fleurs50_snr0.jsonl",
            "vi",
            None,
        ),
    ]
    vad = SileroVAD(threshold=0.5, min_silence_duration_ms=450, speech_pad_ms=30)
    data: dict[str, list[dict]] = {}
    fallbacks: dict[str, int] = {}

    for name, path, lang, bdir in specs:
        items = _load_manifest(path, lang, bdir)
        fb = 0
        for item in items:
            audio, sr = sf.read(item["wav"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            vad.reset()
            start_s: float | None = None
            step = 480
            for i in range(0, len(audio), step):
                chunk = AudioChunk(
                    pcm=audio[i : i + step], sample_rate=sr, t_start=i / sr
                )
                evs = vad.push(chunk)
                if start_s is None:
                    for ev in evs:
                        if ev.kind == "speech_start":
                            start_s = ev.t_audio
                            break
                if start_s is not None:
                    break
            if start_s is None:
                fb += 1
                start_sample = 0
            else:
                start_sample = max(0, min(len(audio) - 1, int(start_s * sr)))
            speech = audio[start_sample:]
            if len(speech) == 0:
                speech = audio
            item["speech"] = speech
            item["speech_dur_s"] = len(speech) / sr
            item["leading_silence_s"] = start_sample / sr
        data[name] = items
        fallbacks[name] = fb
    return data, fallbacks


def _bench_threads(sample_clips: list[dict]) -> list[dict[str, Any]]:
    rows = []
    win = int(1.5 * SR)
    for model_size in ("tiny", "base"):
        for threads in (1, 2, 4):
            t_load = time.perf_counter()
            model = WhisperModel(
                model_size, device="cpu", compute_type="int8", cpu_threads=threads
            )
            load_s = round(time.perf_counter() - t_load, 2)
            for c in sample_clips[:5]:
                model.detect_language(c["speech"][:win])
            lats = []
            for c in sample_clips[5:35]:
                t0 = time.perf_counter()
                model.detect_language(c["speech"][:win])
                lats.append((time.perf_counter() - t0) * 1000.0)
            rows.append(
                {
                    "model": model_size,
                    "cpu_threads": threads,
                    "load_s": load_s,
                    "lat_p50_ms": round(float(np.percentile(lats, 50)), 1),
                    "lat_p95_ms": round(float(np.percentile(lats, 95)), 1),
                    "lat_mean_ms": round(float(np.mean(lats)), 1),
                }
            )
    return rows


def _agg_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    lats = [r["lat_ms"] for r in records]
    resids = [r["resid_ms"] for r in records]
    return {
        "n": n,
        "acc_open99": round(sum(r["ok_open"] for r in records) / n, 4),
        "acc_binary_vi_en": round(sum(r["ok_bin"] for r in records) / n, 4),
        "lat_p50_ms": round(float(np.percentile(lats, 50)), 1),
        "lat_p95_ms": round(float(np.percentile(lats, 95)), 1),
        "lat_mean_ms": round(float(np.mean(lats)), 1),
        "early_parallel_e2s_p50_ms": round(float(np.percentile(resids, 50)), 1),
        "early_parallel_e2s_p95_ms": round(float(np.percentile(resids, 95)), 1),
        "pct_zero_e2s_overhead": round(sum(1 for x in resids if x == 0.0) / n, 4),
    }


def _bench_windows(data: dict[str, list[dict]]) -> dict[str, Any]:
    configs = [
        ("tiny", (0.5, 1.0, 1.5, 2.0, 3.0)),
        ("base", (1.0, 1.5, 2.0)),
    ]
    out: dict[str, Any] = {}
    for model_size, windows in configs:
        model = WhisperModel(
            model_size, device="cpu", compute_type="int8", cpu_threads=4
        )
        # Warmup
        model.detect_language(data["fleurs_vi_200"][0]["speech"][:SR])
        out[model_size] = {}
        for win_s in windows:
            win_n = int(win_s * SR)
            ds_res: dict[str, Any] = {}
            vi_recs: list[dict[str, Any]] = []
            en_recs: list[dict[str, Any]] = []
            for ds_name, items in data.items():
                recs = []
                for it in items:
                    seg = it["speech"][:win_n]
                    t0 = time.perf_counter()
                    lang, _prob, all_probs = model.detect_language(seg)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    pmap = dict(all_probs)
                    bpred = "vi" if pmap.get("vi", 0.0) >= pmap.get("en", 0.0) else "en"
                    resid = max(
                        0.0, (win_s + lat_ms / 1000.0 - it["speech_dur_s"]) * 1000.0
                    )
                    recs.append(
                        {
                            "ok_open": int(lang == it["lang"]),
                            "ok_bin": int(bpred == it["lang"]),
                            "lat_ms": lat_ms,
                            "resid_ms": resid,
                        }
                    )
                ds_res[ds_name] = _agg_metrics(recs)
                if ds_name == "fleurs_vi_200":
                    vi_recs = recs
                elif ds_name == "fleurs_en_200":
                    en_recs = recs

            both = vi_recs + en_recs
            bal = _agg_metrics(both)
            bal["vi_recall_bin"] = round(
                sum(r["ok_bin"] for r in vi_recs) / len(vi_recs), 4
            )
            bal["en_recall_bin"] = round(
                sum(r["ok_bin"] for r in en_recs) / len(en_recs), 4
            )
            bal["vi_as_en"] = sum(1 - r["ok_bin"] for r in vi_recs)
            bal["en_as_vi"] = sum(1 - r["ok_bin"] for r in en_recs)
            ds_res["fleurs_400_balanced"] = bal
            out[model_size][str(win_s)] = ds_res
            print(
                f"[{model_size} T={win_s}s] fleurs400 bin={bal['acc_binary_vi_en']} "
                f"open={bal['acc_open99']} lat_p50={bal['lat_p50_ms']}ms "
                f"e2s_p50={bal['early_parallel_e2s_p50_ms']}ms",
                flush=True,
            )
    return out


def main() -> None:
    t0 = time.monotonic()
    data, fallbacks = _load_all_datasets()
    print("Loaded datasets, VAD fallbacks:", fallbacks, flush=True)
    threads_res = _bench_threads(data["fleurs_vi_200"])
    print("Thread sweep:", json.dumps(threads_res), flush=True)
    windows_res = _bench_windows(data)
    res = {
        "vad_fallbacks": fallbacks,
        "thread_sweep": threads_res,
        "window_sweep": windows_res,
        "wall_s": round(time.monotonic() - t0, 1),
        "max_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {res['wall_s']}s, max_rss={res['max_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
