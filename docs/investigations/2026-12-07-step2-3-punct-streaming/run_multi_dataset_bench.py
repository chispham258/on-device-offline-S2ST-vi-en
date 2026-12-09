"""Multi-dataset E2E benchmark & Group A/B evaluation for Gipformer-Offline vs Zipformer-Streaming."""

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

BENCH_ROOT = ROOT / "runs" / "multi_dataset_bench"
MANIFEST_DIR = BENCH_ROOT / "manifests"
OUT_JSON = Path(__file__).parent / "exp_multi_dataset_full.json"

VERSIONS = {
    "gipformer_offline": ROOT / "configs" / "full_vi_en_gipformer.yaml",
    "zipformer_streaming": ROOT / "configs" / "full_vi_en_zipformer_streaming.yaml",
}

SPEECH_DATASETS = (
    "fleurs_200",
    "fleurs50_snr10",
    "fleurs50_snr5",
    "fleurs50_snr0",
    "zalo_100",
    "vietmed_100",
)

HAS_EN_REF = {"fleurs_200", "fleurs50_clean", "fleurs50_snr10", "fleurs50_snr5", "fleurs50_snr0"}


def _manifest_path(ds: str) -> Path:
    if ds == "fleurs_200":
        return ROOT / "corpora" / "fleurs_vi_en_200" / "refs.jsonl"
    return MANIFEST_DIR / f"{ds}.jsonl"


def build_manifests() -> dict[str, int]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    fleurs_path = _manifest_path("fleurs_200")
    fleurs_rows = [json.loads(x) for x in fleurs_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    fleurs_by_id = {r["utt_id"]: r for r in fleurs_rows}
    counts["fleurs_200"] = len(fleurs_rows)

    mix_rows = [
        json.loads(x)
        for x in (ROOT / "runs" / "ood_eval" / "esc50_mix_100.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    fleurs_mix = [r for r in mix_rows if r["utt_id"].startswith("fleurs_")]

    for snr in (10, 5, 0):
        ds = f"fleurs50_snr{snr}"
        out_rows: list[str] = []
        for r in fleurs_mix:
            orig_id = r["utt_id"].removeprefix("fleurs_")
            ref = fleurs_by_id[orig_id]
            wav = (ROOT / "runs" / "ood_eval" / f"esc50_snr{snr}" / f"{r['utt_id']}.wav").resolve()
            if not wav.exists():
                raise FileNotFoundError(f"Missing audio: {wav}")
            out_rows.append(
                json.dumps(
                    {
                        "utt_id": orig_id,
                        "audio_path": str(wav),
                        "src_lang": "vi",
                        "tgt_lang": "en",
                        "src_text": ref["src_text"],
                        "ref_text": ref["ref_text"],
                        "speech_start_s": ref["speech_start_s"],
                        "speech_end_s": ref["speech_end_s"],
                    },
                    ensure_ascii=False,
                )
            )
        _manifest_path(ds).write_text("\n".join(out_rows) + "\n", encoding="utf-8")
        counts[ds] = len(out_rows)

    for ds in ("zalo_100", "vietmed_100"):
        src_manifest = ROOT / "runs" / "ood_eval" / ds / "manifest.jsonl"
        rows = [json.loads(x) for x in src_manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
        out_rows = []
        for r in rows:
            wav = (ROOT / r["wav"]).resolve()
            if not wav.exists():
                raise FileNotFoundError(f"Missing audio: {wav}")
            out_rows.append(
                json.dumps(
                    {
                        "utt_id": r["utt_id"],
                        "audio_path": str(wav),
                        "src_lang": "vi",
                        "tgt_lang": "en",
                        "src_text": r["text"],
                        "ref_text": "",
                        "speech_start_s": 0.0,
                        "speech_end_s": float(r.get("duration_s", 0.0)),
                    },
                    ensure_ascii=False,
                )
            )
        _manifest_path(ds).write_text("\n".join(out_rows) + "\n", encoding="utf-8")
        counts[ds] = len(out_rows)

    print("Manifests ready:", counts, flush=True)
    return counts


def _bridge_sherpa() -> None:
    sherpa_sp = str(ROOT / ".venv-sherpa" / "lib" / "python3.11" / "site-packages")
    if sherpa_sp not in sys.path:
        sys.path.append(sherpa_sp)


def run_pipeline_version(version: str, datasets: tuple[str, ...]) -> None:
    _bridge_sherpa()
    import onevoice.components.gipformer_asr  # noqa: F401
    import onevoice.components.language_router_tts  # noqa: F401
    import onevoice.components.piper_tts  # noqa: F401
    import onevoice.components.silero_vad  # noqa: F401
    import onevoice.components.t5_mt  # noqa: F401
    from onevoice.async_pipeline import run_benchmark_async

    cfg = VERSIONS[version]
    for ds in datasets:
        refs = _manifest_path(ds)
        out_dir = BENCH_ROOT / version / ds
        t0 = time.monotonic()
        res = asyncio.run(
            run_benchmark_async(cfg, refs, out_dir, experiment=f"{version}_{ds}", resume=True)
        )
        wall = round(time.monotonic() - t0, 1)
        m = res.table.metrics
        c = res.table.counts
        wer_v = round(m["wer_normalized"].value, 4) if "wer_normalized" in m else None
        bleu_v = round(m["bleu"].value, 2) if "bleu" in m else None
        e2s_p50 = m["end_to_speech_ms"].detail.get("p50") if "end_to_speech_ms" in m else None
        rtf_p50 = m["pipeline_rtf"].detail.get("p50") if "pipeline_rtf" in m else None
        print(
            f"[{version}][{ds}] n={c.get('scored')}/{c.get('total')} empty={c.get('empty_outputs')} "
            f"wer_n={wer_v} bleu={bleu_v} e2s_p50={e2s_p50} rtf_p50={rtf_p50} wall={wall}s",
            flush=True,
        )


def _score_one(
    ds: str,
    version: str,
    run_dir: Path,
    refs_list: list[dict[str, Any]],
    utt_filter: set[str] | None,
    dnsmos_model: Path,
) -> dict[str, Any]:
    import soundfile as sf

    from onevoice.eval.manifest import RunRecord
    from onevoice.eval.metrics.comet import comet
    from onevoice.eval.metrics.error_rate import cer_normalized, wer_normalized
    from onevoice.eval.metrics.speech_quality import dnsmos_p835, tts_asr_wer, utmos_score
    from onevoice.eval.metrics.text import bleu, chrf, chrfpp, ter, term_accuracy
    from onevoice.eval.metrics.timing import (
        latency_summary,
        pipeline_rtf_summary,
        streaming_cost_summary,
    )

    refs_by_id = {r["utt_id"]: r for r in refs_list if utt_filter is None or r["utt_id"] in utt_filter}
    all_recs = [
        RunRecord(**json.loads(x))
        for x in (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    if utt_filter is not None:
        all_recs = [r for r in all_recs if r.utt_id in utt_filter]

    ok_recs = [r for r in all_recs if r.status == "ok"]
    meta_path = run_dir / "metadata.json"
    wall_s = json.loads(meta_path.read_text(encoding="utf-8")).get("duration_seconds") if meta_path.exists() else None

    srcs = [refs_by_id[r.utt_id]["src_text"] for r in ok_recs]
    asr_hyps = [r.asr_text for r in ok_recs]
    hyps = [r.hyp_text for r in ok_recs]
    golds = [refs_by_id[r.utt_id]["ref_text"] for r in ok_recs]

    entry: dict[str, Any] = {
        "n_total": len(all_recs),
        "n_ok": len(ok_recs),
        "n_errored": len(all_recs) - len(ok_recs),
        "n_empty_asr": sum(1 for r in ok_recs if not r.asr_text.strip()),
        "n_empty_mt": sum(1 for r in ok_recs if not r.hyp_text.strip()),
        "wall_s": wall_s,
    }

    if ok_recs:
        entry["wer_norm"] = round(wer_normalized(asr_hyps, srcs).value, 4)
        entry["cer_norm"] = round(cer_normalized(asr_hyps, srcs).value, 4)
        e2s = latency_summary(ok_recs)
        prtf = pipeline_rtf_summary(ok_recs)
        scost = streaming_cost_summary(ok_recs)
        entry["e2s_p50_ms"] = round(e2s.detail.get("p50", 0.0), 1)
        entry["e2s_p95_ms"] = round(e2s.detail.get("p95", 0.0), 1)
        entry["pipeline_rtf_p50"] = round(prtf.detail.get("p50", 0.0), 4)
        entry["pipeline_rtf_p95"] = round(prtf.detail.get("p95", 0.0), 4)
        entry["streaming_cost_p50"] = round(scost.detail.get("p50", 0.0), 4)
    else:
        for k in ("wer_norm", "cer_norm", "e2s_p50_ms", "e2s_p95_ms", "pipeline_rtf_p50", "pipeline_rtf_p95", "streaming_cost_p50"):
            entry[k] = None

    if ds in HAS_EN_REF and ok_recs:
        ta = term_accuracy(hyps, golds)
        c_res = comet(srcs, hyps, golds)
        entry.update(
            {
                "bleu": round(bleu(hyps, golds, "en").value, 2),
                "chrf": round(chrf(hyps, golds).value, 2),
                "chrfpp": round(chrfpp(hyps, golds).value, 2),
                "ter": round(ter(hyps, golds).value, 2),
                "term_accuracy": round(ta.value, 4),
                "critical_error_rate": ta.detail["critical_error_rate"],
                "terms_matched": ta.detail["matched"],
                "terms_total": ta.detail["total"],
                "comet": round(c_res.value, 4),
            }
        )
    else:
        for k in ("bleu", "chrf", "chrfpp", "ter", "term_accuracy", "critical_error_rate", "terms_matched", "terms_total", "comet"):
            entry[k] = None

    valid_wavs: list[Path] = []
    wer_wavs: list[Path] = []
    wer_texts: list[str] = []
    for r in ok_recs:
        if not r.hyp_audio_path:
            continue
        p = run_dir / r.hyp_audio_path
        if not p.exists():
            continue
        try:
            if sf.info(str(p)).frames <= 0:
                continue
        except Exception:
            continue
        valid_wavs.append(p)
        if r.hyp_text.strip():
            wer_wavs.append(p)
            wer_texts.append(r.hyp_text)

    entry["n_wavs_scored"] = len(valid_wavs)
    entry["n_tts_wer_scored"] = len(wer_wavs)

    if valid_wavs:
        entry["utmos"] = round(utmos_score(valid_wavs).value, 4)
        entry["dnsmos_p835"] = dnsmos_p835(valid_wavs, dnsmos_model).detail
    else:
        entry["utmos"] = None
        entry["dnsmos_p835"] = None

    if wer_wavs:
        entry["tts_asr_wer"] = round(tts_asr_wer(wer_wavs, wer_texts, language="en", model_size="base.en").value, 4)
    else:
        entry["tts_asr_wer"] = None

    return entry


def _score_vad_noise() -> dict[str, Any]:
    import soundfile as sf

    from onevoice.components.silero_vad import SileroVAD
    from onevoice.eval.metrics.streaming import vad_false_trigger_rate
    from onevoice.types import AudioChunk

    noise_wavs = sorted((ROOT / "runs" / "ood_eval" / "esc50_noise").glob("*.wav"))
    vad_configs = {
        "gipformer_offline": {"min_silence_duration_ms": 450, "speech_pad_ms": 30},
        "zipformer_streaming": {"min_silence_duration_ms": 700, "speech_pad_ms": 150},
    }
    out: dict[str, Any] = {}
    for name, params in vad_configs.items():
        vad = SileroVAD(threshold=0.5, **params)
        triggers: list[bool] = []
        total_dur_s = 0.0
        for wpath in noise_wavs:
            audio, sr = sf.read(str(wpath), dtype="float32")
            total_dur_s += len(audio) / sr
            vad.reset()
            triggered = False
            step = 480  # 30 ms at 16 kHz
            for i in range(0, len(audio), step):
                chunk = AudioChunk(pcm=audio[i : i + step], sample_rate=sr, t_start=i / sr)
                if any(ev.kind == "speech_start" for ev in vad.push(chunk)):
                    triggered = True
            if any(ev.kind == "speech_start" for ev in vad.flush()):
                triggered = True
            triggers.append(triggered)
        res = vad_false_trigger_rate(triggers, total_dur_s)
        out[name] = {"value": round(res.value, 4), **res.detail}
    return out


def score_all(datasets: tuple[str, ...]) -> None:
    t0 = time.monotonic()
    dnsmos_model = ROOT / "models" / "dnsmos" / "sig_bak_ovr.onnx"
    results: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"datasets": {}, "esc50_noise_40": {}}
    )

    fleurs50_ids: set[str] | None = None
    snr10_manifest = _manifest_path("fleurs50_snr10")
    if snr10_manifest.exists():
        fleurs50_ids = {
            json.loads(x)["utt_id"] for x in snr10_manifest.read_text(encoding="utf-8").splitlines() if x.strip()
        }

    score_targets: list[tuple[str, str, set[str] | None]] = []
    for ds in datasets:
        score_targets.append((ds, ds, None))
        if ds == "fleurs_200" and fleurs50_ids is not None:
            score_targets.append(("fleurs50_clean", "fleurs_200", fleurs50_ids))

    for ds_label, ds_dir, utt_filter in score_targets:
        refs_list = [
            json.loads(x) for x in _manifest_path(ds_dir).read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        results["datasets"].setdefault(ds_label, {})
        for version in VERSIONS:
            run_dir = BENCH_ROOT / version / ds_dir
            if not (run_dir / "run.jsonl").exists():
                print(f"SKIP score [{ds_label}][{version}]: missing {run_dir / 'run.jsonl'}", flush=True)
                continue
            t_s = time.monotonic()
            entry = _score_one(ds_label, version, run_dir, refs_list, utt_filter, dnsmos_model)
            results["datasets"][ds_label][version] = entry
            OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"SCORED [{ds_label}][{version}] wer_n={entry['wer_norm']} bleu={entry['bleu']} "
                f"comet={entry['comet']} utmos={entry['utmos']} ({round(time.monotonic() - t_s, 1)}s)",
                flush=True,
            )

    results["esc50_noise_40"] = _score_vad_noise()
    results["score_wall_s"] = round(time.monotonic() - t0, 1)
    results["score_max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ALL SCORING DONE in {results['score_wall_s']}s, max_rss={results['score_max_rss_mb']} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("manifests", "offline", "streaming", "score", "all"), default="all")
    parser.add_argument("--datasets", default=",".join(SPEECH_DATASETS))
    args = parser.parse_args()
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())

    if args.stage in ("manifests", "all"):
        build_manifests()
    if args.stage in ("offline", "all"):
        run_pipeline_version("gipformer_offline", datasets)
    if args.stage in ("streaming", "all"):
        run_pipeline_version("zipformer_streaming", datasets)
    if args.stage in ("score", "all"):
        score_all(datasets)


if __name__ == "__main__":
    main()
