"""Run Group A + Group B metrics on MacBook M1 (offline) for screen22 runs."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from onevoice.eval.metrics.comet import comet  # noqa: E402
from onevoice.eval.metrics.speech_quality import (  # noqa: E402
    dnsmos_p835,
    tts_asr_wer,
    utmos_score,
)
from onevoice.eval.metrics.text import (  # noqa: E402
    bleu,
    chrf,
    chrfpp,
    ter,
    term_accuracy,
)


def main() -> None:
    t0 = time.monotonic()
    refs_path = ROOT / "corpora/fleurs_vi_en_200/refs_screen22.jsonl"
    refs = {
        r["utt_id"]: r
        for r in (json.loads(x) for x in refs_path.read_text().splitlines() if x.strip())
    }
    dnsmos_model = ROOT / "models/dnsmos/sig_bak_ovr.onnx"

    runs = {
        "gipformer_offline": ROOT / "runs/device/mac_screen22_gipformer",
        "zipformer_streaming": ROOT / "runs/device/mac_screen22_c1_chunk16_beam4",
    }

    results: dict[str, object] = {"runs": {}}
    for name, run_dir in runs.items():
        recs = [
            json.loads(x)
            for x in (run_dir / "run.jsonl").read_text().splitlines()
            if x.strip() and json.loads(x).get("status", "ok") == "ok"
        ]
        srcs = [refs[r["utt_id"]]["src_text"] for r in recs]
        hyps = [r["hyp_text"] for r in recs]
        golds = [refs[r["utt_id"]]["ref_text"] for r in recs]
        wavs = [run_dir / r["hyp_audio_path"] for r in recs]

        ta = term_accuracy(hyps, golds)
        c_res = comet(srcs, hyps, golds)
        fw_res = tts_asr_wer(wavs, hyps, language="en", model_size="base.en")
        ut_res = utmos_score(wavs)
        dn_res = dnsmos_p835(wavs, dnsmos_model)

        results["runs"][name] = {
            "n": len(recs),
            "bleu": round(bleu(hyps, golds, "en").value, 2),
            "chrf": round(chrf(hyps, golds).value, 2),
            "chrfpp": round(chrfpp(hyps, golds).value, 2),
            "ter": round(ter(hyps, golds).value, 2),
            "term_accuracy": round(ta.value, 4),
            "critical_error_rate": ta.detail["critical_error_rate"],
            "comet": round(c_res.value, 4),
            "tts_asr_wer": round(fw_res.value, 4),
            "utmos": round(ut_res.value, 4),
            "dnsmos_p835": dn_res.detail,
        }

    results["wall_s"] = round(time.monotonic() - t0, 1)
    results["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)

    out_path = Path(__file__).parent / "exp_group_b_mac_screen22.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
