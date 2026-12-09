"""Step 3: Probe and benchmark Vietnamese streaming Zipformer RNN-T ONNX candidates."""

from __future__ import annotations

import json
import re
import tempfile
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import sentencepiece as spm
import sherpa_onnx
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

ROOT = Path(__file__).resolve().parents[3]
OOD = ROOT / "runs" / "ood_eval"
FLEURS_200 = ROOT / "corpora" / "fleurs_vi_en_200" / "refs.jsonl"
OUT_JSON = Path(__file__).parent / "exp_streaming_zipformer.json"
_PUNCT_RE = re.compile(r"[^\w\s]|_")
SR = 16000


def _norm(s: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", unicodedata.normalize("NFC", s).lower()).split())


def _wer(refs: list[str], hyps: list[str]) -> float:
    return round(float(jiwer.wer([_norm(r) for r in refs], [_norm(h) for h in hyps])), 4)


def _load_ds(name: str) -> list[dict]:
    if name == "fleurs_200":
        rows = [json.loads(x) for x in FLEURS_200.read_text().splitlines() if x.strip()]
        return [{"wav": str(FLEURS_200.parent / r["audio_path"]), "text": r["src_text"]} for r in rows]
    rows = [json.loads(x) for x in (OOD / name / "manifest.jsonl").read_text().splitlines() if x.strip()]
    return [{"wav": str(ROOT / r["wav"]), "text": r["text"]} for r in rows]


def main() -> None:
    api = HfApi()
    candidates = [
        "hynt/Zipformer-30M-RNNT-Streaming-6000h",
        "hynt/Zipformer-30M-RNNT-6000h",
        "csukuangfj/sherpa-onnx-zipformer-vi-2025-04-20",
        "hataphu/zipformer-k2-rnn-lm-vi",
    ]
    probe = {}
    for repo in candidates:
        try:
            files = [f for f in api.list_repo_files(repo) if f.endswith((".onnx", ".txt", ".model"))]
            probe[repo] = files
            print(repo, "->", files)
        except Exception as exc:
            probe[repo] = f"ERROR: {exc}"
            print(repo, "-> ERROR:", exc)

    results = {"probe": probe, "benchmarks": {}}

    # Test online streaming on hynt/Zipformer-30M-RNNT-Streaming-6000h if available
    repo = "hynt/Zipformer-30M-RNNT-Streaming-6000h"
    if isinstance(probe.get(repo), list) and probe[repo]:
        files = probe[repo]
        enc_f = next((f for f in files if "encoder" in f and f.endswith(".onnx")), None)
        dec_f = next((f for f in files if "decoder" in f and f.endswith(".onnx")), None)
        joi_f = next((f for f in files if "joiner" in f and f.endswith(".onnx")), None)
        if enc_f and dec_f and joi_f:
            enc = hf_hub_download(repo, enc_f)
            dec = hf_hub_download(repo, dec_f)
            joi = hf_hub_download(repo, joi_f)
            try:
                tok = hf_hub_download(repo, "tokens.txt")
            except EntryNotFoundError:
                sp = spm.SentencePieceProcessor(model_file=hf_hub_download(repo, "bpe.model"))
                tp = Path(tempfile.mkdtemp(prefix="szip-")) / "tokens.txt"
                tp.write_text("".join(f"{sp.id_to_piece(i)} {i}\n" for i in range(sp.get_piece_size())), encoding="utf-8")
                tok = str(tp)

            rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=enc, decoder=dec, joiner=joi, tokens=tok,
                num_threads=4, sample_rate=SR, feature_dim=80, decoding_method="greedy_search",
            )
            mb = round((Path(enc).stat().st_size + Path(dec).stat().st_size + Path(joi).stat().st_size) / 1e6, 1)
            bench = {"model_mb": mb}
            for ds_name in ("fleurs_200", "zalo_100", "vietmed_100"):
                rows = _load_ds(ds_name)
                hyps, rtfs, partials_n, fp_s = [], [], [], []
                for r in rows:
                    w, _ = sf.read(r["wav"], dtype="float32")
                    t0 = time.perf_counter()
                    s = rec.create_stream()
                    n_p = 0
                    first_t = None
                    step = 1600  # 100 ms chunks
                    for i in range(0, len(w), step):
                        s.accept_waveform(SR, w[i : i + step])
                        while rec.is_ready(s):
                            rec.decode_stream(s)
                        txt = rec.get_result(s).strip()
                        if txt:
                            n_p += 1
                            if first_t is None:
                                first_t = (i + step) / SR
                    s.accept_waveform(SR, np.zeros(int(0.3 * SR), dtype=np.float32))
                    s.input_finished()
                    while rec.is_ready(s):
                        rec.decode_stream(s)
                    rtfs.append((time.perf_counter() - t0) / (len(w) / SR))
                    hyps.append(rec.get_result(s).lower().strip())
                    partials_n.append(n_p)
                    if first_t is not None:
                        fp_s.append(first_t)
                bench[ds_name] = {
                    "n": len(rows),
                    "wer_norm": _wer([r["text"] for r in rows], hyps),
                    "rtf_p50": round(float(np.percentile(rtfs, 50)), 4),
                    "avg_partials": round(float(np.mean(partials_n)), 1),
                    "first_partial_audio_s_p50": round(float(np.percentile(fp_s, 50)), 2) if fp_s else None,
                    "empty": sum(1 for h in hyps if not h),
                }
            results["benchmarks"][repo] = bench
            print("BENCH", repo, json.dumps(bench))

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
