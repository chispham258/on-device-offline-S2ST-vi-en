"""Self-contained Kaggle GPU evaluation for OneVoiceDemo screen22 runs.

Computes Group A + Group B metrics:
  BLEU, chrF, chrF++, TER, Term-Accuracy/CER-Safety, COMET,
  TTS ASR-WER, UTMOS, DNSMOS P.835 (SIG/BAK/OVRL), BLASER 2.0 QE.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

OUT_PATH = Path("/kaggle/working/kaggle_screen22_metrics.json")


def _pip(*pkgs: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _save(data: dict) -> None:
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _extract_terms(texts: list[str]) -> list[list[str]]:
    pat = re.compile(r"\b(?:\d+(?:[.,]\d+)*|[A-Z][A-Za-z0-9-]{1,})\b")
    out = []
    for t in texts:
        terms = []
        for idx, tok in enumerate(t.split()):
            for m in pat.finditer(tok):
                val = m.group(0)
                if idx == 0 and not any(c.isdigit() for c in val) and val[1:].islower():
                    continue
                if val not in terms:
                    terms.append(val)
        out.append(terms)
    return out


def main() -> None:
    import numpy as np
    import torch

    print("env:", sys.version.split()[0], "torch:", torch.__version__, "numpy:", np.__version__, "cuda:", torch.cuda.is_available())
    _pip("sacrebleu", "jiwer", "faster-whisper", "onnxruntime")
    _pip("--no-deps", "unbabel-comet")
    _pip("--no-deps", "entmax")
    _pip("jsonargparse", "pytorch-lightning")
    print("numpy after pip:", np.__version__)

    import jiwer
    import librosa
    import onnxruntime as ort
    import sacrebleu
    import soundfile as sf
    import torchaudio

    # Auto-discover staged dataset under /kaggle/input
    refs_candidates = list(Path("/kaggle/input").rglob("refs_screen22.jsonl"))
    if not refs_candidates:
        raise FileNotFoundError("Could not find refs_screen22.jsonl under /kaggle/input")
    data_root = refs_candidates[0].parent
    refs = {
        r["utt_id"]: r
        for r in (json.loads(x) for x in refs_candidates[0].read_text().splitlines() if x.strip())
    }

    results: dict[str, object] = {"data_root": str(data_root), "runs": {}}
    _save(results)

    # Pre-load shared models
    comet_model = None
    try:
        from comet import download_model, load_from_checkpoint

        comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    except Exception as exc:
        results["comet_load_error"] = str(exc)

    fw_model = None
    try:
        from faster_whisper import WhisperModel

        fw_model = WhisperModel("base.en", device="cpu", compute_type="int8")
    except Exception as exc:
        results["faster_whisper_load_error"] = str(exc)

    utmos_model = None
    try:
        utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        if torch.cuda.is_available():
            utmos_model = utmos_model.cuda()
    except Exception as exc:
        results["utmos_load_error"] = str(exc)

    dnsmos_sess = None
    try:
        onnx_p = Path("/tmp/sig_bak_ovr.onnx")
        if not onnx_p.exists():
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
                str(onnx_p),
            )
        dnsmos_sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    except Exception as exc:
        results["dnsmos_load_error"] = str(exc)

    run_names = ("gipformer_offline", "zipformer_streaming")
    run_audio_pairs: dict[str, tuple[list[str], list[str]]] = {}

    for run_name in run_names:
        run_dir = data_root / run_name
        recs = [
            json.loads(x)
            for x in (run_dir / "run.jsonl").read_text().splitlines()
            if x.strip() and json.loads(x).get("status", "ok") == "ok"
        ]
        hyps = [r["hyp_text"] for r in recs]
        golds = [refs[r["utt_id"]]["ref_text"] for r in recs]
        srcs = [refs[r["utt_id"]]["src_text"] for r in recs]
        src_wavs = [str(data_root / "src_audio" / Path(refs[r["utt_id"]]["audio_path"]).name) for r in recs]
        hyp_wavs = [str(run_dir / r["hyp_audio_path"]) for r in recs]
        run_audio_pairs[run_name] = (src_wavs, hyp_wavs)

        # Group A text metrics
        terms = _extract_terms(golds)
        matched, total = 0, 0
        for h, ts in zip(hyps, terms):
            hl = h.lower()
            for t in ts:
                total += 1
                if t.lower() in hl:
                    matched += 1
        t_acc = matched / total if total else 1.0
        entry: dict[str, object] = {
            "n": len(recs),
            "bleu": round(sacrebleu.corpus_bleu(hyps, [golds]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [golds]).score, 2),
            "chrfpp": round(sacrebleu.corpus_chrf(hyps, [golds], word_order=2).score, 2),
            "ter": round(sacrebleu.corpus_ter(hyps, [golds]).score, 2),
            "term_accuracy": round(t_acc, 4),
            "critical_error_rate": round(1.0 - t_acc, 4),
        }

        if comet_model is not None:
            try:
                out = comet_model.predict(
                    [{"src": s, "mt": h, "ref": g} for s, h, g in zip(srcs, hyps, golds)],
                    batch_size=16,
                    gpus=1 if torch.cuda.is_available() else 0,
                    progress_bar=False,
                )
                entry["comet"] = round(float(out.system_score), 4)
            except Exception as exc:
                entry["comet_error"] = str(exc)

        if fw_model is not None:
            try:
                fw_hyps = []
                for wp in hyp_wavs:
                    segs, _ = fw_model.transcribe(wp, language="en", beam_size=1)
                    fw_hyps.append(" ".join(s.text.strip() for s in segs).strip())
                norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
                entry["tts_asr_wer"] = round(float(jiwer.wer(norm(hyps), norm(fw_hyps))), 4)
            except Exception as exc:
                entry["tts_asr_wer_error"] = str(exc)

        if utmos_model is not None:
            try:
                vals = []
                with torch.no_grad():
                    for wp in hyp_wavs:
                        audio, sr = sf.read(wp, dtype="float32")
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        wav = torch.from_numpy(audio).unsqueeze(0)
                        if sr != 16000:
                            wav = torchaudio.functional.resample(wav, sr, 16000)
                        if torch.cuda.is_available():
                            wav = wav.cuda()
                        vals.append(float(utmos_model(wav, 16000).item()))
                entry["utmos"] = round(sum(vals) / len(vals), 4)
            except Exception as exc:
                entry["utmos_error"] = str(exc)

        if dnsmos_sess is not None:
            try:
                in_name = dnsmos_sess.get_inputs()[0].name
                target_len = int(9.01 * 16000)
                sigs, baks, ovrls = [], [], []
                for wp in hyp_wavs:
                    audio, sr = sf.read(wp, dtype="float32")
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    if sr != 16000:
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                    if len(audio) < target_len:
                        audio = np.tile(audio, int(np.ceil(target_len / max(1, len(audio)))))
                    audio = audio[:target_len]
                    stft = np.abs(librosa.stft(audio, n_fft=320, hop_length=160, win_length=320)) ** 2
                    log_pow = np.log10(np.maximum(stft, 1e-12)).T[None, :, :].astype(np.float32)
                    sig, bak, ovrl = dnsmos_sess.run(None, {in_name: log_pow})[0][0]
                    sigs.append(float(sig))
                    baks.append(float(bak))
                    ovrls.append(float(ovrl))
                entry["dnsmos_p835"] = {
                    "sig": round(sum(sigs) / len(sigs), 4),
                    "bak": round(sum(baks) / len(baks), 4),
                    "ovrl": round(sum(ovrls) / len(ovrls), 4),
                }
            except Exception as exc:
                entry["dnsmos_error"] = str(exc)

        results["runs"][run_name] = entry
        _save(results)

    # Phase 2: BLASER 2.0 QE (install fairseq2 + sonar-space)
    try:
        _pip("fairseq2", "sonar-space")
        from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
        from sonar.models.blaser.loader import load_blaser_model

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        s2e_vie = SpeechToEmbeddingModelPipeline(encoder="sonar_speech_encoder_vie", device=dev)
        s2e_eng = SpeechToEmbeddingModelPipeline(encoder="sonar_speech_encoder_eng", device=dev)
        blaser_qe = load_blaser_model("blaser_2_0_qe").to(dev).eval()
        for run_name in run_names:
            src_wavs, hyp_wavs = run_audio_pairs[run_name]
            src_emb = s2e_vie.predict(src_wavs)
            hyp_emb = s2e_eng.predict(hyp_wavs)
            with torch.no_grad():
                scores = blaser_qe(src=src_emb, mt=hyp_emb).squeeze(-1)
            results["runs"][run_name]["blaser2_qe"] = round(float(scores.mean().item()), 4)
    except Exception as exc:
        results["blaser2_qe_error"] = str(exc)

    _save(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
