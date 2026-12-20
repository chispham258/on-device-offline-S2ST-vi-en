# OneVoice — Offline On-Device Speech-to-Speech Translation (`vi ↔ en`)

**Language:** **English** | [Tiếng Việt](README.vi.md)

**OneVoice** is a 100% offline, CPU-first **Speech-to-Speech Translation (S2ST)** system for bidirectional **Vietnamese ↔ English** (`vi ↔ en`), designed for edge hardware such as **Raspberry Pi 5 (16 GB)**, **Apple M1**, and **NVIDIA Jetson Orin**.

It provides two production modes under a single streaming interface:
- **Offline Mode (Default — Highest Accuracy):** `Gipformer1.5-68M` (`vi → en`) / `Faster-Whisper base.en` or `Zipformer INT8` (`en → vi`) + `EnViT5 CT2 int8` + `Piper TTS`.
- **Streaming Mode (Low Latency — Speaks Before Speaker Finishes):** `Zipformer-30M` (`vi → en`) / `Zipformer-EN + Causal AGC` (`en → vi`) + `EnViT5 CT2 int8` with **Local Agreement-2 (LA-2)** + `Piper TTS`.

---

## 1. System Architecture

![OneVoice System Architecture](assets/architecture.svg)

All components implement a unified streaming contract (`push()` / `flush()` / `reset()`) driven by [`src/onevoice/async_pipeline.py`](src/onevoice/async_pipeline.py), while [`src/onevoice/eval/`](src/onevoice/eval/) is strictly decoupled from model code so metrics can be recomputed without re-running inference.

| Stage | Offline Mode (Default) | Streaming Mode (Low Latency) |
|---|---|---|
| **VAD** | Silero (`threshold 0.5`, `min_silence 450 ms`, `pad 30 ms`, ~2 MB) | Silero (`threshold 0.5`, `min_silence 700 ms`, `pad 150 ms`) |
| **Auto-LID** | `WhisperLID` (`faster-whisper tiny` int8, first `2.0 s` in parallel, `0 ms` `e2s` overhead) | Same + manual `vi ↔ en` override |
| **ASR (`vi → en`)** | `Gipformer1.5-68M-rnnt` (`sherpa-onnx`, greedy, **258 MB**) | `Zipformer-30M-RNNT-Streaming-6000h` (`chunk-16`, beam 4, **50.8 MB**) |
| **ASR (`en → vi`)** | `faster-whisper base.en` CT2 int8 (**75 MB**) or `Zipformer INT8` (**73.7 MB**) | `streaming-zipformer-en` (`chunk-16` int8, beam 4) + **Causal AGC** (`auto_gain: true`) |
| **MT (`vi ↔ en`)** | `VietAI/envit5-translation` CT2 `int8` (~264 MB, full-utterance decode) | `EnViT5` CT2 `int8` + **Local Agreement-2 (LA-2)** (`min_commit_words=3`) |
| **TTS (`vi ↔ en`)** | Piper ONNX via `LanguageRouterTTS` (`en_US-lessac-medium`, `vi_VN-vais1000-medium`, ~60 MB/voice) | Same as Offline |

---

## 2. Experimental Results

All benchmarks were run **100% offline** (`HF_HUB_OFFLINE=1`) on the **FLEURS** test set (`full200` = 200 utterances).

### 2.1 Raspberry Pi 5 (16 GB) Hardware Benchmarks

Measured on **Raspberry Pi 5 16 GB** (`governor=ondemand`, `throttled=0x0`, CPU-only).

#### `vi → en` Real-Time-Paced (1.0× Audio Stream, N=200)

| Metric | Offline (`Gipformer1.5-68M`) | Streaming (`Zipformer-30M + LA-2`) |
|---|---:|---:|
| **Successful utterances** | 200 / 200 | 200 / 200 |
| **WERn** ↓ | **9.38%** | 12.04% |
| **BLEU** ↑ | **19.64** | 18.00 |
| **Signed `e2s` p50** (`first_audio − speech_end`) | +2.31 s | **−3.38 s** |
| **Signed `e2s` p95** | +3.77 s | **+2.35 s** |
| **Spoke before `speech_end`** | 0 / 200 (0%) | **154 / 200 (77%)** |
| **Tail latency p50** (`tts_done − speech_end`) | **2.68 s** | 3.86 s |
| **Fast-feed `pipeline_rtf` p50** ↓ | **0.258** | 0.966 |

> Streaming starts speaking **5.52 s earlier** than Offline at the paired median (95% bootstrap CI: `4.57–6.37 s` earlier), while Offline uses **3.7× less CPU** (`RTF 0.258`).

#### `en → vi` Fast-Feed (N=200)

| Configuration | Success | WERn ↓ | BLEU ↑ | `e2s` p50 ↓ | `pipeline_rtf` p50 ↓ |
|---|---|---:|---:|---:|---:|
| **Zipformer INT8** (`full_en_vi_gipformer.yaml`) | 200 / 200 | 18.45% | 29.96 | **2.15 s** | **0.287** |
| **Faster-Whisper `base.en`** (`full_en_vi_faster_whisper.yaml`) | 200 / 200 | **11.99%** | **29.99** | 4.14 s | 0.526 |

> **Hailo-10H NPU Note:** Full ASR encoders failed DFC 5.4.0 ONNX parsing, and an isolated Gipformer frontend HEF ran at `20.47 ms` p50 on Pi 5 Hailo-10H (vs `77.45 ms` ORT CPU) but failed numerical parity against FP32 (`cosine 0.5858`, `L2 7.79`). Pure CPU is the verified runtime on Raspberry Pi 5.

### 2.2 Apple M1 Reference Benchmarks (`vi ↔ en`, Noise, OOD & LID)

#### Clean `vi → en` & `en → vi` (`full200`)

| Direction & Mode | `ok / empty` | WERn ↓ | BLEU ↑ | COMET ↑ | `e2s` p50 | `RTF` p50 |
|---|---:|---:|---:|---:|---:|---:|
| `vi → en` **Offline** (`Gipformer1.5-68M`) | 200/200 / 0 | **0.0938** | **20.13** | **0.7843** | **1021 ms** | **0.111** |
| `vi → en` **Streaming** (`Zipformer-30M + LA-2`) | 200/200 / 0 | 0.1203 | 17.70 | 0.7471 | −3907 ms\* | 0.407 |
| `en → vi` **Offline** (`Faster-Whisper base.en`) | 200/200 / 0 | **0.1174** | 30.23 | **0.8120** | 1132 ms | 0.1395 |
| `en → vi` **Offline** (`Zipformer INT8`) | 200/200 / 0 | 0.1834 | **30.48** | 0.7922 | **578 ms** | **0.0736** |
| `en → vi` **Streaming** (`Zipformer-EN + Causal AGC`) | 200/200 / 0 | 0.2399 | 26.85 | — | −1312 ms\* | 0.286 |

\* Real-time 1.0× paced `signed_e2s` p50 (`90.9%` before `speech_end` for `vi → en` on 22 utterances; `58.3%` before `speech_end` for `en → vi` on 12 utterances).

#### Noise Robustness, Out-of-Domain (OOD) & Auto-LID

- **ESC-50 Noise Curve (`fleurs50` paired `clean → 10 dB → 5 dB → 0 dB`):**
  - **Offline (`vi → en`)** holds `BLEU 23.72 → 23.19 → 22.94 → 19.63`, `COMET 0.7871 → 0.7856 → 0.7737 → 0.7330`, with **0/50 empty** even at 0 dB.
  - **Noise-only VAD (`esc50_noise_40`):** False-trigger rate is `3/40` (`0.075`, ~0.9 triggers/min).
- **Out-of-Domain (OOD):** `zalo_100` natural speech (`WERn 0.1806` Offline vs `0.2910` Streaming); `vietmed_100` medical (`WERn 0.0520` vs `0.0757`).
- **Parallel Auto-LID (`WhisperLID`, 600 utterances):** `faster-whisper tiny` int8 achieves **93.5%** (`T=2.0 s`) and **97.0%** (`T=3.0 s`, `98%` on `zalo_100`) `{vi, en}` accuracy at `284–287 ms` p50 (`0 ms` added to `e2s` when run in parallel).

### 2.3 Comparison with Other Offline S2ST Systems (`vi → en`)

| System / Model | Architecture | Total Params / Disk | `vi→en` Quality | Edge CPU Feasibility |
|---|---|---:|---|---|
| **OneVoice Offline** (`Gipformer1.5 + EnViT5 int8 + Piper`) | Modular Cascade | ~403M / **~580 MB** | **BLEU 20.13**, **COMET 0.7843** | ✅ **Pi 5 RTF 0.258** / M1 RTF 0.111 |
| **OneVoice Streaming** (`Zipformer-30M + EnViT5 LA-2 + Piper`) | Streaming Cascade | ~365M / **~375 MB** | BLEU 17.70 (`18.00` Pi 5) | ✅ **Pi 5 `signed_e2s` −3.38 s** |
| `PhoWhisper-large + EnViT5 + Piper` | Modular Cascade | ~1.8B / ~4.0 GB | BLEU 20.26, COMET 0.7907 | ❌ M1 RTF 1.078 (slower than real-time) |
| `whisper-large-v3-turbo + EnViT5 + Piper` | Modular Cascade | ~1.1B / ~2.5 GB | BLEU 17.14, COMET 0.7602 | ❌ M1 RTF 0.880 (too heavy for Pi 5) |
| **SeamlessM4T** (`Medium` / `v2-Large`) | Direct E2E S2ST | 1.2B–2.3B / 6.4–10.7 GB | Native `vi↔en` S2ST | ❌ Needs 5–10+ GB RAM; GPU-class |
| **Qwen2.5-Omni** / **MiniCPM-o** | E2E Omni-Modal | 5B–11B total | Multilingual | ❌ GPU/NPU-class; not Pi 5 CPU |

---

## 3. Live Web Demo & Docker

Two web interfaces are included and ready for local or Docker deployment on port `7860`:

1. **FastAPI + React Web App** ([`scripts/mt_web_app.py`](scripts/mt_web_app.py) + [`web/`](web/)) — primary Docker entrypoint with real-time WebSocket S2ST and MT demo.
2. **Gradio Noise Playground** ([`scripts/demo_app.py`](scripts/demo_app.py)) — interactive `vi ↔ en` Auto-LID demo with `src + noise` mixing (`Clean`, `Fan`, `Mic Static & Hum`, `White Noise`, `Car Horn`, `Factory`) at adjustable SNR and side-by-side ASR/MT text.

```bash
# Run Gradio Noise Playground locally
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Or build and run the Docker container
docker build -t onevoice-demo .
docker run --rm -p 7860:7860 \
  -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

---

## 4. Quick Start & Repository Structure

```bash
# 1. Environment (Python 3.11 + uv)
uv sync --python 3.11 --extra dev --extra asr-faster-whisper --extra mt --extra tts-piper --extra vad --extra corpus --extra web
uv venv .venv-sherpa --python 3.11
uv pip install --python .venv-sherpa/bin/python sherpa-onnx huggingface_hub sentencepiece

# 2. Download models & convert EnViT5 to CTranslate2 int8
uv run python scripts/convert_envit5_to_ct2.py --quantization int8 --out models/envit5-ct2-int8
for v in en_US-lessac-medium vi_VN-vais1000-medium; do
  uv run python scripts/fetch_piper_voice.py "$v"
done

# 3. Run unit tests & lint
uv run ruff check src scripts tests
uv run pytest -m "not slow"
```

| Path | Description |
|---|---|
| `src/onevoice/` | Core streaming pipeline (`async_pipeline.py`), components (`components/`), decoupled evaluator (`eval/`) |
| `configs/` | YAML configs for `vi ↔ en` Offline & Streaming modes (`full_vi_en_gipformer.yaml`, `full_en_vi_faster_whisper.yaml`, etc.) |
| `scripts/` | Web demos (`mt_web_app.py`, `demo_app.py`), benchmarks (`bench_device.py`, `smoke_async.py`), converters |
| `web/` | Vite + React frontend for `mt_web_app.py` |
| `deploy/pi5/` | Raspberry Pi 5 setup scripts and model lock |
| `corpora/` | Deterministic FLEURS test manifests (`refs.jsonl`, `refs.meta.json`) |
| `assets/` | Architecture diagram (`architecture.svg`) |
| `tests/` | Unit & component test suite |
| `Dockerfile` | Container image for hosting the web demo |
