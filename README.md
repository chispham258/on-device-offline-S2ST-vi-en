# OneVoice — Offline On-Device Speech-to-Speech Translation

**Language:** **English** | [Tiếng Việt](README.vi.md)

**OneVoice** is a 100% offline, CPU-first **Speech-to-Speech Translation (S2ST)** system and benchmark framework (`vi ↔ en`, extendable to `zh` / `ko`) built for the OneVoice AI Challenge, targeting edge hardware: **Raspberry Pi 5** (+ Hailo-10H) and **NVIDIA Jetson Orin**.

- **Default `vi → en` System (Decision D100):** **Version A — Offline (`Gipformer1.5-68M`)** (`configs/full_vi_en_gipformer.yaml`) — **BLEU 20.13**, **COMET 0.7843**, **WERn 0.0938**, **e2s p50 1021 ms**, **RTF 0.111** on Apple M1 CPU.
- **Optional Low-Latency Mode:** **Version B — Streaming (`Zipformer-30M` + LA-2)** (`configs/full_vi_en_zipformer_streaming.yaml`) — 50.8 MB causal ASR with Local Agreement-2 (`BLEU 17.70`, `RTF 0.407`).

---

## 1. System Architecture

### 1.1 End-to-End Async Pipeline

All components implement a unified streaming contract (`push()` / `flush()` / `reset()`, D6) driven by [`src/onevoice/async_pipeline.py`](src/onevoice/async_pipeline.py). The evaluator (`src/onevoice/eval/`) is strictly decoupled from model code (D5) so metrics can be recomputed without re-running models.

```mermaid
flowchart LR
  A["Mic / WAV (16 kHz)"] --> B["Silero VAD + LookbackBuffer"]
  B -->|"vad_queue"| C["GipformerASR (sherpa-onnx)"]
  C -->|"asr_queue"| D["EnViT5 CT2 int8"]
  D -->|"mt_queue"| E["LanguageRouterTTS (Piper vi / en)"]
  E --> F["RunRecord JSONL + Target WAV"]
  F -.->|"D5: decoupled"| G["Evaluator (BLEU, COMET, UTMOS, DNSMOS)"]
```

### 1.2 Dual-Mode Design (Version A vs Version B)

| Stage | Version A — Offline (Default, D100) | Version B — Streaming (Optional) |
|---|---|---|
| **Config** | [`configs/full_vi_en_gipformer.yaml`](configs/full_vi_en_gipformer.yaml) | [`configs/full_vi_en_zipformer_streaming.yaml`](configs/full_vi_en_zipformer_streaming.yaml) |
| **VAD** | Silero (`threshold 0.5`, `min_silence 450 ms`, `pad 30 ms`, ~2 MB) | Silero (`min_silence 700 ms`, `pad 150 ms`) |
| **ASR** | `g-group-ai-lab/gipformer1.5-68M-rnnt` (non-causal, `greedy_search`, 4 threads, **258 MB**) | `hynt/Zipformer-30M-RNNT-Streaming-6000h` (causal, `chunk-16`, `modified_beam_search beam=4`, `min_emit_words=4`, **50.8 MB**) |
| **MT** | `VietAI/envit5-translation` CT2 `int8` (~264 MB) | `EnViT5` CT2 `int8` + **Local Agreement-2 (LA-2)** (`min_commit_words=3`) |
| **TTS** | Piper via `LanguageRouterTTS` (`en_US-lessac-medium` / `vi_VN-vais1000-medium`, ~60 MB/voice) | Same as A |
| **Execution** | Buffers audio until `flush()`, decodes once | Emits partial transcripts every ≥ 4 words; LA-2 commits stable prefixes early to TTS |

### 1.3 Two-Way `vi ↔ en` Extension (Parallel LID)

VAD, EnViT5 (`vi:` / `en:` prefixes), and Piper (`vi` / `en`) already support both directions. Adding `faster-whisper tiny` int8 Language Identification (LID) on the first `T = 2–3 s` of speech in parallel with audio buffering adds **0 ms** to end-to-speech latency (`99.75–100%` of utterances):

```mermaid
flowchart LR
  V["VAD speech_start"] --> L["LID: whisper-tiny (first T=2s)"]
  V --> R["Audio Buffer"]
  L -->|"vi"| A1["ASR vi → MT vi:en → Piper en"]
  L -->|"en"| A2["ASR en → MT en:vi → Piper vi"]
  R --> A1
  R --> A2
```

---

## 2. Goal Evaluation Scorecard

Measured on `fleurs_vi_en_200` (200 utterances, Apple M1 16 GB CPU, `HF_HUB_OFFLINE=1`).

| Criterion | Target Threshold | Version A (Offline) | Version B (Streaming) |
|---|---|---:|---:|
| **WERn** | `< 0.15` | ✅ **0.0938** | ✅ 0.1203 |
| **BLEU** | `> 20` | ✅ **20.13** | ❌ 17.70 |
| **COMET (`wmt22-comet-da`)** | `> 0.75` | ✅ **0.7843** | ❌ 0.7471 |
| **`pipeline_rtf` p50** | `< 0.60` | ✅ **0.111** | ✅ 0.407 (p95 0.580) |
| **`end_to_speech_ms` p50** | `< 1500 ms` | ✅ **1021 ms** | ✅ 1314 ms\* |
| **`end_to_speech_ms` p95** | `< 2000 ms` | ✅ **1644 ms** | ❌ 2860 ms\* |
| **Empty outputs** | `0` | ✅ **0 / 550** | ⚠️ 1 / 550 (at SNR 0 dB) |
| **Noise Robustness (COMET @ SNR 5 dB)** | `> 0.75` | ✅ **0.7737** | ❌ 0.7111 |

> \* **Non-real-time vs Real-Time Harness:** The `fleurs_200` table above used the fast-feed harness (`async_pipeline.py`), which feeds audio faster than real-time and queues B's ASR/MT behind `speech_end`. Under the **real-time paced harness** (§3.5, `screen22`), Version B emits audio **3.91 s before `speech_end`** (`90.9%` of utterances) and leads Version A by **4.59 s** at p50 (`gate_300ms_pass: true`). Version A/B have not yet been benchmarked on Raspberry Pi 5 hardware.

---

## 3. Benchmark Results & Evidence

### 3.1 Clean Quality & Latency (`fleurs_vi_en_200`)

| System | WERn ↓ | CERn ↓ | BLEU ↑ | chrF++ ↑ | TER ↓ | COMET ↑ | UTMOS ↑ | DNSMOS OVRL ↑ | `e2s` p50 ↓ | `pipeline_rtf` p50 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline D80 (`wav2vec2 + KenLM`)\*\* | 0.1373 | — | 17.51 | — | — | 0.7545 | — | — | 2275 ms | 0.196 |
| **Version A — `gipformer_offline`** | **0.0938** | **0.0647** | **20.13** | **49.92** | **62.24** | **0.7843** | **4.34** | **3.89** | **1021 ms** | **0.111** |
| Version B — `zipformer_streaming` | 0.1203 | 0.0843 | 17.70 | 47.52 | 66.59 | 0.7471 | **4.34** | 3.86 | 1314 ms\* | 0.407 |
| MT Ceiling (EnViT5 on gold text) | — | — | 23.86 | — | — | 0.8322 | — | — | — | — |

\*\* D80 was measured separately with CT2 `fp32` and 700 ms VAD; Version A/B use CT2 `int8`. TTS round-trip WER is `0.0893` (A) vs `0.0863` (B).

### 3.2 Noise Robustness Proof (Paired `fleurs50` + ESC-50 & Noise-Only VAD)

To prove noise resilience, 50 FLEURS utterances were mixed with ESC-50 environmental noise across SNR levels (`clean → 10 dB → 5 dB → 0 dB`):

| SNR | A BLEU | B BLEU | A COMET | B COMET | A WERn | B WERn |
|---|---:|---:|---:|---:|---:|---:|
| Clean | **23.72** | 19.09 | **0.7871** | 0.7365 | **0.1017** | 0.1415 |
| 10 dB | **23.19** | 18.16 | **0.7856** | 0.7356 | **0.1066** | 0.1592 |
| 5 dB | **22.94** | 16.40 | **0.7737** | 0.7111 | **0.1212** | 0.1800 |
| 0 dB | **19.63** | 15.76 | **0.7330** | 0.6808 | **0.1764** | 0.2541 |

- **Version A** loses only `-0.53` BLEU at 10 dB, retains `COMET > 0.77` at 5 dB, and produces `0/50` empty outputs even at 0 dB.
- **Noise-only VAD (`esc50_noise_40`):** False-trigger rate is `3/40` (`0.075`, ~0.9 triggers/min) for both configs.

### 3.3 Out-of-Domain (OOD) Generalization

| Dataset | Domain | A WERn ↓ | B WERn ↓ | A `e2s` p50 ↓ | B `e2s` p50 ↓ |
|---|---|---:|---:|---:|---:|
| `zalo_100` | Natural conversational speech | **0.1806** | 0.2910 | **1030 ms** | 1399 ms |
| `vietmed_100` | Medical domain | **0.0520** | 0.0757 | **1118 ms** | 1648 ms |

### 3.4 Offline, On-Device & 2-Way LID Proof

- **100% Offline:** All benchmarks run with `HF_HUB_OFFLINE=1` and zero runtime network calls.
- **Edge Footprint:** Version A ASR is `258 MB` on disk (eliminating the 1.36 GB KenLM), Peak RSS is `1.42 GB` (A) / `1.03 GB` (B greedy), and CPU `RTF` is `0.111` on Apple M1 (vs `0.196` for D80).
- **Raspberry Pi 5 Status:** Deployment kit is ready in [`deploy/pi5/`](deploy/pi5/README.md). Baseline D80 ran identically on Pi 5 CPU (`11.8 s` p50, `RTF 1.04`, optimized to `4.07 s` under T0–T3). Pi 5 benchmarking for Version A/B is the next milestone.
- **Parallel LID (`exp_lid_bench.json`, 600 utterances):** `faster-whisper tiny` int8 achieves **93.5%** (`T=2.0s`) and **97.0%** (`T=3.0s`, `98%` on `zalo_100`) `{vi, en}` accuracy at `284–287 ms` p50 (`0 ms` added to `e2s` when executed in parallel).

### 3.5 Real-Time Paced Harness (`screen22`, `exp_realtime_screen22.json`)

When audio is streamed at **1× real-time** (`docs/investigations/2026-12-08-realtime-harness/run_realtime_bench.py`), overlapping ASR/MT computation with speech reveals Version B's true latency advantage:

| Metric | Version A (Offline) | Version B (Streaming) | Paired Δ (`B − A`, 95% CI) |
|---|---:|---:|---:|
| **WERn / BLEU / chrF** | **0.1079** / **20.24** / **54.02** | 0.1248 / 18.29 / 50.84 | — |
| **Signed `e2s` p50** (`first_audio − speech_end`) | +681.1 ms | **−3907.4 ms** | **−4283.8 ms** `[-6833.7, −3277.3]` |
| **Signed `e2s` p95** | 899.5 ms | **529.4 ms** | — |
| **Audio before `speech_end`** | 0 / 22 (0.0%) | **20 / 22 (90.9%)** | **+4588.5 ms** lead at p50 (`gate_300ms_pass: true`) |
| **Tail latency p50 / p95** | 750.5 / 1074.9 ms | **668.7 / 1036.8 ms** | −46.2 ms `[-88.3, +39.7]` |
| **First audio from `speech_start` p50** | 10993.2 ms | **6482.3 ms** | — |

### 3.6 Complete 2-Mode Summary (Parameters, Quality, Noise & Resources)

| Dimension | Version A — Offline (Default, D100) | Version B — Streaming (Optional) |
|---|---|---|
| **VAD Params** | Silero (`threshold=0.5`, `min_silence=450 ms`, `pad=30 ms`) | Silero (`threshold=0.5`, `min_silence=700 ms`, `pad=150 ms`) |
| **ASR Model & Params** | `gipformer1.5-68M-rnnt` (non-causal, `greedy_search`, `threads=4`) | `Zipformer-30M-Streaming-6000h` (`chunk-16`, `modified_beam_search`, `beam=4`, `min_emit_words=4`, `threads=4`) |
| **MT Model & Params** | `EnViT5` CT2 `int8` (`intra_threads=2`, `max_length_ratio=3.0`, batch) | `EnViT5` CT2 `int8` + `LA-2` (`local_agreement=true`, `min_commit_words=3`) |
| **TTS Model & Params** | Piper (`en_US-lessac-medium` / `vi_VN-vais1000-medium`, `sentence_chunking=true`) | Same as A |
| **Clean (`fleurs_200`)** | **WERn 0.0938**, **BLEU 20.13**, **COMET 0.7843**, UTMOS 4.34 | WERn 0.1203, BLEU 17.70, COMET 0.7471, UTMOS 4.34 |
| **Noise (`fleurs50` @ 10/5/0 dB)** | BLEU **23.19 / 22.94 / 19.63**, COMET **0.786 / 0.774 / 0.733**, 0/50 empty | BLEU 18.16 / 16.40 / 15.76, COMET 0.736 / 0.711 / 0.681, 1/50 empty @ 0 dB |
| **VAD Noise FTR (`esc50_noise_40`)** | 3 / 40 (`0.075`, ~0.9/min) | 3 / 40 (`0.075`, ~0.9/min) |
| **OOD (`zalo_100` / `vietmed_100`)** | WERn **0.1806** / **0.0520** | WERn 0.2910 / 0.0757 |
| **Real-Time `signed_e2s` p50 (`screen22`)** | +681.1 ms (0% before end) | **−3907.4 ms** (90.9% before end) |
| **Footprint & CPU** | ASR 258 MB, Peak RSS 1.42 GB, **RTF 0.111** | ASR **50.8 MB**, Peak RSS 1.03 GB\*, RTF 0.407 |

### 3.7 End-to-End Offline S2ST System Comparison (`vi → en`)

Comparing full Speech-to-Speech Translation systems (both in-repo cascades measured on `fleurs_vi_en_200` and external open-weight E2E S2ST / omni-modal models):

| System / Model | Architecture | Total Params / Disk | `vi→en` S2ST Quality | Edge CPU Feasibility (`RTF` / RAM) |
|---|---|---:|---|---|
| **OneVoice Version A** (`Gipformer1.5 + EnViT5 int8 + Piper`, **Default**) | Modular Cascade | ~403M / **~580 MB** | **BLEU 20.13**, **COMET 0.7843**, WERn 0.0938 | ✅ **RTF 0.111**, Peak RSS 1.42 GB (M1 CPU) |
| **OneVoice Version B** (`Zipformer-30M + EnViT5 LA-2 + Piper`) | Streaming Cascade | ~365M / **~375 MB** | BLEU 17.70 (`18.29` screen22), COMET 0.7471 | ✅ **RTF 0.407**, `signed_e2s` −3.91 s (real-time) |
| **OneVoice D80** (`wav2vec2 + KenLM + EnViT5 + Piper`) | Modular Cascade | ~430M / ~2.7 GB | BLEU 17.51, COMET 0.7545, WERn 0.1373 | ⚠️ RTF 0.196 (M1), 11.8 s p50 on Pi 5 CPU |
| `PhoWhisper-large + EnViT5 + Piper` (D83) | Modular Cascade | ~1.8B / ~4.0 GB | BLEU 20.26, COMET 0.7907, WERn 0.0912 | ❌ **RTF 1.078** (slower than real-time on M1) |
| `whisper-large-v3-turbo + EnViT5 + Piper` | Modular Cascade | ~1.1B / ~2.5 GB | BLEU 17.14, COMET 0.7602, WERn 0.0981 | ❌ **RTF 0.880** (too heavy for Pi 5 CPU) |
| `whisper-base + M2M100 + Piper` | Modular Cascade | ~550M / ~1.9 GB | BLEU 3.57, COMET 0.4730, WERn 0.4316 | ❌ **RTF 0.683**, unusable quality |
| **SeamlessM4T Medium** (`facebook/seamless-m4t-medium`) | Direct E2E S2ST | 1.2B / ~6.4 GB | Native `vi↔en` S2ST (CC-BY-NC-4.0) | ❌ Needs >4–6 GB RAM; slow on edge CPU |
| **SeamlessM4T v2 Large** (`facebook/seamless-m4t-v2-large`) | Direct E2E (UnitY2) | 2.3B / ~10.7 GB | Strong native `vi↔en` S2ST (CC-BY-NC-4.0) | ❌ Needs 5–10+ GB RAM; GPU-class latency |
| **Qwen2.5-Omni** (`3B` / `7B`) | E2E Thinker-Talker | ~5B–11B total | Multilingual (Whisper + Qwen2.5, Apache 2.0) | ❌ GPU-class; not feasible on Pi 5 CPU |
| **MiniCPM-o** (`2.6` / `4.5`) | E2E Full-Duplex | 8B–9B | En/Zh core; adaptable | ❌ GPU/NPU-class; not feasible on Pi 5 CPU |
| **Translatotron 2** (research / ESPnet) | Direct Speech-to-Spec | ~100M–500M | Requires custom `vi↔en` training | ⚠️ No off-the-shelf `vi↔en` checkpoint |

> **Why modular cascade wins on edge CPU:** Monolithic E2E S2ST models (`1.2B–11B`) exceed Raspberry Pi 5 CPU memory/latency budgets, while heavy ASR cascades (`PhoWhisper-large`, `whisper-large-v3-turbo`) fail real-time (`RTF > 0.88`). Combining `Gipformer1.5-68M` with `EnViT5 CT2 int8` (~264 MB, beating `NLLB-600M` by +2.9 BLEU and `Argos` by +0.14 COMET on gold `vi→en`) achieves `BLEU > 20` and `COMET > 0.78` at `RTF 0.111`.

---

## 4. Live Web Demo (Hostable & Dockerized)

OneVoice includes a **Gradio Web Demo** ([`scripts/demo_app.py`](scripts/demo_app.py)) designed for local hosting, Docker deployment, or Hugging Face Spaces (Docker SDK on port `7860`).

**Features:**
- **Mic / WAV Upload / Local Samples:** Record live speech, upload a WAV, or pick a local corpus sample.
- **`src + noise` Playground:** Mix realistic background noise (**Fan Noise**, **Mic Static & Hum**, **White Noise**, **Car Horn & Traffic**, **Factory Noise**) at **Clean / 15 dB / 10 dB / 5 dB / 0 dB** SNR before running the pipeline.
- **Side-by-Side Inspection:** Displays the mixed **Source Audio** with **Recognized Source Text (ASR)** directly below it, and **Translated Target Audio (TTS)** with **Translated Target Text (MT)** directly below it, plus `e2s` latency and `RTF`.

### Run Locally (with optional public web link)

```bash
# Local web server at http://localhost:7860
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Generate a public *.gradio.live URL for remote testing
.venv/bin/python scripts/demo_app.py --share --offline
```

### Run via Docker (Web Hosting)

```bash
docker build -t onevoice-demo .

# Mount local models and caches for 100% offline execution
docker run --rm -p 7860:7860 \
  -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

Open `http://localhost:7860` in your browser (or deploy the container directly to any cloud VM / Hugging Face Spaces Docker SDK).

---

## 5. Quick Start & Setup

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/), git, ~10 GB free disk.

### 5.1 Environment

```bash
git clone https://github.com/chispham258/OneVoiceDemo.git
cd OneVoiceDemo
uv sync --python 3.11 --extra dev --extra mt --extra tts-piper --extra vad --extra corpus

# Isolated sherpa-onnx environment for Gipformer / Zipformer ASR
uv venv .venv-sherpa --python 3.11
uv pip install --python .venv-sherpa/bin/python sherpa-onnx huggingface_hub sentencepiece

# Optional: Gradio for web demo, COMET for evaluation
uv pip install --python .venv/bin/python gradio soundfile
```

### 5.2 Models (not in git; `models/` is ignored)

```bash
# Gipformer1.5-68M (Version A) & EnViT5
uv run python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("g-group-ai-lab/gipformer1.5-68M-rnnt", "VietAI/envit5-translation"):
    print(repo, snapshot_download(repo))
PY

# EnViT5 → CTranslate2 int8 (default for Version A/B)
uv run python scripts/convert_envit5_to_ct2.py --quantization int8 --out models/envit5-ct2-int8

# Piper voices (→ ~/.cache/onevoice/piper)
for v in en_US-lessac-medium vi_VN-vais1000-medium; do
  uv run python scripts/fetch_piper_voice.py "$v"
done
```

### 5.3 Corpus & CLI Benchmarks

```bash
# Rebuild FLEURS test corpus deterministically (200 utterances)
uv run python -c "from onevoice.corpus import build_refs; \
build_refs('corpora/fleurs_vi_en_200', src_lang='vi', tgt_lang='en', limit=200, seed=0)"

# Smoke test (1 utterance) with Version A
.venv/bin/python scripts/smoke_async.py \
  --config configs/full_vi_en_gipformer.yaml \
  --refs corpora/fleurs_vi_en_200/refs_1utt.jsonl \
  --out runs/smoke_gipformer \
  --asr-model gipformer

# Full 200-utterance device benchmark & run comparison
uv run python -m scripts.bench_device --skip-verify \
  --config configs/full_vi_en_gipformer.yaml --out runs/gipformer_200
uv run python -m scripts.compare_runs runs/A runs/B
```

---

## 6. Repository Map & Development

| Path | Content |
|---|---|
| `src/onevoice/` | Core framework: `components/`, `async_pipeline.py`, `eval/` (D5: no model imports) |
| `configs/` | YAML configs (`full_vi_en_gipformer.yaml`, `full_vi_en_zipformer_streaming.yaml`, etc.) |
| `scripts/` | `demo_app.py` (Web UI), `bench_device.py`, `smoke_async.py`, `compare_runs.py`, `phase_gate.py` |
| `deploy/pi5/` | Raspberry Pi 5 deployment kit, constraints, and model hash lock |
| `corpora/` | Tracked FLEURS manifests (`refs_1utt.jsonl`, `refs_screen22.jsonl`, `refs.jsonl`) |
| `docs/` | `KNOWLEDGE.md` (decision ledger), `PROPOSAL_GIPFORMER_OFFLINE_STREAMING.md`, `investigations/` |
| `Dockerfile` | Container image for hosting the live web demo |

### Development Checks

```bash
uv run ruff check .
uv run pytest -m "not slow"
uv run python scripts/phase_gate.py 0
```
