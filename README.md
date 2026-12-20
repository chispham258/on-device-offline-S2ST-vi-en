# OneVoice — Offline On-Device Speech-to-Speech Translation (`vi ↔ en`)

**Language:** **English** | [Tiếng Việt](README.vi.md)

**100% Offline** · **Pi 5 CPU `RTF 0.258`** · **Streaming `−3.38 s` before speech end** · **Bidirectional `vi ↔ en` Auto-LID**

**OneVoice** is an offline, CPU-first **Speech-to-Speech Translation (S2ST)** system for **Vietnamese ↔ English**, built for edge hardware (**Raspberry Pi 5 16 GB**, **Apple M1**, **NVIDIA Jetson Orin**). It runs in **Offline Mode** (highest accuracy) or **Streaming Mode** (speaks before the speaker finishes).

---

## 1. System Architecture

![OneVoice System Architecture](assets/architecture.svg)

- **Unified Streaming Contract:** All stages implement `push() / flush() / reset()` via [`async_pipeline.py`](src/onevoice/async_pipeline.py), with [`eval/`](src/onevoice/eval/) decoupled from model code.
- **Parallel Auto-LID (`WhisperLID`):** `faster-whisper tiny` int8 detects `{vi, en}` on the first `2.0 s` in parallel (`93.5–98%` accuracy, `0 ms` added to `e2s`).
- **Dual-Mode Core:** **Offline** (`Gipformer1.5-68M` / `Faster-Whisper base.en`) vs **Streaming** (`Zipformer-30M` / `Zipformer-EN + Causal AGC` with `EnViT5 CT2 int8 + Local Agreement-2`).

---

## 2. Experimental Results

All benchmarks were run **100% offline** (`HF_HUB_OFFLINE=1`) on **FLEURS** (`full200` = 200 utterances).

### 2.1 Raspberry Pi 5 (16 GB CPU)

![Raspberry Pi 5 16 GB Benchmark](assets/pi5_benchmark.svg)

- **`vi → en` Real-Time Paced:** Streaming speaks **5.52 s earlier** than Offline at the paired median (`−3.38 s` vs `+2.31 s`, `77%` before `speech_end`), while Offline uses **3.7× less CPU** (`RTF 0.258` vs `0.966`) and scores higher (`BLEU 19.64`, `WERn 9.38%`).
- **`en → vi` Fast-Feed:** `Zipformer INT8` achieves `RTF 0.287` (`BLEU 29.96`), while `Faster-Whisper base.en` achieves `WERn 11.99%` (`BLEU 29.99`, `RTF 0.526`).

<details>
<summary>View full Raspberry Pi 5 &amp; Apple M1 benchmark tables</summary>

#### Raspberry Pi 5 16 GB (`vi → en` 1.0× Real-Time Paced, N=200)

| Metric | Offline (`Gipformer1.5-68M`) | Streaming (`Zipformer-30M + LA-2`) |
|---|---:|---:|
| Success / WERn ↓ / BLEU ↑ | 200/200 / **9.38%** / **19.64** | 200/200 / 12.04% / 18.00 |
| Signed `e2s` p50 / p95 | +2.31 s / +3.77 s | **−3.38 s** / **+2.35 s** |
| Spoke before `speech_end` | 0 / 200 (0%) | **154 / 200 (77%)** |
| Tail latency p50 / Fast-feed `RTF` p50 | **2.68 s** / **0.258** | 3.86 s / 0.966 |

#### Raspberry Pi 5 16 GB (`en → vi` Fast-Feed, N=200)

| Configuration | Success | WERn ↓ | BLEU ↑ | `e2s` p50 ↓ | `RTF` p50 ↓ |
|---|---:|---:|---:|---:|---:|
| **Zipformer INT8** (`full_en_vi_gipformer.yaml`) | 200/200 | 18.45% | 29.96 | **2.15 s** | **0.287** |
| **Faster-Whisper `base.en`** (`full_en_vi_faster_whisper.yaml`) | 200/200 | **11.99%** | **29.99** | 4.14 s | 0.526 |

#### Apple M1 Reference (`vi ↔ en`, `full200` + OOD + LID)

| Direction &amp; Mode | `ok / empty` | WERn ↓ | BLEU ↑ | COMET ↑ | `e2s` p50 | `RTF` p50 |
|---|---:|---:|---:|---:|---:|---:|
| `vi → en` **Offline** (`Gipformer1.5-68M`) | 200/200 / 0 | **0.0938** | **20.13** | **0.7843** | **1021 ms** | **0.111** |
| `vi → en` **Streaming** (`Zipformer-30M + LA-2`) | 200/200 / 0 | 0.1203 | 17.70 | 0.7471 | −3907 ms\* | 0.407 |
| `en → vi` **Offline** (`Faster-Whisper base.en`) | 200/200 / 0 | **0.1174** | 30.23 | **0.8120** | 1132 ms | 0.1395 |
| `en → vi` **Offline** (`Zipformer INT8`) | 200/200 / 0 | 0.1834 | **30.48** | 0.7922 | **578 ms** | **0.0736** |
| `en → vi` **Streaming** (`Zipformer-EN + Causal AGC`) | 200/200 / 0 | 0.2399 | 26.85 | — | −1312 ms\* | 0.286 |

\* Real-time 1.0× paced `signed_e2s` p50 (`90.9%` before `speech_end` for `vi→en` on N=22; `58.3%` for `en→vi` on N=12). OOD `zalo_100` WERn: `0.1806` (Offline) vs `0.2910` (Streaming); `vietmed_100`: `0.0520` vs `0.0757`. Parallel `WhisperLID` (`tiny` int8): `93.5%` (`2.0 s`) / `97.0%` (`3.0 s`, `98%` on `zalo_100`) at `284 ms` p50.

</details>

### 2.2 Noise Robustness (ESC-50)

![ESC-50 Noise Robustness Curve](assets/noise_curve.svg)

Offline (`Gipformer1.5`) retains `COMET > 0.77` at `5 dB` SNR and produces `0/50` empty outputs even at `0 dB`, with a noise-only VAD false-trigger rate of `0.075` (`3/40` clips).

### 2.3 Comparison with Other Offline S2ST Systems

![Offline S2ST System Comparison](assets/s2st_comparison.svg)

OneVoice hits the edge CPU sweet spot (`~580 MB` Offline, `BLEU 20.13`, `Pi 5 RTF 0.258`), whereas heavier ASR cascades (`PhoWhisper-large`, `whisper-large-v3-turbo`) miss real-time on M1 (`RTF 0.88–1.08`) and monolithic E2E models (`SeamlessM4T`, `Qwen2.5-Omni`, `MiniCPM-o`) require GPU-class RAM/compute.

---

## 3. Live Web Demo & Docker

Two web UIs run on port `7860`:
- **FastAPI + React Web App** ([`scripts/mt_web_app.py`](scripts/mt_web_app.py) + [`web/`](web/)) — primary Docker entrypoint for real-time WebSocket S2ST & MT.
- **Gradio Noise Playground** ([`scripts/demo_app.py`](scripts/demo_app.py)) — `vi ↔ en` Auto-LID demo with `src + noise` mixing (`Clean`, `Fan`, `Mic Static`, `White`, `Car Horn`, `Factory`) and side-by-side ASR/MT text.

```bash
# Run Gradio Noise Playground locally
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Or build and run via Docker
docker build -t onevoice-demo .
docker run --rm -p 7860:7860 -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

---

## 4. Quick Start

```bash
uv sync --python 3.11 --extra dev --extra asr-faster-whisper --extra mt --extra tts-piper --extra vad --extra corpus --extra web
uv venv .venv-sherpa --python 3.11
uv pip install --python .venv-sherpa/bin/python sherpa-onnx huggingface_hub sentencepiece

uv run python scripts/convert_envit5_to_ct2.py --quantization int8 --out models/envit5-ct2-int8
for v in en_US-lessac-medium vi_VN-vais1000-medium; do
  uv run python scripts/fetch_piper_voice.py "$v"
done

uv run ruff check src scripts tests && uv run pytest -m "not slow"
```

<details>
<summary>Repository structure</summary>

| Path | Description |
|---|---|
| `src/onevoice/` | Core streaming pipeline (`async_pipeline.py`), components (`components/`), decoupled evaluator (`eval/`) |
| `configs/` | YAML configs for `vi ↔ en` Offline & Streaming modes |
| `scripts/` | Web demos (`mt_web_app.py`, `demo_app.py`), benchmarks (`bench_device.py`, `smoke_async.py`), converters |
| `web/` | Vite + React frontend for `mt_web_app.py` |
| `deploy/pi5/` | Raspberry Pi 5 setup scripts and model lock |
| `corpora/` | Deterministic FLEURS test manifests (`refs.jsonl`, `refs.meta.json`) |
| `assets/` | Architecture & benchmark SVG figures |
| `tests/` | Unit & component test suite |

</details>
