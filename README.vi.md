# OneVoice — Hệ thống Dịch Nói-sang-Nói Offline Trên Thiết Bị Biên

**Ngôn ngữ:** [English](README.md) | **Tiếng Việt**

**OneVoice** là hệ thống và benchmark framework **Speech-to-Speech Translation (S2ST)** chạy **100% offline, ưu tiên CPU (CPU-first)** cho cặp ngôn ngữ `vi ↔ en` (mở rộng `zh` / `ko`), được xây dựng cho OneVoice AI Challenge, hướng tới phần cứng biên: **Raspberry Pi 5** (+ Hailo-10H) và **NVIDIA Jetson Orin**.

- **Cấu hình mặc định `vi → en` (Quyết định D100):** **Version A — Offline (`Gipformer1.5-68M`)** (`configs/full_vi_en_gipformer.yaml`) — đạt **BLEU 20.13**, **COMET 0.7843**, **WERn 0.0938**, **e2s p50 1021 ms**, **RTF 0.111** trên CPU Apple M1.
- **Chế độ độ trễ thấp tùy chọn:** **Version B — Streaming (`Zipformer-30M` + LA-2)** (`configs/full_vi_en_zipformer_streaming.yaml`) — ASR causal nhỏ gọn 50.8 MB kết hợp Local Agreement-2 (`BLEU 17.70`, `RTF 0.407`).

---

## 1. Kiến trúc hệ thống

### 1.1 Pipeline bất đồng bộ End-to-End

Mọi thành phần đều tuân thủ hợp đồng streaming thống nhất (`push()` / `flush()` / `reset()`, D6), điều phối bởi [`src/onevoice/async_pipeline.py`](src/onevoice/async_pipeline.py). Tầng đánh giá (`src/onevoice/eval/`) tách biệt hoàn toàn khỏi code model (D5) để có thể tính lại metric mà không cần chạy lại mô hình.

```mermaid
flowchart LR
  A["Mic / WAV (16 kHz)"] --> B["Silero VAD + LookbackBuffer"]
  B -->|"vad_queue"| C["GipformerASR (sherpa-onnx)"]
  C -->|"asr_queue"| D["EnViT5 CT2 int8"]
  D -->|"mt_queue"| E["LanguageRouterTTS (Piper vi / en)"]
  E --> F["RunRecord JSONL + Target WAV"]
  F -.->|"D5: tách biệt"| G["Evaluator (BLEU, COMET, UTMOS, DNSMOS)"]
```

### 1.2 Kiến trúc Dual-Mode (Version A vs Version B)

| Tầng | Version A — Offline (Mặc định, D100) | Version B — Streaming (Tùy chọn) |
|---|---|---|
| **Config** | [`configs/full_vi_en_gipformer.yaml`](configs/full_vi_en_gipformer.yaml) | [`configs/full_vi_en_zipformer_streaming.yaml`](configs/full_vi_en_zipformer_streaming.yaml) |
| **VAD** | Silero (`threshold 0.5`, `min_silence 450 ms`, `pad 30 ms`, ~2 MB) | Silero (`min_silence 700 ms`, `pad 150 ms`) |
| **ASR** | `g-group-ai-lab/gipformer1.5-68M-rnnt` (non-causal, `greedy_search`, 4 threads, **258 MB**) | `hynt/Zipformer-30M-RNNT-Streaming-6000h` (causal, `chunk-16`, `modified_beam_search beam=4`, `min_emit_words=4`, **50.8 MB**) |
| **MT** | `VietAI/envit5-translation` CT2 `int8` (~264 MB) | `EnViT5` CT2 `int8` + **Local Agreement-2 (LA-2)** (`min_commit_words=3`) |
| **TTS** | Piper qua `LanguageRouterTTS` (`en_US-lessac-medium` / `vi_VN-vais1000-medium`, ~60 MB/giọng) | Giống A |
| **Cơ chế** | Gom audio đến khi `flush()`, giải mã 1 lần | Phát partial mỗi ≥ 4 từ; LA-2 commit tiền tố ổn định sớm sang TTS |

### 1.3 Mở rộng 2 chiều `vi ↔ en` (LID song song)

VAD, EnViT5 (prefix `vi:` / `en:`) và Piper (`vi` / `en`) đã hỗ trợ sẵn 2 chiều. Bổ sung bước nhận diện ngôn ngữ (LID) bằng `faster-whisper tiny` int8 trên `T = 2–3 s` đầu tiên chạy song song với bộ đệm audio giúp **không tăng độ trễ `e2s` (`0 ms` overhead)** cho `99.75–100%` số câu:

```mermaid
flowchart LR
  V["VAD speech_start"] --> L["LID: whisper-tiny (T=2s đầu)"]
  V --> R["Bộ đệm Audio"]
  L -->|"vi"| A1["ASR vi → MT vi:en → Piper en"]
  L -->|"en"| A2["ASR en → MT en:vi → Piper vi"]
  R --> A1
  R --> A2
```

---

## 2. Bảng đánh giá chỉ tiêu (Scorecard)

Đo trên tập `fleurs_vi_en_200` (200 câu, Apple M1 16 GB CPU, `HF_HUB_OFFLINE=1`).

| Chỉ tiêu | Ngưỡng mục tiêu | Version A (Offline) | Version B (Streaming) |
|---|---|---:|---:|
| **WERn** | `< 0.15` | ✅ **0.0938** | ✅ 0.1203 |
| **BLEU** | `> 20` | ✅ **20.13** | ❌ 17.70 |
| **COMET (`wmt22-comet-da`)** | `> 0.75` | ✅ **0.7843** | ❌ 0.7471 |
| **`pipeline_rtf` p50** | `< 0.60` | ✅ **0.111** | ✅ 0.407 (p95 0.580) |
| **`end_to_speech_ms` p50** | `< 1500 ms` | ✅ **1021 ms** | ✅ 1314 ms\* |
| **`end_to_speech_ms` p95** | `< 2000 ms` | ✅ **1644 ms** | ❌ 2860 ms\* |
| **Output rỗng** | `0` | ✅ **0 / 550** | ⚠️ 1 / 550 (ở SNR 0 dB) |
| **Chịu nhiễu (COMET @ SNR 5 dB)** | `> 0.75` | ✅ **0.7737** | ❌ 0.7111 |

> \* **Harness nhanh vs Harness thời gian thực:** Bảng `fleurs_200` trên chạy bằng harness nạp nhanh (`async_pipeline.py`), đẩy audio nhanh hơn thời gian thực nên dồn việc ASR/MT của B ra sau `speech_end`. Khi đo bằng **harness thời gian thực 1×** (§3.5, `screen22`), Version B phát audio **trước `speech_end` 3.91 s** (`90.9%` số câu) và nhanh hơn Version A **4.59 s** ở p50 (`gate_300ms_pass: true`). Version A/B chưa được đo trực tiếp trên Raspberry Pi 5.

---

## 3. Kết quả thực nghiệm & Chứng minh đạt mục tiêu

### 3.1 Chất lượng & Độ trễ trên tập sạch (`fleurs_vi_en_200`)

| Hệ thống | WERn ↓ | CERn ↓ | BLEU ↑ | chrF++ ↑ | TER ↓ | COMET ↑ | UTMOS ↑ | DNSMOS OVRL ↑ | `e2s` p50 ↓ | `pipeline_rtf` p50 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline D80 (`wav2vec2 + KenLM`)\*\* | 0.1373 | — | 17.51 | — | — | 0.7545 | — | — | 2275 ms | 0.196 |
| **Version A — `gipformer_offline`** | **0.0938** | **0.0647** | **20.13** | **49.92** | **62.24** | **0.7843** | **4.34** | **3.89** | **1021 ms** | **0.111** |
| Version B — `zipformer_streaming` | 0.1203 | 0.0843 | 17.70 | 47.52 | 66.59 | 0.7471 | **4.34** | 3.86 | 1314 ms\* | 0.407 |
| Trần MT (EnViT5 trên transcript chuẩn) | — | — | 23.86 | — | — | 0.8322 | — | — | — | — |

\*\* D80 đo ở run khác với CT2 `fp32` và VAD 700 ms; Version A/B dùng CT2 `int8`. TTS round-trip WER đạt `0.0893` (A) và `0.0863` (B).

### 3.2 Chứng minh Chịu nhiễu tốt (`fleurs50` ghép ESC-50 & VAD chỉ nhiễu)

50 câu FLEURS được trộn nhiễu môi trường ESC-50 theo từng mức SNR (`sạch → 10 dB → 5 dB → 0 dB`):

| Mức SNR | A BLEU | B BLEU | A COMET | B COMET | A WERn | B WERn |
|---|---:|---:|---:|---:|---:|---:|
| Sạch | **23.72** | 19.09 | **0.7871** | 0.7365 | **0.1017** | 0.1415 |
| 10 dB | **23.19** | 18.16 | **0.7856** | 0.7356 | **0.1066** | 0.1592 |
| 5 dB | **22.94** | 16.40 | **0.7737** | 0.7111 | **0.1212** | 0.1800 |
| 0 dB | **19.63** | 15.76 | **0.7330** | 0.6808 | **0.1764** | 0.2541 |

- **Version A** gần như không suy giảm tới 10 dB (`-0.53` BLEU), giữ vững `COMET > 0.77` ở 5 dB, và đạt `0/50` câu rỗng ngay cả ở 0 dB.
- **VAD trên 40 clip chỉ có nhiễu (`esc50_noise_40`):** Tỉ lệ kích hoạt nhầm là `3/40` (`0.075`, ~0.9 lần/phút) cho cả 2 cấu hình.

### 3.3 Chứng minh Ngoài miền (OOD Generalization)

| Tập dữ liệu | Miền | A WERn ↓ | B WERn ↓ | A `e2s` p50 ↓ | B `e2s` p50 ↓ |
|---|---|---:|---:|---:|---:|
| `zalo_100` | Hội thoại tự nhiên | **0.1806** | 0.2910 | **1030 ms** | 1399 ms |
| `vietmed_100` | Y khoa | **0.0520** | 0.0757 | **1118 ms** | 1648 ms |

### 3.4 Chứng minh Offline, On-Device & LID 2 chiều

- **100% Offline:** Toàn bộ benchmark chạy với `HF_HUB_OFFLINE=1`, không gọi mạng khi vận hành.
- **Tài nguyên biên:** ASR của Version A chiếm `258 MB` trên đĩa (bỏ hẳn KenLM 1.36 GB), Peak RSS `1.42 GB` (A) / `1.03 GB` (B greedy), CPU `RTF = 0.111` trên Apple M1 (nhanh hơn gần gấp đôi D80 `0.196`).
- **Trạng thái Raspberry Pi 5:** Bộ triển khai nằm tại [`deploy/pi5/`](deploy/pi5/README.md). Baseline D80 đã chạy thực tế trên CPU Pi 5 (`11.8 s` p50, `RTF 1.04`, tối ưu xuống `4.07 s` qua T0–T3). Đo Version A/B trên Pi 5 là bước tiếp theo.
- **LID song song (`exp_lid_bench.json`, 600 câu):** `faster-whisper tiny` int8 đạt độ chính xác `{vi, en}` **93.5%** (`T=2.0s`) và **97.0%** (`T=3.0s`, `98%` trên `zalo_100`) với latency p50 `284–287 ms` (`0 ms` cộng thêm vào `e2s` khi chạy song song).

### 3.5 Harness thời gian thực 1× (`screen22`, `exp_realtime_screen22.json`)

Khi nạp audio đúng nhịp **1× real-time** (`docs/investigations/2026-12-08-realtime-harness/run_realtime_bench.py`), việc xử lý ASR/MT song song lúc người dùng đang nói cho thấy lợi thế độ trễ thực sự của Version B:

| Chỉ số | Version A (Offline) | Version B (Streaming) | Chênh lệch ghép cặp (`B − A`, 95% CI) |
|---|---:|---:|---:|
| **WERn / BLEU / chrF** | **0.1079** / **20.24** / **54.02** | 0.1248 / 18.29 / 50.84 | — |
| **Signed `e2s` p50** (`first_audio − speech_end`) | +681.1 ms | **−3907.4 ms** | **−4283.8 ms** `[-6833.7, −3277.3]` |
| **Signed `e2s` p95** | 899.5 ms | **529.4 ms** | — |
| **Phát audio trước `speech_end`** | 0 / 22 (0.0%) | **20 / 22 (90.9%)** | Dẫn trước **4588.5 ms** ở p50 (`gate_300ms_pass: true`) |
| **Tail latency p50 / p95** | 750.5 / 1074.9 ms | **668.7 / 1036.8 ms** | −46.2 ms `[-88.3, +39.7]` |
| **First audio từ `speech_start` p50** | 10993.2 ms | **6482.3 ms** | — |

### 3.6 Tổng hợp toàn bộ thông số 2 Mode (Tham số, Chất lượng, Nhiễu & Tài nguyên)

| Hạng mục | Version A — Offline (Mặc định, D100) | Version B — Streaming (Tùy chọn) |
|---|---|---|
| **Tham số VAD** | Silero (`threshold=0.5`, `min_silence=450 ms`, `pad=30 ms`) | Silero (`threshold=0.5`, `min_silence=700 ms`, `pad=150 ms`) |
| **Model & Tham số ASR** | `gipformer1.5-68M-rnnt` (non-causal, `greedy_search`, `threads=4`) | `Zipformer-30M-Streaming-6000h` (`chunk-16`, `modified_beam_search`, `beam=4`, `min_emit_words=4`, `threads=4`) |
| **Model & Tham số MT** | `EnViT5` CT2 `int8` (`intra_threads=2`, `max_length_ratio=3.0`, batch) | `EnViT5` CT2 `int8` + `LA-2` (`local_agreement=true`, `min_commit_words=3`) |
| **Model & Tham số TTS** | Piper (`en_US-lessac-medium` / `vi_VN-vais1000-medium`, `sentence_chunking=true`) | Giống A |
| **Tập sạch (`fleurs_200`)** | **WERn 0.0938**, **BLEU 20.13**, **COMET 0.7843**, UTMOS 4.34 | WERn 0.1203, BLEU 17.70, COMET 0.7471, UTMOS 4.34 |
| **Chịu nhiễu (`fleurs50` @ 10/5/0 dB)** | BLEU **23.19 / 22.94 / 19.63**, COMET **0.786 / 0.774 / 0.733**, 0/50 rỗng | BLEU 18.16 / 16.40 / 15.76, COMET 0.736 / 0.711 / 0.681, 1/50 rỗng @ 0 dB |
| **VAD nhiễu nền (`esc50_noise_40`)** | 3 / 40 (`0.075`, ~0.9 lần/phút) | 3 / 40 (`0.075`, ~0.9 lần/phút) |
| **Ngoài miền (`zalo_100` / `vietmed_100`)** | WERn **0.1806** / **0.0520** | WERn 0.2910 / 0.0757 |
| **Real-Time `signed_e2s` p50 (`screen22`)** | +681.1 ms (0% trước khi dứt câu) | **−3907.4 ms** (90.9% trước khi dứt câu) |
| **Dung lượng & CPU** | ASR 258 MB, Peak RSS 1.42 GB, **RTF 0.111** | ASR **50.8 MB**, Peak RSS 1.03 GB\*, RTF 0.407 |

### 3.7 So sánh các hệ thống Speech-to-Speech (S2ST) Offline (`vi → en`)

So sánh trực tiếp các hệ thống dịch nói-sang-nói hoàn chỉnh (gồm các pipeline đo trong repo trên `fleurs_vi_en_200` và các mô hình E2E S2ST / đa phương thức mã nguồn mở):

| Hệ thống / Mô hình | Kiến trúc | Tổng Params / Đĩa | Chất lượng S2ST `vi→en` | Khả năng chạy CPU biên (`RTF` / RAM) |
|---|---|---:|---|---|
| **OneVoice Version A** (`Gipformer1.5 + EnViT5 int8 + Piper`, **Mặc định**) | Modular Cascade | ~403M / **~580 MB** | **BLEU 20.13**, **COMET 0.7843**, WERn 0.0938 | ✅ **RTF 0.111**, Peak RSS 1.42 GB (CPU M1) |
| **OneVoice Version B** (`Zipformer-30M + EnViT5 LA-2 + Piper`) | Streaming Cascade | ~365M / **~375 MB** | BLEU 17.70 (`18.29` screen22), COMET 0.7471 | ✅ **RTF 0.407**, `signed_e2s` −3.91 s (real-time) |
| **OneVoice D80** (`wav2vec2 + KenLM + EnViT5 + Piper`) | Modular Cascade | ~430M / ~2.7 GB | BLEU 17.51, COMET 0.7545, WERn 0.1373 | ⚠️ RTF 0.196 (M1), 11.8 s p50 trên CPU Pi 5 |
| `PhoWhisper-large + EnViT5 + Piper` (D83) | Modular Cascade | ~1.8B / ~4.0 GB | BLEU 20.26, COMET 0.7907, WERn 0.0912 | ❌ **RTF 1.078** (chậm hơn thời gian thực trên M1) |
| `whisper-large-v3-turbo + EnViT5 + Piper` | Modular Cascade | ~1.1B / ~2.5 GB | BLEU 17.14, COMET 0.7602, WERn 0.0981 | ❌ **RTF 0.880** (quá nặng cho CPU Pi 5) |
| `whisper-base + M2M100 + Piper` | Modular Cascade | ~550M / ~1.9 GB | BLEU 3.57, COMET 0.4730, WERn 0.4316 | ❌ **RTF 0.683**, chất lượng không đạt |
| **SeamlessM4T Medium** (`facebook/seamless-m4t-medium`) | Direct E2E S2ST | 1.2B / ~6.4 GB | Hỗ trợ sẵn `vi↔en` (CC-BY-NC-4.0) | ❌ Cần >4–6 GB RAM; quá chậm trên CPU biên |
| **SeamlessM4T v2 Large** (`facebook/seamless-m4t-v2-large`) | Direct E2E (UnitY2) | 2.3B / ~10.7 GB | S2ST `vi↔en` mạnh (CC-BY-NC-4.0) | ❌ Cần 5–10+ GB RAM; đòi hỏi GPU |
| **Qwen2.5-Omni** (`3B` / `7B`) | E2E Thinker-Talker | ~5B–11B tổng | Đa ngôn ngữ (Whisper + Qwen2.5, Apache 2.0) | ❌ Mức GPU; không chạy được trên CPU Pi 5 |
| **MiniCPM-o** (`2.6` / `4.5`) | E2E Full-Duplex | 8B–9B | Mạnh En/Zh; có thể thích nghi | ❌ Mức GPU/NPU; không chạy được trên CPU Pi 5 |
| **Translatotron 2** (research / ESPnet) | Direct Speech-to-Spec | ~100M–500M | Phải tự huấn luyện cặp `vi↔en` | ⚠️ Không có checkpoint `vi↔en` sẵn |

> **Vì sao cascade mô-đun thắng trên CPU biên:** Các mô hình E2E nguyên khối (`1.2B–11B`) vượt quá ngân sách RAM và độ trễ của CPU Raspberry Pi 5, còn cascade dùng ASR lớn (`PhoWhisper-large`, `whisper-large-v3-turbo`) không theo kịp thời gian thực (`RTF > 0.88`). Ghép `Gipformer1.5-68M` với `EnViT5 CT2 int8` (~264 MB, vượt `NLLB-600M` +2.9 BLEU và `Argos` +0.14 COMET ở tầng MT) giúp đạt `BLEU > 20`, `COMET > 0.78` ở `RTF 0.111`.

---

## 4. Live Web Demo (Host lên Web & Docker)

Dự án đi kèm **Gradio Web Demo** ([`scripts/demo_app.py`](scripts/demo_app.py)) hỗ trợ host trực tiếp trên web, chạy qua Docker hoặc deploy lên Hugging Face Spaces (Docker SDK, cổng `7860`).

**Tính năng nổi bật:**
- **Thu Micro / Upload WAV / Chọn câu mẫu:** Ghi âm trực tiếp, tải lên file WAV hoặc chọn nhanh câu mẫu từ corpus.
- **Trộn nhiễu `src + noise`:** Thử trực tiếp các loại nhiễu phổ biến (**Tiếng quạt / Fan Noise**, **Tiếng rè mic / Mic Static & Hum**, **White Noise**, **Tiếng còi xe / Car Horn & Traffic**, **Tiếng ồn nhà xưởng / Factory Noise**) ở các mức **Clean / 15 dB / 10 dB / 5 dB / 0 dB**.
- **Hiển thị văn bản nhận diện dưới mỗi ngôn ngữ:**
  - Cột **Source**: Phát lại audio đã trộn noise + ô **Recognized Source Text (ASR)** ngay bên dưới.
  - Cột **Target**: Phát audio dịch đầu ra (TTS) + ô **Translated Target Text (MT)** ngay bên dưới, kèm thông số `e2s` và `RTF`.

### Chạy trực tiếp (hoặc tạo link web công khai)

```bash
# Chạy web server tại http://localhost:7860
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Tạo link web *.gradio.live công khai để chia sẻ nhanh
.venv/bin/python scripts/demo_app.py --share --offline
```

### Chạy bằng Docker (Deploy lên Web / Server)

```bash
docker build -t onevoice-demo .

# Mount model và cache để chạy 100% offline
docker run --rm -p 7860:7860 \
  -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

Truy cập `http://localhost:7860` (hoặc deploy container lên Cloud VM / Hugging Face Spaces Docker SDK).

---

## 5. Cài đặt & Chạy Benchmark

Yêu cầu: Python 3.11, [uv](https://docs.astral.sh/uv/), git, ~10 GB dung lượng trống.

### 5.1 Môi trường

```bash
git clone https://github.com/chispham258/OneVoiceDemo.git
cd OneVoiceDemo
uv sync --python 3.11 --extra dev --extra mt --extra tts-piper --extra vad --extra corpus

# Môi trường sherpa-onnx riêng cho Gipformer / Zipformer ASR
uv venv .venv-sherpa --python 3.11
uv pip install --python .venv-sherpa/bin/python sherpa-onnx huggingface_hub sentencepiece

# Tùy chọn: Gradio cho web demo, COMET cho đánh giá
uv pip install --python .venv/bin/python gradio soundfile
```

### 5.2 Tải Model (không lưu trong git)

```bash
# Gipformer1.5-68M (Version A) & EnViT5
uv run python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("g-group-ai-lab/gipformer1.5-68M-rnnt", "VietAI/envit5-translation"):
    print(repo, snapshot_download(repo))
PY

# Chuyển EnViT5 sang CTranslate2 int8 (mặc định cho Version A/B)
uv run python scripts/convert_envit5_to_ct2.py --quantization int8 --out models/envit5-ct2-int8

# Giọng Piper (→ ~/.cache/onevoice/piper)
for v in en_US-lessac-medium vi_VN-vais1000-medium; do
  uv run python scripts/fetch_piper_voice.py "$v"
done
```

### 5.3 Dựng Corpus & Chạy CLI

```bash
# Dựng lại tập FLEURS 200 câu (deterministic)
uv run python -c "from onevoice.corpus import build_refs; \
build_refs('corpora/fleurs_vi_en_200', src_lang='vi', tgt_lang='en', limit=200, seed=0)"

# Smoke test 1 câu với Version A
.venv/bin/python scripts/smoke_async.py \
  --config configs/full_vi_en_gipformer.yaml \
  --refs corpora/fleurs_vi_en_200/refs_1utt.jsonl \
  --out runs/smoke_gipformer \
  --asr-model gipformer

# Chạy full 200 câu và so sánh 2 run
uv run python -m scripts.bench_device --skip-verify \
  --config configs/full_vi_en_gipformer.yaml --out runs/gipformer_200
uv run python -m scripts.compare_runs runs/A runs/B
```

---

## 6. Cấu trúc thư mục & Phát triển

| Thư mục / File | Nội dung |
|---|---|
| `src/onevoice/` | Core framework: `components/`, `async_pipeline.py`, `eval/` (D5: không import model) |
| `configs/` | Các file cấu hình YAML (`full_vi_en_gipformer.yaml`, `full_vi_en_zipformer_streaming.yaml`, …) |
| `scripts/` | `demo_app.py` (Web UI), `bench_device.py`, `smoke_async.py`, `compare_runs.py`, `phase_gate.py` |
| `deploy/pi5/` | Bộ cài đặt & khóa hash model cho Raspberry Pi 5 |
| `corpora/` | Manifest FLEURS (`refs_1utt.jsonl`, `refs_screen22.jsonl`, `refs.jsonl`) |
| `docs/` | `KNOWLEDGE.md` (sổ quyết định), `PROPOSAL_GIPFORMER_OFFLINE_STREAMING.md`, `investigations/` |
| `Dockerfile` | Docker image để host live web demo |

### Kiểm tra chất lượng code

```bash
uv run ruff check .
uv run pytest -m "not slow"
uv run python scripts/phase_gate.py 0
```
