# OneVoice — Hệ thống Dịch Nói-sang-Nói Offline Trên Thiết Bị Biên (`vi ↔ en`)

**Ngôn ngữ:** [English](README.md) | **Tiếng Việt**

**OneVoice** là hệ thống **Speech-to-Speech Translation (S2ST)** hai chiều **Việt ↔ Anh (`vi ↔ en`)** chạy **100% offline, ưu tiên CPU (CPU-first)**, tối ưu cho thiết bị biên như **Raspberry Pi 5 (16 GB)**, **Apple M1** và **NVIDIA Jetson Orin**.

Hệ thống hỗ trợ 2 chế độ trên cùng một giao diện streaming thống nhất:
- **Chế độ Offline (Mặc định — Chính xác nhất):** `Gipformer1.5-68M` (`vi → en`) / `Faster-Whisper base.en` hoặc `Zipformer INT8` (`en → vi`) + `EnViT5 CT2 int8` + `Piper TTS`.
- **Chế độ Streaming (Độ trễ thấp — Phát tiếng trước khi người nói dứt câu):** `Zipformer-30M` (`vi → en`) / `Zipformer-EN + Causal AGC` (`en → vi`) + `EnViT5 CT2 int8` với **Local Agreement-2 (LA-2)** + `Piper TTS`.

---

## 1. Kiến trúc hệ thống

![Kiến trúc hệ thống OneVoice](assets/architecture.svg)

Mọi thành phần tuân thủ hợp đồng streaming thống nhất (`push()` / `flush()` / `reset()`) qua [`src/onevoice/async_pipeline.py`](src/onevoice/async_pipeline.py). Tầng đánh giá [`src/onevoice/eval/`](src/onevoice/eval/) tách biệt hoàn toàn khỏi code model để tính lại metric mà không cần chạy lại suy luận.

| Tầng | Chế độ Offline (Mặc định) | Chế độ Streaming (Độ trễ thấp) |
|---|---|---|
| **VAD** | Silero (`threshold 0.5`, `min_silence 450 ms`, `pad 30 ms`, ~2 MB) | Silero (`threshold 0.5`, `min_silence 700 ms`, `pad 150 ms`) |
| **Auto-LID** | `WhisperLID` (`faster-whisper tiny` int8, `2.0 s` đầu chạy song song, `0 ms` overhead) | Giống Offline + nút chọn chiều thủ công `vi ↔ en` |
| **ASR (`vi → en`)** | `Gipformer1.5-68M-rnnt` (`sherpa-onnx`, greedy, **258 MB**) | `Zipformer-30M-RNNT-Streaming-6000h` (`chunk-16`, beam 4, **50.8 MB**) |
| **ASR (`en → vi`)** | `faster-whisper base.en` CT2 int8 (**75 MB**) hoặc `Zipformer INT8` (**73.7 MB**) | `streaming-zipformer-en` (`chunk-16` int8, beam 4) + **Causal AGC** (`auto_gain: true`) |
| **MT (`vi ↔ en`)** | `VietAI/envit5-translation` CT2 `int8` (~264 MB, dịch cả câu) | `EnViT5` CT2 `int8` + **Local Agreement-2 (LA-2)** (`min_commit_words=3`) |
| **TTS (`vi ↔ en`)** | Piper ONNX qua `LanguageRouterTTS` (`en_US-lessac-medium`, `vi_VN-vais1000-medium`, ~60 MB/giọng) | Giống Offline |

---

## 2. Kết quả thực nghiệm

Toàn bộ benchmark chạy **100% offline** (`HF_HUB_OFFLINE=1`) trên tập **FLEURS** (`full200` = 200 câu).

### 2.1 Kết quả phần cứng Raspberry Pi 5 (16 GB)

Đo trực tiếp trên **Raspberry Pi 5 16 GB** (`governor=ondemand`, `throttled=0x0`, thuần CPU).

#### `vi → en` Nạp audio thời gian thực 1.0× (N=200)

| Chỉ số | Offline (`Gipformer1.5-68M`) | Streaming (`Zipformer-30M + LA-2`) |
|---|---:|---:|
| **Số câu thành công** | 200 / 200 | 200 / 200 |
| **WERn** ↓ | **9.38%** | 12.04% |
| **BLEU** ↑ | **19.64** | 18.00 |
| **Signed `e2s` p50** (`first_audio − speech_end`) | +2.31 s | **−3.38 s** |
| **Signed `e2s` p95** | +3.77 s | **+2.35 s** |
| **Phát tiếng trước `speech_end`** | 0 / 200 (0%) | **154 / 200 (77%)** |
| **Tail latency p50** (`tts_done − speech_end`) | **2.68 s** | 3.86 s |
| **Fast-feed `pipeline_rtf` p50** ↓ | **0.258** | 0.966 |

> Streaming phát âm thanh **sớm hơn Offline 5.52 s** ở trung vị ghép cặp (95% bootstrap CI: `4.57–6.37 s`), trong khi Offline tiết kiệm CPU gấp **3.7×** (`RTF 0.258`).

#### `en → vi` Fast-Feed (N=200)

| Cấu hình | Thành công | WERn ↓ | BLEU ↑ | `e2s` p50 ↓ | `pipeline_rtf` p50 ↓ |
|---|---|---:|---:|---:|---:|
| **Zipformer INT8** (`full_en_vi_gipformer.yaml`) | 200 / 200 | 18.45% | 29.96 | **2.15 s** | **0.287** |
| **Faster-Whisper `base.en`** (`full_en_vi_faster_whisper.yaml`) | 200 / 200 | **11.99%** | **29.99** | 4.14 s | 0.526 |

> **Ghi chú NPU Hailo-10H:** Các encoder ASR đầy đủ bị lỗi parser DFC 5.4.0; một HEF tách riêng phần frontend của Gipformer chạy được `20.47 ms` p50 trên Hailo-10H của Pi 5 (so với `77.45 ms` ORT CPU) nhưng không đạt tương đương số học với FP32 (`cosine 0.5858`, `L2 7.79`). Vì vậy **CPU** là runtime chuẩn đã kiểm chứng trên Raspberry Pi 5.

### 2.2 Kết quả tham chiếu trên Apple M1 (`vi ↔ en`, Nhiễu, OOD & LID)

#### Tập sạch `vi → en` & `en → vi` (`full200`)

| Chiều & Chế độ | `ok / rỗng` | WERn ↓ | BLEU ↑ | COMET ↑ | `e2s` p50 | `RTF` p50 |
|---|---:|---:|---:|---:|---:|---:|
| `vi → en` **Offline** (`Gipformer1.5-68M`) | 200/200 / 0 | **0.0938** | **20.13** | **0.7843** | **1021 ms** | **0.111** |
| `vi → en` **Streaming** (`Zipformer-30M + LA-2`) | 200/200 / 0 | 0.1203 | 17.70 | 0.7471 | −3907 ms\* | 0.407 |
| `en → vi` **Offline** (`Faster-Whisper base.en`) | 200/200 / 0 | **0.1174** | 30.23 | **0.8120** | 1132 ms | 0.1395 |
| `en → vi` **Offline** (`Zipformer INT8`) | 200/200 / 0 | 0.1834 | **30.48** | 0.7922 | **578 ms** | **0.0736** |
| `en → vi` **Streaming** (`Zipformer-EN + Causal AGC`) | 200/200 / 0 | 0.2399 | 26.85 | — | −1312 ms\* | 0.286 |

\* `signed_e2s` p50 khi nạp 1.0× real-time (`90.9%` phát trước `speech_end` cho `vi → en` trên 22 câu; `58.3%` cho `en → vi` trên 12 câu).

#### Chịu nhiễu, Ngoài miền (OOD) & Auto-LID

- **Đường cong nhiễu ESC-50 (`fleurs50` ghép cặp `sạch → 10 dB → 5 dB → 0 dB`):**
  - **Offline (`vi → en`)** giữ `BLEU 23.72 → 23.19 → 22.94 → 19.63`, `COMET 0.7871 → 0.7856 → 0.7737 → 0.7330`, và **0/50 câu rỗng** ngay cả ở 0 dB.
  - **VAD trên 40 clip chỉ có nhiễu (`esc50_noise_40`):** Tỉ lệ kích hoạt nhầm `3/40` (`0.075`, ~0.9 lần/phút).
- **Ngoài miền (OOD):** Hội thoại `zalo_100` (`WERn 0.1806` Offline vs `0.2910` Streaming); y khoa `vietmed_100` (`WERn 0.0520` vs `0.0757`).
- **Auto-LID song song (`WhisperLID`, 600 câu):** `faster-whisper tiny` int8 đạt **93.5%** (`T=2.0 s`) và **97.0%** (`T=3.0 s`, `98%` trên `zalo_100`) cho `{vi, en}` ở `284–287 ms` p50 (`0 ms` cộng thêm vào `e2s` khi chạy song song).

### 2.3 So sánh với các hệ thống S2ST Offline khác (`vi → en`)

| Hệ thống / Mô hình | Kiến trúc | Tổng Params / Đĩa | Chất lượng `vi→en` | Khả năng chạy CPU biên |
|---|---|---:|---|---|
| **OneVoice Offline** (`Gipformer1.5 + EnViT5 int8 + Piper`) | Modular Cascade | ~403M / **~580 MB** | **BLEU 20.13**, **COMET 0.7843** | ✅ **Pi 5 RTF 0.258** / M1 RTF 0.111 |
| **OneVoice Streaming** (`Zipformer-30M + EnViT5 LA-2 + Piper`) | Streaming Cascade | ~365M / **~375 MB** | BLEU 17.70 (`18.00` Pi 5) | ✅ **Pi 5 `signed_e2s` −3.38 s** |
| `PhoWhisper-large + EnViT5 + Piper` | Modular Cascade | ~1.8B / ~4.0 GB | BLEU 20.26, COMET 0.7907 | ❌ M1 RTF 1.078 (chậm hơn real-time) |
| `whisper-large-v3-turbo + EnViT5 + Piper` | Modular Cascade | ~1.1B / ~2.5 GB | BLEU 17.14, COMET 0.7602 | ❌ M1 RTF 0.880 (quá nặng cho Pi 5) |
| **SeamlessM4T** (`Medium` / `v2-Large`) | Direct E2E S2ST | 1.2B–2.3B / 6.4–10.7 GB | Hỗ trợ sẵn `vi↔en` | ❌ Cần 5–10+ GB RAM; mức GPU |
| **Qwen2.5-Omni** / **MiniCPM-o** | E2E Omni-Modal | 5B–11B tổng | Đa ngôn ngữ | ❌ Mức GPU/NPU; không chạy CPU Pi 5 |

---

## 3. Live Web Demo & Docker

Repo tích hợp sẵn 2 giao diện web chạy tại cổng `7860`:

1. **FastAPI + React Web App** ([`scripts/mt_web_app.py`](scripts/mt_web_app.py) + [`web/`](web/)) — entrypoint mặc định của Docker, hỗ trợ S2ST WebSocket real-time và demo MT.
2. **Gradio Noise Playground** ([`scripts/demo_app.py`](scripts/demo_app.py)) — demo `vi ↔ en` Auto-LID kèm bộ trộn nhiễu `src + noise` (`Clean`, `Fan`, `Mic Static & Hum`, `White Noise`, `Car Horn`, `Factory`) theo từng mức SNR và hiển thị text ASR/MT bên dưới mỗi audio.

```bash
# Chạy Gradio Noise Playground trên máy
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Hoặc build và chạy qua Docker
docker build -t onevoice-demo .
docker run --rm -p 7860:7860 \
  -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

---

## 4. Cài đặt nhanh & Cấu trúc thư mục

```bash
# 1. Cài môi trường (Python 3.11 + uv)
uv sync --python 3.11 --extra dev --extra asr-faster-whisper --extra mt --extra tts-piper --extra vad --extra corpus --extra web
uv venv .venv-sherpa --python 3.11
uv pip install --python .venv-sherpa/bin/python sherpa-onnx huggingface_hub sentencepiece

# 2. Tải model & chuyển EnViT5 sang CTranslate2 int8
uv run python scripts/convert_envit5_to_ct2.py --quantization int8 --out models/envit5-ct2-int8
for v in en_US-lessac-medium vi_VN-vais1000-medium; do
  uv run python scripts/fetch_piper_voice.py "$v"
done

# 3. Chạy unit test & lint
uv run ruff check src scripts tests
uv run pytest -m "not slow"
```

| Thư mục / File | Mô tả |
|---|---|
| `src/onevoice/` | Core pipeline (`async_pipeline.py`), components (`components/`), tầng đánh giá tách biệt (`eval/`) |
| `configs/` | Cấu hình YAML cho chế độ Offline & Streaming hai chiều `vi ↔ en` |
| `scripts/` | Web demos (`mt_web_app.py`, `demo_app.py`), benchmark (`bench_device.py`, `smoke_async.py`), converters |
| `web/` | Giao diện Vite + React cho `mt_web_app.py` |
| `deploy/pi5/` | Bộ cài đặt và khóa hash model cho Raspberry Pi 5 |
| `corpora/` | Manifest FLEURS tái lập (`refs.jsonl`, `refs.meta.json`) |
| `assets/` | Sơ đồ kiến trúc (`architecture.svg`) |
| `tests/` | Bộ unit test & component test |
| `Dockerfile` | Docker image để host web demo |
