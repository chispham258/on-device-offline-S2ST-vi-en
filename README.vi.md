# OneVoice — Hệ thống Dịch Nói-sang-Nói Offline Trên Thiết Bị Biên (`vi ↔ en`)

**Ngôn ngữ:** [English](README.md) | **Tiếng Việt**

**100% Offline** · **Pi 5 CPU `RTF 0.258`** · **Streaming `−3.38 s` trước khi dứt câu** · **2 chiều `vi ↔ en` Auto-LID**

**OneVoice** là hệ thống **Speech-to-Speech Translation (S2ST)** hai chiều **Việt ↔ Anh**, chạy hoàn toàn offline và ưu tiên CPU cho thiết bị biên (**Raspberry Pi 5 16 GB**, **Apple M1**, **NVIDIA Jetson Orin**). Hỗ trợ **Chế độ Offline** (chính xác nhất) và **Chế độ Streaming** (phát tiếng trước khi người nói dứt câu).

---

## 1. Kiến trúc hệ thống

![Kiến trúc hệ thống OneVoice](assets/architecture.svg)

- **Hợp đồng Streaming thống nhất:** Mọi tầng dùng chung `push() / flush() / reset()` qua [`async_pipeline.py`](src/onevoice/async_pipeline.py); tầng đánh giá [`eval/`](src/onevoice/eval/) tách biệt hoàn toàn khỏi code model.
- **Auto-LID song song (`WhisperLID`):** `faster-whisper tiny` int8 nhận diện `{vi, en}` trên `2.0 s` đầu chạy song song (`93.5–98%` chính xác, `0 ms` overhead vào `e2s`).
- **Kiến trúc Dual-Mode:** **Offline** (`Gipformer1.5-68M` / `Faster-Whisper base.en`) và **Streaming** (`Zipformer-30M` / `Zipformer-EN + Causal AGC` kèm `EnViT5 CT2 int8 + Local Agreement-2`).

---

## 2. Kết quả thực nghiệm

Toàn bộ benchmark chạy **100% offline** (`HF_HUB_OFFLINE=1`) trên tập **FLEURS** (`full200` = 200 câu).

### 2.1 Raspberry Pi 5 (16 GB CPU)

![Kết quả trên Raspberry Pi 5 16 GB](assets/pi5_benchmark.svg)

- **`vi → en` Nạp thời gian thực 1.0×:** Streaming phát tiếng **sớm hơn Offline 5.52 s** ở trung vị ghép cặp (`−3.38 s` vs `+2.31 s`, `77%` trước `speech_end`), trong khi Offline tiết kiệm CPU gấp **3.7×** (`RTF 0.258` vs `0.966`) và đạt chất lượng cao hơn (`BLEU 19.64`, `WERn 9.38%`).
- **`en → vi` Fast-Feed:** `Zipformer INT8` đạt `RTF 0.287` (`BLEU 29.96`), còn `Faster-Whisper base.en` đạt `WERn 11.99%` (`BLEU 29.99`, `RTF 0.526`).

<details>
<summary>Xem bảng số liệu chi tiết Raspberry Pi 5 &amp; Apple M1</summary>

#### Raspberry Pi 5 16 GB (`vi → en` 1.0× Real-Time Paced, N=200)

| Chỉ số | Offline (`Gipformer1.5-68M`) | Streaming (`Zipformer-30M + LA-2`) |
|---|---:|---:|
| Thành công / WERn ↓ / BLEU ↑ | 200/200 / **9.38%** / **19.64** | 200/200 / 12.04% / 18.00 |
| Signed `e2s` p50 / p95 | +2.31 s / +3.77 s | **−3.38 s** / **+2.35 s** |
| Phát tiếng trước `speech_end` | 0 / 200 (0%) | **154 / 200 (77%)** |
| Tail latency p50 / Fast-feed `RTF` p50 | **2.68 s** / **0.258** | 3.86 s / 0.966 |

#### Raspberry Pi 5 16 GB (`en → vi` Fast-Feed, N=200)

| Cấu hình | Thành công | WERn ↓ | BLEU ↑ | `e2s` p50 ↓ | `RTF` p50 ↓ |
|---|---:|---:|---:|---:|---:|
| **Zipformer INT8** (`full_en_vi_gipformer.yaml`) | 200/200 | 18.45% | 29.96 | **2.15 s** | **0.287** |
| **Faster-Whisper `base.en`** (`full_en_vi_faster_whisper.yaml`) | 200/200 | **11.99%** | **29.99** | 4.14 s | 0.526 |

#### Tham chiếu Apple M1 (`vi ↔ en`, `full200` + OOD + LID)

| Chiều &amp; Chế độ | `ok / rỗng` | WERn ↓ | BLEU ↑ | COMET ↑ | `e2s` p50 | `RTF` p50 |
|---|---:|---:|---:|---:|---:|---:|
| `vi → en` **Offline** (`Gipformer1.5-68M`) | 200/200 / 0 | **0.0938** | **20.13** | **0.7843** | **1021 ms** | **0.111** |
| `vi → en` **Streaming** (`Zipformer-30M + LA-2`) | 200/200 / 0 | 0.1203 | 17.70 | 0.7471 | −3907 ms\* | 0.407 |
| `en → vi` **Offline** (`Faster-Whisper base.en`) | 200/200 / 0 | **0.1174** | 30.23 | **0.8120** | 1132 ms | 0.1395 |
| `en → vi` **Offline** (`Zipformer INT8`) | 200/200 / 0 | 0.1834 | **30.48** | 0.7922 | **578 ms** | **0.0736** |
| `en → vi` **Streaming** (`Zipformer-EN + Causal AGC`) | 200/200 / 0 | 0.2399 | 26.85 | — | −1312 ms\* | 0.286 |

\* `signed_e2s` p50 khi nạp 1.0× real-time (`90.9%` trước `speech_end` cho `vi→en` trên N=22; `58.3%` cho `en→vi` trên N=12). OOD `zalo_100` WERn: `0.1806` (Offline) vs `0.2910` (Streaming); `vietmed_100`: `0.0520` vs `0.0757`. Auto-LID `WhisperLID` (`tiny` int8): `93.5%` (`2.0 s`) / `97.0%` (`3.0 s`, `98%` trên `zalo_100`) ở `284 ms` p50.

</details>

### 2.2 Độ bền với nhiễu (ESC-50)

![Đường cong chịu nhiễu ESC-50](assets/noise_curve.svg)

Offline (`Gipformer1.5`) giữ `COMET > 0.77` ở `5 dB` SNR và đạt `0/50` câu rỗng ngay cả ở `0 dB`; tỉ lệ kích hoạt nhầm của VAD trên clip chỉ nhiễu là `0.075` (`3/40` clip).

### 2.3 So sánh với các hệ thống S2ST Offline khác

![So sánh các hệ thống S2ST Offline](assets/s2st_comparison.svg)

OneVoice đạt điểm tối ưu cho CPU biên (`~580 MB` Offline, `BLEU 20.13`, `Pi 5 RTF 0.258`), trong khi các cascade dùng ASR lớn (`PhoWhisper-large`, `whisper-large-v3-turbo`) không theo kịp thời gian thực trên M1 (`RTF 0.88–1.08`) và các mô hình E2E nguyên khối (`SeamlessM4T`, `Qwen2.5-Omni`, `MiniCPM-o`) đòi hỏi RAM/GPU lớn.

---

## 3. Live Web Demo & Docker

Repo tích hợp sẵn 2 giao diện web tại cổng `7860`:
- **FastAPI + React Web App** ([`scripts/mt_web_app.py`](scripts/mt_web_app.py) + [`web/`](web/)) — entrypoint mặc định của Docker, hỗ trợ S2ST WebSocket real-time & MT.
- **Gradio Noise Playground** ([`scripts/demo_app.py`](scripts/demo_app.py)) — demo `vi ↔ en` Auto-LID kèm trộn nhiễu `src + noise` (`Clean`, `Fan`, `Mic Static`, `White`, `Car Horn`, `Factory`) và hiển thị text ASR/MT bên dưới mỗi audio.

```bash
# Chạy Gradio Noise Playground trên máy
.venv/bin/python scripts/demo_app.py --host 0.0.0.0 --port 7860 --offline

# Hoặc build và chạy bằng Docker
docker build -t onevoice-demo .
docker run --rm -p 7860:7860 -e HF_HUB_OFFLINE=1 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "$HOME/.cache/onevoice:/root/.cache/onevoice:ro" \
  onevoice-demo
```

---

## 4. Cài đặt nhanh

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
<summary>Cấu trúc thư mục</summary>

| Thư mục / File | Mô tả |
|---|---|
| `src/onevoice/` | Core streaming pipeline (`async_pipeline.py`), components (`components/`), tầng đánh giá tách biệt (`eval/`) |
| `configs/` | Cấu hình YAML cho chế độ Offline & Streaming hai chiều `vi ↔ en` |
| `scripts/` | Web demos (`mt_web_app.py`, `demo_app.py`), benchmark (`bench_device.py`, `smoke_async.py`), converters |
| `web/` | Giao diện Vite + React cho `mt_web_app.py` |
| `deploy/pi5/` | Bộ cài đặt và khóa hash model cho Raspberry Pi 5 |
| `corpora/` | Manifest FLEURS tái lập (`refs.jsonl`, `refs.meta.json`) |
| `assets/` | Hình kiến trúc & biểu đồ kết quả SVG |
| `tests/` | Bộ unit test & component test |

</details>
