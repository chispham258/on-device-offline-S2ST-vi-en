# Báo cáo `en → vi` Streaming E2E (`fleurs_en_vi_200`, Apple M1 CPU)

Ngày: 2026-12-19 | Môi trường đo: Apple M1 (CPU), `HF_HUB_OFFLINE=1` | Dữ liệu: `docs/investigations/2026-12-19-en-vi-streaming/exp_en_vi_streaming.json`

## 1. Nguyên nhân `streaming-zipformer-en` bị rỗng 126/200 câu & Cách sửa

Kiểm tra trực tiếp 5 câu đầu của `fleurs_en_vi_200` cho thấy audio FLEURS tiếng Anh có biên độ rất nhỏ (`peak 0.003–0.015`, `rms 0.0004–0.0012`, ~`-60 dBFS`), rơi dưới ngưỡng kích hoạt fbank của `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`.

Đã bổ sung causal Automatic Gain Control (`auto_gain: true`, `target_rms=0.08`, `max_gain=60.0`) vào `GipformerASR` (`src/onevoice/components/gipformer_asr.py`):

| Cấu hình ASR (`fleurs_en_vi_200`, N=200) | `empty` ↓ | `WERn` ↓ | `CERn` ↓ | `lat_p50` (ms) | `RTF_p50` ↓ |
|---|---:|---:|---:|---:|---:|
| `zipformer_en_stream_int8_beam4` (không AGC, D101) | 126/200 | 0.7482 | 0.7148 | 716.1 | 0.0776 |
| **`en_vi_zipformer_stream_int8_beam4_agc`** (có AGC) | **0/200** | **0.2119** | **0.1049** | 872.3 | **0.0890** |

## 2. Full 4-Stage E2E Fast-Feed (`fleurs_en_vi_200`, N=200)

Pipeline: `SileroVAD(700/150ms) → ASR → EnViT5(CT2 int8, LA-2, min_commit_words=3) → Piper(vi_VN-vais1000-medium)`.

| Arm | `ok / empty` | `WERn` ↓ | `CERn` ↓ | `BLEU` ↑ | `chrF++` ↑ | `TER` ↓ | `Term-Acc` ↑ | `e2s` p50 (N=22) | `RTF` p50 (N=22) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en_vi_zipformer_streaming_agc` (`full_en_vi_zipformer_streaming.yaml`) | **200/200 / 0** | 0.2399 | 0.1341 | **26.85** | 46.63 | 57.28 | 0.2319 | **872.5 ms** | 0.2863 |
| `en_vi_faster_whisper_base_en_streaming` (`full_en_vi_faster_whisper_streaming.yaml`) | **200/200 / 0** | **0.1937** | **0.1094** | 26.17 | **47.80** | **56.69** | **0.8841** | 1674.3 ms | **0.2620** |
| *Tham chiếu Offline `base.en` (D101)* | *200/200 / 0* | *0.1174* | *0.0639* | *30.23* | *50.28* | *50.76* | *0.8406* | *1132.2 ms* | *0.1395* |

## 3. Real-Time 1.0× Paced Harness (12 câu đầu `fleurs_en_vi_200`)

| Arm | `WERn` ↓ | `BLEU` ↑ | `signed_e2s` p50 ↓ | `signed_e2s` p95 ↓ | Phát trước `speech_end` | `tail_latency` p50 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `en_vi_faster_whisper_base_en_offline` | **0.1019** | **29.91** | +1349.5 ms | +2207.9 ms | 0/12 (0.0%) | 1447.5 ms |
| **`en_vi_zipformer_streaming_agc`** | 0.2000 | 28.20 | **−1311.5 ms** | **+1060.4 ms** | **7/12 (58.3%)** | **887.2 ms** |
| `en_vi_faster_whisper_base_en_streaming` | 0.1660 | 24.26 | +1295.5 ms | +2682.5 ms | 1/12 (8.3%) | 1674.9 ms |

## 4. Kết luận

- **`en_vi_zipformer_streaming_agc` thắng rõ về streaming:** `auto_gain: true` xóa sạch lỗi rỗng (`126/200 → 0/200`), đạt `BLEU 26.85` (N=200) và phát âm thanh **trước khi người nói dứt câu 1.31 s** ở p50 (`58.3%` số câu).
- **`en_vi_faster_whisper_base_en_streaming` không phù hợp làm streaming:** do cửa sổ chunk 5 s khiến partial đến muộn (`8.3%` trước `speech_end`, `signed_e2s +1295.5 ms` gần như không nhanh hơn offline `+1349.5 ms` nhưng mất `-3.8` đến `-5.6` BLEU). Khi cần chất lượng/thuật ngữ (`Term-Acc 0.8406`), dùng bản **offline `base.en` (`D101`)**.
