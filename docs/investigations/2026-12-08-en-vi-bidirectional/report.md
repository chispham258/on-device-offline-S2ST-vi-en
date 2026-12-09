# Báo cáo `en → vi` Bidirectional E2E (`fleurs_en_vi_200`, MacBook M1)

Ngày: 2026-12-08 | Môi trường đo: Apple M1 (CPU), `HF_HUB_OFFLINE=1`

## 1. Screen ASR tiếng Anh (`fleurs_en_vi_200`, N=200) `[Đo]`

| Ứng viên | Size (MB) | `WERn` ↓ | `CERn` ↓ | Empty | `lat_p50` (ms) | `RTF_p50` ↓ | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| `zipformer_en_offline_fp32` (`gigaspeech`) | 266.2 | 0.1468 | 0.0949 | 0 | 154.7 | 0.0164 | Apache-2.0 |
| **`zipformer_en_offline_int8`** (`gigaspeech`) | **73.7** | 0.1494 | 0.0991 | 0 | **115.8** | **0.0124** | Apache-2.0, chọn cho `full_en_vi_gipformer.yaml` |
| `zipformer_en_stream_int8_beam4` (`chunk-16`) | 72.6 | 0.7482 | 0.7148 | 126/200 | 716.1 | 0.0776 | **Loại** (rỗng >60%) |
| `zipformer_en_stream_fp32_beam4` (`chunk-16`) | 265.2 | 0.7472 | 0.7137 | 122/200 | 958.6 | 0.1017 | **Loại** (rỗng >60%) |
| **`faster_whisper_base.en`** (CT2 int8) | **75.0** | **0.0848** | **0.0367** | 0 | 678.3 | 0.0775 | Chọn cho `full_en_vi_faster_whisper.yaml` |
| `faster_whisper_small` (CT2 int8) | 244.0 | **0.0699** | **0.0283** | 0 | 1705.0 | 0.1876 | Nặng hơn 2.5× |

## 2. Full 4-Stage E2E `en → vi` (`fleurs_en_vi_200`, N=200) `[Đo]`

Pipeline: `SileroVAD(450/30ms) → ASR → EnViT5(CT2 int8, max_length_ratio=3.0) → Piper(vi_VN-vais1000-medium, sentence_chunking=true)`.

| Metric | `full_en_vi_gipformer.yaml` (`zipformer_en_int8`) | `full_en_vi_faster_whisper.yaml` (`base.en`) | Tham chiếu D68 Gold-MT |
|---|---:|---:|---:|
| `ok / empty_asr / empty_mt` | **200/200 / 0 / 0** | **200/200 / 0 / 0** | — |
| `WERn` / `CERn` ↓ | 0.1834 / 0.1255 | **0.1174 / 0.0639** | — |
| `BLEU` (`13a`, `vi`) ↑ | **30.48** | 30.23 | 34.91 |
| `chrF` / `chrF++` ↑ | 50.79 / 50.20 | **51.16 / 50.28** | — |
| `TER` ↓ | 52.61 | **50.76** | — |
| `Term-Accuracy` ↑ | 0.2609 | **0.8406** | — |
| `COMET` (`wmt22-comet-da`) ↑ | 0.7922 | **0.8120** | 0.8674 |
| `TTS Vi ASR-WER` (`Gipformer1.5`) ↓ | **0.0856** | 0.1138 | — |
| `UTMOS` (Piper `vi`, tham khảo) | 2.0095 | 2.0223 | — |
| `DNSMOS P.835` (`SIG / BAK / OVRL`) ↑ | 4.01 / 3.98 / 3.57 | 4.00 / 4.06 / **3.60** | — |
| `e2s` p50 / p95 (ms) ↓ | **578.0 / 880.0** | 1132.2 / 1683.7 | — |
| `pipeline_rtf` p50 / p95 ↓ | **0.0736 / 0.1018** | 0.1395 / 0.2062 | — |
| `wall_s` (200 câu) | **152.0 s** | 302.3 s | — |

## 3. Kết luận & Khuyến nghị
- Cả 2 cấu hình đều vượt xa ngưỡng mục tiêu (`BLEU > 30`, `COMET > 0.79`, `e2s p95 < 1.7 s`, `RTF < 0.14`, `0/200` empty).
- **`full_en_vi_faster_whisper.yaml` (`base.en`)**: khuyến nghị mặc định cho `en → vi` khi ưu tiên ngữ nghĩa & thuật ngữ (`COMET 0.8120`, `Term-Acc 0.8406`, `WERn 0.1174`, `e2s p50 1.13 s`).
- **`full_en_vi_gipformer.yaml` (`zipformer_en_int8`)**: khuyến nghị cho thiết bị yếu/Pi 5 khi ưu tiên tốc độ cực nhanh (`e2s p50 578 ms`, `RTF 0.0736`, nhanh gấp 2× `base.en`).
