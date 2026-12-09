# Proposal — Kiến trúc S2ST Dual-mode: Gipformer Offline & Zipformer Streaming

**Ngày:** 2026-12-08
**Nhánh:** `feat/streaming-chunkformer-la2` (chưa commit)
**Trạng thái:** Version A đã được owner duyệt làm mặc định `vi → en` (**D100**, 2026-12-08).
**Phạm vi:** Dịch nói-sang-nói offline `vi → en` (mở rộng `vi ↔ en`), host đo: Apple M1 16 GB (CPU).
**Kế thừa:** [`TECHNICAL_PROPOSAL.md`](TECHNICAL_PROPOSAL.md) (D1–D99, baseline D80 `wav2vec2 + KenLM`). Tài liệu này đề xuất **thay tầng ASR** và bổ sung **chế độ streaming**.

> **Quy ước bằng chứng:** `[Đo]` = đo trên Mac M1 trong repo, có file kết quả. `[Suy ra]` = tính từ số đo. `[Giả thuyết]` = chưa đo. Chưa có số nào đo trên Raspberry Pi 5 cho 2 kiến trúc mới.

---

## 1. Tóm tắt điều hành

Đề xuất kiến trúc **Dual-mode `GipformerASR`** (một component, hai chế độ, cùng `sherpa-onnx` C++):

- **Version A — Offline (khuyến nghị làm mặc định):** `Silero VAD → Gipformer1.5-68M RNN-T → EnViT5 CT2 int8 → Piper`.
- **Version B — Streaming (chế độ độ trễ thấp, cần thêm đo thời gian thực):** `Silero VAD → Zipformer-30M-Streaming RNN-T (chunk-16, beam 4) → EnViT5 CT2 int8 + Local Agreement (LA-2) → Piper`.

**Kết quả chính trên `fleurs_vi_en_200` (200 câu, full 4 tầng) `[Đo]`:**

| Hệ thống | WERn ↓ | BLEU ↑ | COMET ↑ | `e2s` p50 ↓ | `pipeline_rtf` p50 ↓ | Output rỗng |
|---|---:|---:|---:|---:|---:|---:|
| Baseline D80 (`wav2vec2 + KenLM`, từ `TECHNICAL_PROPOSAL.md`) | 0.1373 | 17.51 | 0.7545 | 2275 ms | 0.196 | 0/200 |
| **A — `gipformer_offline`** | **0.0938** | **20.13** | **0.7843** | **1021 ms** | **0.111** | 0/200 |
| B — `zipformer_streaming` | 0.1203 | 17.70 | 0.7471 | 1314 ms\* | 0.407 | 0/200 |
| Trần MT (EnViT5 trên transcript chuẩn) | — | 23.86 | 0.8322 | — | — | — |

\* `e2s` của streaming bị **đo bi quan** do harness nạp audio nhanh hơn thời gian thực (xem §7.1).

**Kết luận ngắn:**
1. **Version A vượt baseline D80 trên mọi trục**: BLEU +2.62, COMET +0.030, WERn −32%, `e2s` p50 −55% `[Suy ra]` (lưu ý: khác run và khác cấu hình MT/VAD, chưa có paired CI — §7.4). Lần đầu tiên dự án đạt cả mục tiêu `BLEU > 20` và `COMET > 0.75` với RTF thấp.
2. **Version B nhỏ nhất (ASR 50.8 MB)** và theo kịp thời gian thực (RTF 0.41), nhưng kém A **−2.43 BLEU / −0.037 COMET**. Toàn bộ khoảng cách này đến từ ASR streaming 30M (causal), **không** đến từ LA-2 (đã chứng minh mất 0.0 BLEU — §5.5).
3. **Muốn giao tiếp được phải làm 2 chiều `vi ↔ en`.** VAD, MT, TTS đã sẵn 2 chiều; chỉ thiếu ASR tiếng Anh + bước LID. LID `faster-whisper tiny` tốn ~283 ms nhưng **0 ms** thêm vào `e2s` nếu chạy song song (§3.5, §5.6).

---

## 2. Bài toán & mục tiêu

| Chỉ tiêu | Ngưỡng (từ `TECHNICAL_PROPOSAL.md` §2.2) |
|---|---|
| WERn | `< 0.15` |
| BLEU | `> 20` |
| COMET (`wmt22-comet-da`) | `> 0.75` |
| `pipeline_rtf` p50 | `< 0.60` |
| `end_to_speech_ms` | `1500 ms` mục tiêu, `2000 ms` ngưỡng phạt |
| Output rỗng / lỗi | `0` |
| Vận hành | 100% offline, CPU-first (Pi 5), sau đó Jetson Orin |

Vấn đề của baseline D80: 98.6% khoảng cách BLEU tới trần MT đến từ lỗi ASR (D81), và `e2s` p50 2.3 s trên Mac (Pi 5 tối ưu xong vẫn 4.07 s). → **Đòn bẩy lớn nhất là ASR.**

---

## 3. Kiến trúc

### 3.1 Pipeline chung

```mermaid
flowchart LR
  A["Mic / WAV 16 kHz"] --> B["Silero VAD + LookbackBuffer"]
  B -->|"vad_queue"| C["GipformerASR (sherpa-onnx)"]
  C -->|"asr_queue"| D["EnViT5 CT2 int8"]
  D -->|"mt_queue"| E["LanguageRouterTTS (Piper vi / en)"]
  E --> F["RunRecord JSONL + WAV"]
  F -.->|"D5: tách biệt"| G["Evaluator: Group A + B metrics"]
```

Driver: [`async_pipeline.py`](../src/onevoice/async_pipeline.py). Mọi component theo hợp đồng `push() / flush() / reset()` (D6). Evaluator không import model (D5), metric nặng import lười (D7). `sherpa-onnx` nằm trong `.venv-sherpa` riêng (D64).

### 3.2 Version A — Offline ([`full_vi_en_gipformer.yaml`](../configs/full_vi_en_gipformer.yaml))

| Tầng | Lựa chọn | Tham số | Kích thước |
|---|---|---|---|
| VAD | Silero | `threshold 0.5`, `min_silence 450 ms`, `pad 30 ms` | ~2 MB |
| ASR | `g-group-ai-lab/gipformer1.5-68M-rnnt` (Zipformer RNN-T, non-causal) | `OfflineRecognizer`, `greedy_search`, 4 threads | 258 MB (ONNX fp32) |
| MT | `VietAI/envit5-translation` | CT2 `int8`, `intra_threads 2`, `max_length_ratio 3.0` | ~264 MB |
| TTS | Piper qua `LanguageRouterTTS` | `en_US-lessac-medium` / `vi_VN-vais1000-medium`, `sentence_chunking` | ~60 MB/giọng |

Luồng: ASR buffer audio đến `flush()` (khi VAD báo hết câu) → giải mã 1 lần → MT → TTS. Đơn giản, chính xác nhất, chi phí CPU thấp nhất.

### 3.3 Version B — Streaming ([`full_vi_en_zipformer_streaming.yaml`](../configs/full_vi_en_zipformer_streaming.yaml))

| Tầng | Lựa chọn | Tham số |
|---|---|---|
| VAD | Silero | `min_silence 700 ms`, `pad 150 ms` |
| ASR | `hynt/Zipformer-30M-RNNT-Streaming-6000h` (causal) | `OnlineRecognizer`, `chunk-16-left-128.fp16`, `modified_beam_search`, `max_active_paths 4`, `min_emit_words 4` — **50.8 MB** |
| MT | EnViT5 CT2 int8 + **LA-2** | `local_agreement: true`, `min_commit_words 3` |
| TTS | Piper | như A |

Cơ chế streaming:
- ASR phát partial mỗi khi có thêm ≥ 4 từ mới; luôn giữ lại từ cuối để không cắt đôi từ.
- MT dịch lại mỗi partial; **Local Agreement-2** chỉ commit phần tiền tố giống nhau giữa 2 lần dịch liên tiếp, có `_safe_partial_prefix()` để không cắt giữa subword và không commit dấu `.`/`!`/`?` sớm.
- Phần đã commit được đẩy sang TTS ngay → âm thanh có thể bắt đầu **trước khi người nói dứt câu** (26/200 câu FLEURS ra audio trước `speech_end` `[Đo]`).

### 3.4 Code đã thêm/sửa

| File | Nội dung |
|---|---|
| [`gipformer_asr.py`](../src/onevoice/components/gipformer_asr.py) | `@register("asr", "gipformer")`, offline + online, file ONNX tùy chọn, `min_emit_words` |
| [`t5_mt.py`](../src/onevoice/components/t5_mt.py) | Sửa `_clean()` (rò tag `en:`), thêm `_safe_partial_prefix()` cho LA-2 |
| [`eval/metrics/`](../src/onevoice/eval/metrics/) | Thêm `chrF++`, `TER`, `term_accuracy`, `YAAL`, `vad_false_trigger_rate`, `tts_asr_wer`, `STOI`, `DNSMOS P.835`, `UTMOS`, `NISQA`, `BLASER 2.0` (lazy) |
| `tests/` | `test_gipformer_asr.py`, test LA-2, test metric mới — `923 passed, 17 skipped` `[Đo]` |

### 3.5 Mở rộng 2 chiều `vi ↔ en` (đề xuất)

| Tầng | `vi → en` (hiện có) | `en → vi` (cần thêm) |
|---|---|---|
| VAD | Silero | dùng lại |
| ASR | Gipformer / Zipformer-vi | **ASR tiếng Anh** (ứng viên: `sherpa-onnx` Zipformer-en streaming, `faster-whisper base.en`) — chưa đo |
| MT | EnViT5 (`vi:` prefix) | dùng lại (`en:` prefix; D68: COMET gold 0.8674) |
| TTS | Piper `en` | Piper `vi` (đã có trong router) |

```mermaid
flowchart LR
  V["VAD speech_start"] --> L["LID: whisper-tiny trên T=2 s đầu"]
  V --> R["Buffer audio"]
  L -->|"vi"| A1["ASR vi → MT vi:en → Piper en"]
  L -->|"en"| A2["ASR en → MT en:vi → Piper vi"]
  R --> A1
  R --> A2
```

- **Offline:** chạy LID song song ngay khi có T giây đầu → không cộng vào `e2s` (§5.6).
- **Streaming:** hoặc chờ LID rồi mới mở ASR (trễ khởi đầu `T + 0.28 s`), hoặc chạy song song 2 ASR rồi chọn nhánh (0 ms, tốn gấp đôi CPU ASR).
- Có nút chọn chiều thủ công làm dự phòng khi môi trường ồn (LID kém ở SNR thấp).

---

## 4. Những gì đã thực nghiệm

| # | Thí nghiệm | Tập | Kết quả `[Đo]` | Kết luận |
|---|---|---|---|---|
| 1 | `ChunkFormer-ctc-large-vie` batch | screen22 | WERn 0.1186, BLEU 14.48 | Tốt hơn D80 nhưng thua Gipformer |
| 2 | `ChunkFormer` streaming 16/8 + LA-2 | screen22 | BLEU 16.66, chrF 51.68, 0 flicker | Chạy được, nặng (~450 MB, RTF 0.37–0.58) |
| 3 | SimulMT LA-2 + `target_prefix` (EnViT5) | screen22 | `step4` commit sớm 57%, BLEU 14.52 (offline 13.38) | Giữ LA-2 |
| 4 | **Gipformer1.5-68M** (E1) | screen22 | WERn 0.1079, BLEU 20.36, ASR RTF 0.015 | **GO** |
| 5 | Stress nhiễu + codec (E3) | screen22 | SNR 5 dB: Gipformer 0.1265 vs ChunkFormer 0.1838 vs w2v2+KenLM 0.2226 | Gipformer bền nhất |
| 6 | Khử nhiễu `GTCRN` ONNX | screen22 SNR 5 | WERn tệ hơn | NO-GO |
| 7 | Khôi phục dấu `punct-xlmr` | screen22 | ΔBLEU −0.09 | NO-GO |
| 8 | Khôi phục dấu `vibert-capu` int8 | iwslt_200 / fleurs_200 | +2.52 BLEU (câu dài) / −1.15 (câu ngắn), 24.7 ms | Conditional GO (chỉ hội thoại dài) |
| 9 | ASR streaming `Zipformer-30M` | fleurs/zalo/vietmed | WERn 0.1196 / 0.2945 / 0.0765, 50.8 MB | **GO** cho streaming |
| 10 | Sửa 3 lỗi LA-2 (rò `en:`, cắt subword, commit `.` sớm) | screen22 | BLEU 9.83 → 16.80, rò tag 17/22 → 0/22 | Đã sửa + test |
| 11 | Quét streaming (emit/commit, chunk 16/32/64, greedy/beam) | screen22 | Thắng: chunk-16 + beam 4, BLEU 18.29 | Chốt vào config |
| 12 | Metric nhóm A + B trên Mac (COMET, UTMOS, DNSMOS…) | screen22 | 103 s, 4.52 GB RAM | Chạy được trên M1, không cần Kaggle |
| 13 | **Full multi-dataset E2E** (550 câu × 2 version) | 6 tập | §5.1–5.3 | Xác nhận A > B trên mọi tập |
| 14 | LID `faster-whisper tiny/base` | 600 câu | §5.6 | `tiny`, T = 2–3 s |
| 15 | Hailo-10H cho wav2vec2 encoder | Kaggle DFC 5.4 | v1–v4 lỗi biên dịch | Dừng (ASR CPU mới đã đủ nhanh) |
| 16 | `wav2vec2` ORT int8 | screen22 | BLEU −2.04 | NO-GO |
| 17 | BLASER 2.0 | — | Không cài được trên Python 3.13 | Hoãn (COMET + TTS metric đã đủ cho cascade) |

---

## 5. Kết quả

Nguồn: [`exp_multi_dataset_full.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_multi_dataset_full.json), [`report.md`](investigations/2026-12-07-step2-3-punct-streaming/report.md). Tất cả `[Đo]` trên Mac M1, `HF_HUB_OFFLINE=1`, chạy tuần tự (không chạy song song 2 version).

### 5.1 Sạch — `fleurs_200`

| Metric | A — Offline | B — Streaming | Δ (B − A) |
|---|---:|---:|---:|
| WERn / CERn | **0.0938** / **0.0647** | 0.1203 / 0.0843 | +0.0265 / +0.0196 |
| BLEU / chrF / chrF++ | **20.13** / **53.15** / **49.92** | 17.70 / 50.81 / 47.52 | −2.43 / −2.34 / −2.40 |
| TER ↓ | **62.24** | 66.59 | +4.35 |
| COMET | **0.7843** | 0.7471 | −0.0372 |
| TTS round-trip WER ↓ | 0.0893 | **0.0863** | −0.003 |
| UTMOS | 4.34 | 4.34 | ≈ 0 |
| DNSMOS OVRL | **3.89** | 3.86 | −0.03 |
| `e2s` p50 / p95 | **1021 / 1644 ms** | 1314 / 2860 ms\* | — |
| `pipeline_rtf` p50 / p95 | **0.111 / 0.142** | 0.407 / 0.580 | ×3.7 CPU |
| Wall 200 câu | **300 s** | 1139 s | ×3.8 |

### 5.2 Độ bền với nhiễu — 50 câu ghép cặp (ESC-50 trộn vào FLEURS)

| SNR | A BLEU | B BLEU | A COMET | B COMET | A WERn | B WERn |
|---|---:|---:|---:|---:|---:|---:|
| sạch | **23.72** | 19.09 | **0.7871** | 0.7365 | **0.1017** | 0.1415 |
| 10 dB | **23.19** | 18.16 | **0.7856** | 0.7356 | **0.1066** | 0.1592 |
| 5 dB | **22.94** | 16.40 | **0.7737** | 0.7111 | **0.1212** | 0.1800 |
| 0 dB | **19.63** | 15.76 | **0.7330** | 0.6808 | **0.1764** | 0.2541 |

- A gần như không giảm tới SNR 10 dB (−0.53 BLEU), vẫn giữ `COMET > 0.77` ở 5 dB. Ở 0 dB cả hai giảm ~17% BLEU `[Suy ra]`.
- B có 1/50 câu rỗng ở 0 dB; A 0/50.

### 5.3 Ngoài miền (không có bản dịch tham chiếu → chỉ đo ASR + TTS)

| Tập | A WERn | B WERn | A `e2s` p50 | B `e2s` p50 |
|---|---:|---:|---:|---:|
| `zalo_100` (hội thoại tự nhiên) | **0.1806** | 0.2910 | **1030 ms** | 1399 ms |
| `vietmed_100` (y khoa) | **0.0520** | 0.0757 | **1118 ms** | 1648 ms |

Hội thoại tự nhiên là điểm yếu lớn nhất của B (WERn 0.29, gấp 1.6× A).
VAD trên 40 clip chỉ có nhiễu: false trigger 3/40 (0.9 lần/phút) cho cả 2 cấu hình VAD.

### 5.4 Tuning streaming (screen22, 22 câu)

| Cấu hình | WERn | BLEU | `e2s` p50 | RTF |
|---|---:|---:|---:|---:|
| Trước sửa LA-2 (`emit 1, commit 1`, greedy) | 0.1568 | 9.83 | 117 ms | 0.38 |
| S1: chunk-16 greedy, `emit 4, commit 3` | 0.1332 | 16.80 | 924 ms | 0.25 |
| S2: `emit 6, commit 4` | — | 15.66 | 935 ms | 0.22 |
| S3: `emit 4, commit 5` | — | 16.43 | 1164 ms | — |
| **chunk-16 beam 4 (chốt)** | **0.1248** | **18.29** | 742 ms | 0.22 |
| chunk-32 greedy | 0.1282 | 14.12 | 666 ms | 0.20 |
| chunk-64 greedy | 0.1349 | 16.09 | 658 ms | 0.17 |

Trade-off rõ: commit càng sớm thì `e2s` càng thấp nhưng BLEU sụp (117 ms ↔ 9.83 BLEU).

### 5.5 Phân rã khoảng cách BLEU streaming vs offline (screen22)

| Bước | BLEU |
|---|---:|
| A — Gipformer offline + MT batch | 20.24 |
| Zipformer-30M streaming + **MT batch** (cùng transcript) | 16.61 |
| Zipformer-30M streaming + **LA-2** (greedy) | 16.80 |
| Zipformer-30M streaming + LA-2 + beam 4 | 18.29 |

→ LA-2 **không làm mất BLEU** (16.80 ≥ 16.61). Phần chênh còn lại là chất lượng ASR causal 30M so với non-causal 68M.

### 5.6 LID cho 2 chiều (600 câu, [`exp_lid_bench.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_lid_bench.json))

| Model | T | Acc `{vi,en}` FLEURS 400 | `zalo` | SNR 5 | SNR 0 | Latency p50 |
|---|---:|---:|---:|---:|---:|---:|
| whisper-tiny int8 | 1.5 s | 90.5% | 83% | 66% | 52% | 283 ms |
| whisper-tiny int8 | 2.0 s | 93.5% | 91% | 76% | 58% | 284 ms |
| whisper-tiny int8 | 3.0 s | **97.0%** | **98%** | 76% | 66% | 287 ms |
| whisper-base int8 | 2.0 s | 93.3% | 82% | 70% | 60% | 438 ms |

- `en` recall luôn 100%; lỗi chủ yếu là **nhận nhầm `vi` thành `en`**.
- Latency không đổi theo T (Whisper pad 30 s). Chạy song song: thêm 0 ms vào `e2s` cho 99.75–100% câu; chạy tuần tự: +283 ms.
- `base` không tốt hơn `tiny` → chọn `tiny`.

### 5.7 Tài nguyên

| | A | B |
|---|---|---|
| ASR trên đĩa | 258 MB | 50.8 MB |
| Peak RSS pipeline (screen22) | 1.42 GB | 1.03 GB\*\* |
| RTF p50 (CPU dùng / giây audio) | 0.11 | 0.41 |

\*\* Đo ở cấu hình streaming cũ (greedy, `commit 1`), chưa đo lại cho beam 4.

---

## 6. Đánh giá độ tốt

### 6.1 Bảng chấm theo mục tiêu (`fleurs_200`, Mac M1)

| Chỉ tiêu | Ngưỡng | A — Offline | B — Streaming |
|---|---|---|---|
| WERn | < 0.15 | ✅ 0.0938 | ✅ 0.1203 |
| BLEU | > 20 | ✅ 20.13 (sát ngưỡng) | ❌ 17.70 |
| COMET | > 0.75 | ✅ 0.7843 | ❌ 0.7471 (sát ngưỡng) |
| `pipeline_rtf` p50 | < 0.60 | ✅ 0.111 | ✅ 0.407 (p95 0.58) |
| `e2s` p50 | < 1500 ms | ✅ 1021 ms | ✅ 1314 ms\* |
| `e2s` p95 | < 2000 ms | ✅ 1644 ms | ❌ 2860 ms\* |
| Output rỗng | 0 | ✅ 0/550 | ⚠️ 1/550 (SNR 0 dB) |
| Bền nhiễu (COMET @ SNR 5) | > 0.75 | ✅ 0.7737 | ❌ 0.7111 |

### 6.2 Nhận định

**Version A — Offline: Tốt, đề xuất làm mặc định.**
- Điểm mạnh: chất lượng dịch cao nhất từng đo trong dự án ở RTF này; bền nhiễu; CPU rẻ (RTF 0.11) nên có nhiều dư địa cho Pi 5; code đơn giản, không cần KenLM 1.3 GB.
- Điểm yếu: phải chờ hết câu mới dịch → câu dài thì người nghe chờ lâu; ASR không chuẩn hoá số (ra "một chín sáu bảy" thay vì "1967") nên số/năm bị dịch sai hoặc mất (term-accuracy chỉ 3/55 số khớp nguyên văn).

**Version B — Streaming: Đạt yêu cầu kỹ thuật cơ bản, chưa đủ chất lượng để thay A.**
- Điểm mạnh: ASR rất nhỏ (50.8 MB), audio có thể bắt đầu trước khi người nói dứt câu; LA-2 không làm mất chất lượng; giọng TTS ngang A.
- Điểm yếu: −2.4 BLEU, COMET dưới 0.75; yếu rõ ở hội thoại tự nhiên (WERn 0.29) và nhiễu; tốn CPU gấp 3.7× A (MT dịch lại nhiều lần) — rủi ro lớn trên Pi 5 `[Giả thuyết]`; lợi ích độ trễ **chưa được chứng minh** bằng đo thời gian thực (§7.1).

**Khi nào dùng B:** câu dài/thuyết trình, nơi người nghe cần nghe sớm hơn chất lượng tuyệt đối — sau khi đo thời gian thực xác nhận lợi thế độ trễ.

---

## 7. Giới hạn của phép đo (phải đọc trước khi trích số)

1. **Harness không nạp audio theo thời gian thực.** [`async_pipeline.py`](../src/onevoice/async_pipeline.py) đẩy cả file vào VAD nhanh nhất có thể rồi mới đóng dấu `speech_end`. Với A, điều này đúng với kịch bản thật (ASR chỉ chạy sau khi hết câu). Với B, phần việc ASR/MT lẽ ra chạy *trong lúc người nói* bị dồn lại sau `speech_end` → `e2s` của B là **cận trên bi quan**. Ngoài ra `end_to_speech_ms` bỏ qua câu có audio ra *trước* `speech_end` (26/200 câu của B), nên p50 chỉ tính trên câu chậm hơn (gồm cả 26 câu: p50 1166 ms thay vì 1314 ms `[Đo]`).
2. **Chỉ đo trên Mac M1.** Pi 5 chậm hơn Mac 4–15× tuỳ tầng (đo T0 với pipeline D80: ASR ~6×, MT ~15×, TTS ~4×). Chưa biết A/B chạy thế nào trên Pi 5.
3. **Một lần chạy mỗi cấu hình**, chưa có paired bootstrap CI (`scripts/compare_runs.py`). Chênh lệch nhỏ (UTMOS, TTS-WER, DNSMOS giữa A và B) không có ý nghĩa thống kê.
4. **So với D80 không ghép cặp:** D80 đo ở thời điểm khác, MT CT2 fp32 (nay int8), VAD 700 ms (A dùng 450 ms). Kết luận "A > D80" là hướng đúng nhưng độ lớn chính xác cần chạy lại D80 cùng harness.
5. **`zalo_100`, `vietmed_100` không có bản dịch chuẩn** → không có BLEU/COMET cho hội thoại tự nhiên và y khoa.
6. **Term-accuracy so khớp nguyên văn** → đếm "thirty-six" là sai so với "36"; số đo phản ánh cả lỗi định dạng lẫn lỗi dịch.
7. **Một tham chiếu, câu đọc FLEURS:** BLEU một tham chiếu dao động lớn; FLEURS là giọng đọc, dễ hơn hội thoại thật.

---

## 8. Đề xuất & lộ trình

| Bước | Việc | Cổng Go/No-Go |
|---|---|---|
| 1 | **Chốt A làm cấu hình mặc định `vi → en`** trên Mac | Owner duyệt |
| 2 | **Harness thời gian thực:** nạp audio theo nhịp 30 ms thật, đo `first_audio − speech_end` (có giá trị âm) cho A và B trên `fleurs_200` | B phải nhanh hơn A ≥ 300 ms ở p50 mới giữ làm chế độ riêng |
| 3 | **Chiều `en → vi`:** chọn ASR tiếng Anh (sherpa Zipformer-en vs `faster-whisper base.en`), chạy E2E trên `fleurs_en_vi_200` | WERn < 0.10, BLEU/COMET ≥ mức D68 |
| 4 | **Tích hợp LID** (`whisper-tiny`, T = 2 s, song song) + nút chọn chiều thủ công | Acc ≥ 93% sạch; `e2s` không tăng |
| 5 | **Benchmark Pi 5** cho A (và B nếu qua bước 2), `governor=performance`, `throttled=0x0` | `pipeline_rtf` < 0.6, `e2s` p50 < 2 s |
| 6 | Chuẩn hoá số (ITN) sau ASR | Đo trước đây: lợi nhỏ (~+0.26 BLEU trên D80) — chỉ làm nếu rẻ |
| 7 | `vibert-capu` int8 cho chế độ hội thoại dài | Chỉ bật khi đầu vào nhiều mệnh đề |
| 8 | Paired CI A vs D80 cùng harness; kiểm tra giấy phép Gipformer/Zipformer | Trước khi đổi default chính thức |

---

## 9. Rủi ro & câu hỏi mở

| Rủi ro / câu hỏi | Mức | Xử lý |
|---|---|---|
| Giấy phép `gipformer1.5-68M-rnnt` và `Zipformer-30M-Streaming` chưa kiểm tra | Cao | Kiểm tra trước khi phát hành; `vibert-capu` là CC-BY-SA-4.0 |
| B tốn CPU gấp 3.7× → có thể không theo kịp thời gian thực trên Pi 5 | Cao | Đo bước 5; giảm số lần dịch lại (tăng `min_emit_words`) |
| LID nhầm `vi → en` ở môi trường ồn (58–76% đúng) | Trung bình | Nút chọn chiều thủ công; T = 3 s |
| Số/năm/tên riêng dịch sai | Trung bình | ITN, từ điển thuật ngữ |
| `sherpa-onnx` cần `.venv-sherpa` riêng, hiện bắc cầu qua `sys.path` | Thấp | Đóng gói venv triển khai riêng cho Pi 5 |

---

## 10. Phụ lục — Tái lập

```bash
# Full multi-dataset E2E + chấm điểm (A ~14 phút, B ~44 phút, chấm ~40 phút trên M1)
HF_HUB_OFFLINE=1 .venv/bin/python docs/investigations/2026-12-07-step2-3-punct-streaming/run_multi_dataset_bench.py --stage all

# LID (~30 phút)
HF_HUB_OFFLINE=1 .venv/bin/python docs/investigations/2026-12-07-step2-3-punct-streaming/exp_lid_bench.py
```

| Artifact | Nội dung |
|---|---|
| [`report.md`](investigations/2026-12-07-step2-3-punct-streaming/report.md) | Báo cáo chi tiết Step 1–3, tuning, multi-dataset, LID |
| [`exp_multi_dataset_full.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_multi_dataset_full.json) | Số đo 6 tập × 2 version + VAD |
| [`exp_lid_bench.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_lid_bench.json) | Số đo LID |
| [`exp_punct_onnx.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_punct_onnx.json) | Khôi phục dấu câu |
| [`exp_streaming_zipformer.json`](investigations/2026-12-07-step2-3-punct-streaming/exp_streaming_zipformer.json) | ASR streaming độc lập |
| [`2026-12-06-mac-experiments/report.md`](investigations/2026-12-06-mac-experiments/report.md) | ChunkFormer, SimulMT LA-2, Exp E1–E3 |
| `runs/multi_dataset_bench/` | `run.jsonl` + WAV từng câu (không commit) |
