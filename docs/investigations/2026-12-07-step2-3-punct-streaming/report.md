# Báo cáo Step 1–3: `GipformerASR`, `vibert-capu` ONNX INT8 & Streaming Zipformer 30M

Ngày: 2026-12-07 | Môi trường đo: Apple M1 (CPU), `HF_HUB_OFFLINE=1`

## 1. Step 1 — Tích hợp `GipformerASR` (`sherpa-onnx`, offline + streaming)

- **Code:** `src/onevoice/components/gipformer_asr.py` (`@register("asr", "gipformer")`), hỗ trợ cả `OfflineRecognizer.from_transducer` (`streaming=False`) và `OnlineRecognizer.from_transducer` (`streaming=True`), giữ từ cuối khi streaming để tránh cắt đôi từ, hỗ trợ `encoder_file` / `decoder_file` / `joiner_file` tùy chọn.
- **Configs:**
  - `configs/full_vi_en_gipformer.yaml`: `g-group-ai-lab/gipformer1.5-68M-rnnt` (`greedy_search`, `streaming: false`).
  - `configs/full_vi_en_zipformer_streaming.yaml`: `hynt/Zipformer-30M-RNNT-Streaming-6000h` (`chunk-16-left-128.fp16.onnx`, `streaming: true`) + `EnViT5MT(local_agreement=true, min_commit_words=1)`.
- **Kiểm chứng thực tế:** `GipformerASR(streaming=True)` với `hynt/Zipformer-30M-RNNT-Streaming-6000h` chạy trên 5 câu đầu `corpora/fleurs_vi_en_200/refs.jsonl` (chunk 100 ms / 1600 samples) phát 14–26 partial `AsrEvent` mỗi câu và 1 final `AsrEvent` sạch (`STREAMING_5UTT_OK`).

## 2. Step 2 — Benchmark `welcomyou/vibert-capu-onnx` (`fp32` vs `int8`) `[Đo]`

Nguồn: `docs/investigations/2026-12-07-step2-3-punct-streaming/exp_punct_onnx.json`.
Kích thước: `vibert-capu.onnx` = **459.4 MB**, `vibert-capu.int8.onnx` = **115.7 MB** (GECToR 15 nhãn, `input_offsets` + `$START`).

| Cấu hình | `iwslt_200` BLEU | `iwslt_200` chrF | `fleurs_200_gipformer` BLEU | `fleurs_200_gipformer` chrF | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|
| Không dấu (`nopunct` / `raw_gipformer`) | 28.07 | 54.31 | **19.63** | **53.21** | — |
| `vibert-capu.int8` (1 iter) | **30.59** (`+2.52`) | **56.49** (`+2.18`) | 18.48 (`-1.15`) | 52.55 | **24.7 / 66.9** |
| `vibert-capu.int8` (3 iter) | 30.41 (`+2.34`) | 56.42 | 17.95 (`-1.68`) | 52.17 | 54.9 / 145.0 |
| `vibert-capu.fp32` (3 iter) | 30.37 (`+2.30`) | 56.16 | — | — | 77.6 / — |
| `oracle_orig` (dấu gốc IWSLT) | 33.69 | 57.70 | — | — | — |

**Kết luận Step 2 (Conditional GO):**
- `vibert-capu.int8` **1-iter** vừa nhanh nhất (**24.7 ms p50**, chỉ bằng 1/3 `fp32`), vừa giữ nguyên chất lượng `fp32` (30.59 vs 30.37 BLEU).
- Tuy nhiên, trên câu đơn ngắn (`FLEURS`), ép dấu câu/viết hoa làm giảm `-1.15 BLEU` (do `EnViT5` tự xử lý câu đơn tốt và dấu phẩy sai chỗ cắt ngữ nghĩa). **Khuyến nghị:** chỉ bật `vibert-capu.int8 (1-iter)` cho chế độ hội thoại dài/nhiều mệnh đề (TED/meeting), **tắt mặc định** cho câu đơn/voice command.

## 3. Step 3 — Streaming Zipformer Việt (`hynt/Zipformer-30M-RNNT-Streaming-6000h`) `[Đo]`

Nguồn: `docs/investigations/2026-12-07-step2-3-punct-streaming/exp_streaming_zipformer.json`.

| Model | Chế độ | Size | `fleurs_200` WERn | `zalo_100` WERn | `vietmed_100` WERn | RTF p50 (`fleurs`) |
|---|---|---|---|---|---|---|
| `gipformer1.5-68M-rnnt` (greedy) | Offline | ~270 MB | **0.0947** | **0.1736** | **0.0491** | **0.0253** |
| **`hynt/Zipformer-30M-RNNT-Streaming-6000h`** (`chunk-16-left-128.fp16`) | **Online Streaming** | **50.8 MB** | **0.1196** | **0.2945** | **0.0765** | **0.0954** |
| `ChunkFormer` (`stream 16/8`) | Online Streaming | ~450 MB | 0.1849 (N=100) | 0.3063 | 0.0902 | 0.366–0.576 |
| `Wav2Vec2 + KenLM` | Offline | 95M + 4.1 GB | 0.1333 | 0.3072 | 0.0890 | 0.057–0.065 |

**Kết luận Step 3 (GO):** `hynt/Zipformer-30M-RNNT-Streaming-6000h` chỉ **50.8 MB**, chạy thuần C++ `sherpa-onnx` không cần PyTorch/KenLM, **nhanh hơn 6×** và **giảm 6.5% WER** so với `ChunkFormer(stream 16/8)` trên `fleurs_200`, đồng thời vượt `Wav2Vec2+KenLM` trên cả 3 tập OOD. Kiến trúc đề xuất: **Dual-mode `GipformerASR`** — dùng `gipformer1.5-68M-rnnt` cho offline/batch chính xác cao nhất và `Zipformer-30M-RNNT-Streaming-6000h` cho true streaming độ trễ thấp.

## 4. Kiểm chứng Full 4-Stage E2E trên MacBook (`screen22`, 22 câu) `[Đo]`

Chạy `scripts.bench_device` (`VAD -> ASR -> MT -> TTS`, `HF_HUB_OFFLINE=1`) trên `corpora/fleurs_vi_en_200/refs_screen22.jsonl`:

| Config | `n_ok` | `empty_asr` / `empty_mt` | `BLEU` | `end_to_speech_ms` (p50 / p95) | `pipeline_rtf` (p50) | `max_rss_kb` | `wall_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `configs/full_vi_en_gipformer.yaml` | **22/22** | 0 / 0 | **20.24** | 626.4 / 927.4 | **0.0698** | 1,415,264 | **24.2 s** |
| `configs/full_vi_en_zipformer_streaming.yaml` (`min_commit_words=1`) | **22/22** | 0 / 0 | 9.83 | **117.2 / 399.5** | 0.3811 | **1,028,896** | 119.8 s |

*(Ghi chú: `zipformer_streaming` đạt độ trễ `117.2 ms` và RAM `1.03 GB`, nhưng `min_commit_words=1` khiến LA-2 commit quá sớm làm giảm BLEU xuống `9.83` — cần tune `min_commit_words >= 3` khi tối ưu chất lượng streaming.)*


## 5. Thử nghiệm `chunk-32` / `chunk-64` / `modified_beam_search` (`screen22`) `[Đo]`

| Cấu hình | `WERn` | `BLEU` | `chrF` | `e2s_p50` (ms) | `RTF` p50 | `wall_s` |
|---|---:|---:|---:|---:|---:|---:|
| **`chunk-16` + `modified_beam_search` (beam=4, đã chốt)** | **0.1248** | **18.29** | **50.84** | 742.3 | 0.2236 | 65.6 s |
| `chunk-16` + `greedy_search` (S1) | 0.1332 | 16.80 | 49.60 | 923.5 | 0.2543 | 74.9 s |
| `chunk-32` + `greedy_search` | 0.1282 | 14.12 | 48.86 | 666.4 | 0.2038 | 54.3 s |
| `chunk-64` + `greedy_search` | 0.1349 | 16.09 | 50.13 | **658.4** | **0.1691** | **47.8 s** |

## 6. Bộ Metric Nhóm A & B + Khả năng chạy Mac M1 (16 GB) vs Kaggle GPU `[Đo]`

Đã tích hợp đầy đủ vào `src/onevoice/eval/metrics/` (tuân thủ D5/D7, `test_no_model_imports` pass):
- **Nhóm A (nhẹ, CPU):** `chrfpp`, `ter`, `term_accuracy` (`CER-Safety`), `yaal` / `yaal_summary`, `vad_false_trigger_rate`.
- **Nhóm B (lazy import):** `tts_asr_wer`, `stoi_score`, `dnsmos_p835`, `utmos_score`, `nisqa_score`, `blaser2` + script Kaggle GPU `kaggle_eval_heavy_metrics.py`.

Kết quả đo trên Mac M1 (`exp_metrics_screen22.json`):
- `gipformer_offline`: `BLEU 20.24`, `chrF 54.02`, `chrF++ 50.42`, `TER 63.73`, `Term-Acc 0.0` (CER-Safety 1.0).
- `zipformer_stream_s1`: `BLEU 16.80`, `chrF 49.60`, `chrF++ 46.05`, `TER 68.01`, `Term-Acc 0.25` (CER-Safety 0.75).
- `SileroVAD` trên 40 clip ồn `ESC-50`: `vad_false_trigger_rate = 0.075` (3/40 clip, `0.9 triggers/min`).
- **Khả năng chạy trên Mac M1 (16 GB):** Nhóm A + `tts_asr_wer` + `DNSMOS P.835` + `STOI` + `UTMOS` chạy được trên M1; riêng **`BLASER 2.0` (`sonar-space` + `fairseq2`, ~2–4 GB SONAR encoders)** và **`NISQA`** nên đẩy lên **Kaggle GPU** qua `kaggle_eval_heavy_metrics.py`.

### Kết quả đầy đủ Nhóm A + B trên MacBook M1 (`103.0 s`, `max_rss 4.52 GB / 16 GB`, `[Đo]`)

| Metric | `gipformer_offline` | `zipformer_streaming` (`beam=4`) | Ghi chú |
|---|---:|---:|---|
| `BLEU` ↑ | **20.24** | 18.29 | `sacrebleu` |
| `chrF` / `chrF++` ↑ | **54.02 / 50.42** | 50.84 / 47.14 | `sacrebleu` |
| `TER` ↓ | **63.73** | 69.52 | `sacrebleu` |
| `COMET` (`wmt22-comet-da`) ↑ | **0.7838** | 0.7331 | Ngữ nghĩa tổng thể |
| `TTS ASR-WER` (`base.en`) ↓ | 0.1005 | **0.0950** | Round-trip Piper WAV |
| `UTMOS` ↑ | 4.3059 | **4.3269** | Độ tự nhiên giọng Piper |
| `DNSMOS P.835` (`SIG / BAK / OVRL`) ↑ | **4.15 / 4.44 / 3.94** | 4.04 / 4.36 / 3.83 | Chất lượng audio không ref |

*(Nhánh `w2v2` Hailo-10H đã dừng theo xác nhận của owner.)*


---

## Multi-Dataset Full E2E + Group A/B Benchmark (MacBook M1, Offline)

Chạy full 4-stage E2E (`SileroVAD -> ASR -> EnViT5(CT2 int8) -> Piper`) + Group A & Group B metrics trên **550 câu/version** (1,100 câu tổng cộng) + **40 clip noise-only ESC-50**:
- **Offline**: `configs/full_vi_en_gipformer.yaml` (`Gipformer1.5-68M-rnnt`, greedy, VAD 450/30ms) — tổng wall `13m45s`.
- **Streaming**: `configs/full_vi_en_zipformer_streaming.yaml` (`Zipformer-30M-Streaming`, chunk-16 `beam=4`, `min_emit_words=4`, `EnViT5 LA-2 min_commit_words=3`, VAD 700/150ms) — tổng wall `44m24s`.
- **Scoring**: `docs/investigations/2026-12-07-step2-3-punct-streaming/exp_multi_dataset_full.json`.

### 1. Clean & Noise Robustness Curve (Paired FLEURS-50 + Full FLEURS-200)

| Dataset | Version | OK / Empty | WERn | BLEU | chrF++ | TER | COMET | TTS-WER | UTMOS | DNSMOS OVRL | e2s p50 (ms) | RTF p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fleurs_200` | `gipformer_offline` | 200/200 (0) | **0.0938** | **20.13** | **49.92** | **62.24** | **0.7843** | 0.0893 | 4.3365 | 3.8915 | **1021.3** | **0.1109** |
| `fleurs_200` | `zipformer_streaming` | 200/200 (0) | 0.1203 | 17.70 | 47.52 | 66.59 | 0.7471 | **0.0863** | **4.3446** | 3.8580 | 1314.4 | 0.4072 |
| `fleurs50_clean` | `gipformer_offline` | 50/50 (0) | **0.1017** | **23.72** | **53.16** | **59.06** | **0.7871** | **0.0764** | 4.3605 | **3.9366** | **1102.4** | **0.1158** |
| `fleurs50_clean` | `zipformer_streaming` | 50/50 (0) | 0.1415 | 19.09 | 48.52 | 67.12 | 0.7365 | 0.0780 | **4.3785** | 3.8566 | 1240.2 | 0.4223 |
| `fleurs50_snr10` | `gipformer_offline` | 50/50 (0) | **0.1066** | **23.19** | **52.17** | **60.09** | **0.7856** | **0.0745** | 4.3332 | **3.9305** | **1115.8** | **0.1132** |
| `fleurs50_snr10` | `zipformer_streaming` | 50/50 (0) | 0.1592 | 18.16 | 47.04 | 68.33 | 0.7356 | 0.0853 | **4.3522** | 3.8438 | 1128.7 | 0.3882 |
| `fleurs50_snr5` | `gipformer_offline` | 50/50 (0) | **0.1212** | **22.94** | **51.80** | **60.77** | **0.7737** | 0.0693 | 4.3124 | **3.9686** | **1040.7** | **0.1178** |
| `fleurs50_snr5` | `zipformer_streaming` | 50/50 (0) | 0.1800 | 16.40 | 45.71 | 70.56 | 0.7111 | **0.0660** | **4.3335** | 3.8786 | 1294.7 | 0.4244 |
| `fleurs50_snr0` | `gipformer_offline` | 50/50 (0) | **0.1764** | **19.63** | **46.98** | **65.75** | **0.7330** | 0.0853 | 4.3150 | **3.8965** | **1079.0** | **0.1140** |
| `fleurs50_snr0` | `zipformer_streaming` | 50/50 (1) | 0.2541 | 15.76 | 42.44 | 73.82 | 0.6808 | **0.0606** | **4.3295** | 3.8561 | 1136.7 | 0.3641 |

### 2. Out-of-Domain Speech (`zalo_100` & `vietmed_100`) & Noise-Only VAD (`esc50_noise_40`)

| Dataset | Version | OK / Empty | WERn | TTS-WER | UTMOS | DNSMOS OVRL | e2s p50 (ms) | RTF p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `zalo_100` | `gipformer_offline` | 100/100 (0) | **0.1806** | **0.1472** | **4.3051** | **3.7963** | **1029.6** | **0.1881** |
| `zalo_100` | `zipformer_streaming` | 100/100 (0) | 0.2910 | 0.2834 | 4.2983 | 3.7464 | 1398.6 | 0.4508 |
| `vietmed_100` | `gipformer_offline` | 100/100 (0) | **0.0520** | 0.0474 | 4.3230 | **3.8662** | **1117.6** | **0.2298** |
| `vietmed_100` | `zipformer_streaming` | 100/100 (0) | 0.0757 | **0.0386** | **4.3978** | 3.8607 | 1648.1 | 0.5072 |

- **`esc50_noise_40` (VAD False Trigger Rate):** Cả 2 cấu hình VAD (`450/30ms` và `700/150ms`) đều đạt `0.075` (`3/40` clips, `0.9 triggers/min`).


---

## Bidirectional `vi ↔ en` Language ID (LID) Benchmark (MacBook M1, Offline)

Đo trên **600 câu** (`fleurs_vi_200`, `fleurs_en_200`, `zalo_100`, `fleurs50_snr5`, `fleurs50_snr0`) với `SileroVAD` trim khoảng lặng đầu + `faster-whisper tiny` / `base` CT2 int8 (`exp_lid_bench.py`, `exp_lid_bench.json`, `max_rss=728.7 MB`).

- **Thread sweep (`T=1.5s`, 4 threads):** `tiny` p50 **`276.5 ms`** (p95 `308.3 ms`), `base` p50 **`428.0 ms`** (p95 `483.8 ms`). Do Whisper pad mel lên 30s nội bộ, latency gần như bất biến theo `T`.
- **Early-parallel overhead (`Offline`):** `pct_zero_e2s_overhead = 100%` (`99.75%` ở `T=3.0s`) → nếu chạy LID song song sau `T` giây đầu, **overhead lên `e2s` = `0 ms`**. Nếu chạy tuần tự sau `speech_end`, cộng thẳng **`+283 ms`** (`tiny`).

| Model | Window `T` | `fleurs_400` Bin `{vi,en}` | `vi` Recall | `en` Recall | `fleurs_400` Open-99 | `zalo_100` | `snr5` | `snr0` | `lat_p50` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiny` | 0.5s | 0.6750 | 0.350 | 1.000 | 0.5925 | 0.26 | 0.26 | 0.16 | 280.1 |
| `tiny` | 1.0s | 0.8275 | 0.655 | 1.000 | 0.7500 | 0.60 | 0.40 | 0.28 | 282.4 |
| `tiny` | 1.5s | 0.9050 | 0.810 | 1.000 | 0.8550 | 0.83 | 0.66 | 0.52 | 282.7 |
| `tiny` | 2.0s | 0.9350 | 0.870 | 1.000 | 0.8825 | 0.91 | 0.76 | 0.58 | 284.0 |
| `tiny` | 3.0s | **0.9700** | **0.940** | **1.000** | **0.9250** | **0.98** | **0.76** | **0.66** | 287.0 |
| `base` | 2.0s | 0.9325 | 0.865 | 1.000 | 0.9125 | 0.82 | 0.70 | 0.60 | 437.7 |
