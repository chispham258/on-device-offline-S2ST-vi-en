# Báo cáo Real-Time Harness (`1.0×` Pacing): Version A vs Version B (`screen22`)

Ngày: 2026-12-08 | Môi trường đo: Apple M1 (CPU), `HF_HUB_OFFLINE=1`

## 1. Thay đổi kỹ thuật
- **`src/onevoice/async_pipeline.py`**: Thêm `real_time: bool = False` vào `_feed_vad_to_asr`, `run_utterance_async`, `run_benchmark_async` (sleep theo `chunk.t_start + chunk.duration_s` để giữ nhịp `1.0×` thời gian thực); đóng dấu `speech_start` ngay khi VAD phát hiện.
- **`scripts/bench_device.py`**: Thêm cờ `--real-time` và in `signed_end_to_speech_ms`, `tail_latency_ms`.
- **`src/onevoice/eval/metrics/timing.py`**: Thêm `signed_end_to_speech_ms`, `signed_latency_summary`, `tail_latency_ms`, `tail_latency_summary`, `first_audio_from_speech_start_ms` (giữ nguyên `end_to_speech_ms` cũ).

## 2. Kết quả Real-Time `1.0×` trên `screen22` (22 câu) `[Đo]`

Nguồn: `docs/investigations/2026-12-08-realtime-harness/exp_realtime_screen22.json`.

| Metric | A — `gipformer_offline` | B — `zipformer_streaming` | Paired `B − A` (95% CI) |
|---|---:|---:|---|
| `n_ok / empty_mt` | 22/22 / 0 | 22/22 / 0 | — |
| `WERn` ↓ / `BLEU` ↑ | **0.1079 / 20.24** | 0.1248 / 18.29 | — |
| **`signed_e2s` p50** (ms) ↓ | +681.1 | **−3907.4** | **−4283.8 ms** `[−6833.7, −3277.3]` |
| `signed_e2s` p95 (ms) ↓ | +899.5 | **+529.4** | — |
| Phát audio trước `speech_end` | 0/22 (0.0%) | **20/22 (90.9%)** | — |
| `first_audio_from_speech_start` p50 | 10,993.2 ms | **6,482.3 ms** | −4,510.9 ms |
| `tail_latency` p50 / p95 (ms) ↓ | 750.5 / 1074.9 | **668.7 / 1036.8** | −46.2 ms `[−88.3, +39.7]` |
| `wall_s` (22 câu) | 283.9 s | 280.5 s | — |

## 3. Kết luận (Cổng Go/No-Go Proposal §8 Bước 2)
- **PASS cổng `>= 300 ms` (vượt 15×):** Ở nhịp `1.0×` thời gian thực, Version B phát âm thanh **trước** khi người nói dứt câu `3.91 s` ở trung vị (`90.9%` số câu), nhanh hơn Version A **`4,588.5 ms`** ở p50 (paired median `−4,283.8 ms`, 95% CI không chứa 0).
- **Khuyến nghị giữ song song cả 2 chế độ:** Version A làm mặc định cho chất lượng tối đa (`BLEU 20.24`, RTF `0.11`); Version B làm chế độ streaming cho câu dài/thuyết trình nơi độ trễ cảm nhận quan trọng hơn `−2` BLEU.
