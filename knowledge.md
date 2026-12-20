# Knowledge — OneVoiceDemo

> History + tóm tắt tình hình dự án. Cập nhật sau MỖI tác vụ. Không ghi secret.
> Ledger chính: `docs/KNOWLEDGE.md`. File này = nhật ký phiên ngắn.

## Mục tiêu dự án
- S2ST offline vi↔en/zh/ko, benchmark framework; target Pi 5 (+Hailo-10H) rồi Jetson Orin.

## Trạng thái hiện tại
**Cập nhật 2026-12-19.** Nhánh `feat/streaming-chunkformer-la2` (đã merge `origin/bench/pi5-onevoice-2026-12-12`). Target: **Raspberry Pi 5 16 GB (CPU verified)** trước, **Jetson Orin 32 GB** sau (D89, D103); Hailo-10H NPU tạm dừng (CPU là runtime chuẩn trên Pi 5).

- **Stack `vi ↔ en` hiện tại (D100–D104):**
  - **Version A (Offline, mặc định `vi→en`, D100):** `Silero VAD (450 ms) → Gipformer1.5-68M-rnnt (258 MB) → EnViT5 CT2 int8 (~264 MB) → Piper`.
  - **Version B (Streaming `vi→en`, D102):** `Silero VAD (700 ms) → Zipformer-30M-Streaming (50.8 MB, chunk-16 beam 4) → EnViT5 CT2 int8 + LA-2 → Piper`.
  - **Chiều `en→vi` (D101, D105):** Offline `faster-whisper base.en` CT2 int8 (`full_en_vi_faster_whisper.yaml`) / `zipformer-gigaspeech int8` (`full_en_vi_gipformer.yaml`); Streaming `streaming-zipformer-en` + causal `auto_gain` (`full_en_vi_zipformer_streaming.yaml`, `BLEU 26.85`, `signed_e2s −1311.5 ms`).
  - **LID 2 chiều (D104):** `WhisperLID` (`faster-whisper tiny` int8, 2.0 s, `{vi, en}`) tích hợp trong `src/onevoice/components/whisper_lid.py` và `scripts/demo_app.py`.
- **Số đo đã kiểm chứng (FLEURS `full200`, `HF_HUB_OFFLINE=1`):**
  - **Mac M1:** `vi→en` Version A `BLEU 20.13`, `COMET 0.7843`, `WERn 0.0938`, `e2s p50 1021 ms`, `RTF 0.111` (chịu nhiễu `fleurs50` @ 5 dB `COMET 0.7737`; `zalo_100` `0.1806`; `vietmed_100` `0.0520`). Real-time `screen22`: Version B `signed_e2s p50 −3907.4 ms` (`20/22` trước `speech_end`).
  - **Raspberry Pi 5 16 GB CPU (2026-12-12, D103):**
    - `vi→en` real-time paced (`200/200`): Version A `WERn 9.38%`, `BLEU 19.64`, `signed_e2s p50 +2.31 s`, fast-feed **`RTF 0.258`**; Version B `WERn 12.04%`, `BLEU 18.00`, **`signed_e2s p50 −3.38 s`** (`154/200` trước `speech_end`, nhanh hơn A **5.52 s**), fast-feed `RTF 0.966`.
    - `en→vi` fast-feed (`200/200`): `Zipformer INT8` (`BLEU 29.96`, `WERn 18.45%`, **`RTF 0.287`**) vs `Faster-Whisper base.en` (`BLEU 29.99`, `WERn 11.99%`, **`RTF 0.526`**).
  - **Hailo-10H (D103):** Full ASR encoders lỗi DFC 5.4.0 parser; Gipformer frontend HEF chạy `20.47 ms` p50 nhưng **fail parity** (cosine `0.5858`).
- **Sản phẩm & Repo:** `README.md` + `README.vi.md`, `scripts/demo_app.py` (Gradio minimalist + `src + noise` + Auto-LID), `Dockerfile`, và repo sạch `/Users/someone/claude/Projects/OneVoiceDemo-clean` (commit `2abe4c7`, chờ gắn remote GitHub).

## Quyết định quan trọng
| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-12-08 | Chốt Version A (`Gipformer1.5-68M`) làm mặc định `vi→en` (**D100**) | Đạt `BLEU 20.13`, `COMET 0.7843`, `RTF 0.111`; giữ Version B làm chế độ streaming (**D102**) |
| 2026-12-08 | Chốt `en→vi` dùng `faster-whisper base.en` / `zipformer-gigaspeech` (**D101**) | Đều đạt `BLEU ~30.2–30.5`, `COMET 0.79–0.81` trên `fleurs_en_vi_200` |
| 2026-12-19 | Chốt `en_vi_zipformer_streaming_agc` làm streaming `en→vi` (**D105**) | Causal AGC sửa lỗi rỗng `126→0/200`, `BLEU 26.85`, phát trước `speech_end` `1.31 s` (`58.3%`); `faster-whisper` 5s chunk không giảm được trễ |
| 2026-12-10 | Tích hợp `WhisperLID` + Auto-LID 2 chiều vào `demo_app.py` (**D104**) | `faster-whisper tiny` int8 2.0s đạt 93.5–98% acc, 0 ms overhead khi chạy song song |

## Việc tiếp theo
- [ ] Cập nhật số đo phần cứng Pi 5 (12/12, D103) vào `README.md` & `README.vi.md`
- [ ] Chốt mức clean up codebase `OneVoiceDemo` (đã có đề xuất 3 mức)
- [ ] Gắn remote GitHub và push `OneVoiceDemo-clean` (đồng bộ thêm báo cáo Pi 5 12/12)
- [ ] Kiểm tra giấy phép thương mại của `gipformer1.5-68M-rnnt` và `Zipformer-30M-RNNT-Streaming-6000h`
- [ ] Port & đo benchmark trên Jetson Orin 32 GB (D89)
- [ ] Tùy chọn: ITN cho số/năm, `vibert-capu` cho hội thoại dài, fix `downsampleTo16k` trong `web/src/components/VoiceOrbView.tsx`

## Lịch sử phiên
### 2026-12-19
- Hoàn tất `en → vi` streaming (`D105`, `docs/investigations/2026-12-19-en-vi-streaming/report.md`): thêm `auto_gain` vào `GipformerASR` (sửa lỗi `126/200` rỗng → `0/200`); `en_vi_zipformer_streaming_agc` đạt `BLEU 26.85` (N=200), real-time N=12 `signed_e2s −1311.5 ms` (`58.3%` trước `speech_end`); `en_vi_faster_whisper_base_en_streaming` đạt `BLEU 26.17`, `Term-Acc 0.8841` nhưng `signed_e2s +1295.5 ms`.
- Đồng bộ lại toàn bộ `docs/KNOWLEDGE.md` (D100–D104, Pi 5 16 GB, Hailo-10H, Verified measurements, Model registry, Open questions; `test_knowledge_ledger.py` 4/4 pass) và `knowledge.md` theo đúng trạng thái thực tế mới nhất.
- Cập nhật rule trong `~/.gemini/config/rules/AGENTS.md` và `AGENTS.md`: bắt buộc viết lại/đồng bộ trạng thái hiện tại, cấm chỉ append vào file knowledge.
- Fetch all remotes (`bench/pi5-onevoice-2026-12-12`, `Hin_deploy_test`), merge sạch `origin/bench/pi5-onevoice-2026-12-12` (`e0396ce`) vào `feat/streaming-chunkformer-la2` (9 files trong `docs/investigations/2026-12-12-pi5-hardware/`).
### 2026-12-08
- Cập nhật `scripts/demo_app.py` theo giao diện minimalist (`#FAF9F7` / `#0F766E`, auto-preview `src + noise`), tăng độ rõ của noise trên loa thường (active-speech RMS + dải trung 200–1200 Hz, mặc định `5 dB (Moderate)`), `tests/test_demo_app.py` (10/10 passed), `ruff` pass, server chạy tại `http://127.0.0.1:7860`.
- Tạo `src/onevoice/components/whisper_lid.py` (`WhisperLID` theo `exp_lid_bench.py`: `tiny int8`, 4t, 2.0s, binary `{vi, en}`) + `tests/components/test_whisper_lid.py` (3/3 pass); tích hợp **Auto-LID (`vi ↔ en`)** + `en→vi` (`full_en_vi_faster_whisper.yaml`) + `scipy.signal.resample_poly` vào `scripts/demo_app.py` và `Dockerfile`. Đã copy `faster_whisper_asr.py`, `wav2vec2_asr.py`, `whisper_lid.py` sang `OneVoiceDemo-clean` và commit (`ruff` + `14/14` tests pass ở cả 2 repo).
- Tạo repo sạch `/Users/someone/claude/Projects/OneVoiceDemo-clean` (4.9 MB, 167 files, commit `cea8949` nhánh `main`): giữ bản final `vi↔en` (Version A/B + `faster-whisper` + `gipformer`), LID, `deploy/pi5/`, `demo_app.py`, `Dockerfile`, `README.md`/`README.vi.md`, và `docs/` chứng minh (`PROPOSAL`, `step2-3-punct-streaming`, `realtime-harness`, `en-vi-bidirectional`). Verified trong repo sạch: `ruff` pass, `pytest -m "not slow"` `527 passed, 14 skipped, 0 failed`.
- Viết `README.md` (EN) và `README.vi.md` (VI) đầy đủ mục đích, kiến trúc, bảng scorecard, bằng chứng kết quả (bao gồm real-time harness `exp_realtime_screen22.json`, bảng tổng hợp toàn bộ params/metrics 2 mode, và bảng so sánh hệ thống Speech-to-Speech offline: OneVoice A/B/D80, PhoWhisper-large, whisper-large-v3-turbo, SeamlessM4T Medium/v2-Large, Qwen2.5-Omni, MiniCPM-o, Translatotron 2), hướng dẫn live demo + Docker. Đã push `feat/streaming-chunkformer-la2`.
### 2026-11-27
- Tạo knowledge.md
- Tìm paper (edge S2ST, wav2vec2 compress, WMT efficiency, TTS edge, Pi5/Hailo-10H); viết spec `docs/superpowers/specs/2026-11-27-pi5-cpu-optimize-design.md` + plan 8 task (T0 baseline → T7 combined). Chưa commit.
- Owner chọn subagent-driven. Ledger `.superpowers/sdd/2026-11-27-pi5-cpu-optimize/progress.md`. T1 `scripts/compare_runs.py` + `tests/test_compare_runs.py` viết xong, chưa commit.
- T1 fix round 1: thêm governor gate + exit 1 khi invalid (20f13c8).
- T1 fix round 2: sửa test None-latency để phân biệt bug (re-review phát hiện test không nhạy).
- T1 complete, review clean. Bắt đầu T2.
- T2: torch_threads + intra_threads opt-in, commit bb91ccd.
- T2 complete, review clean (5 minor deferred). T3 step1 dispatched.
- T3 step1: 5 config threads_a{N}_m{M} + test trong tests/test_config.py commit 8f05ecf.
- T3 step1 complete, review clean. Tạm dừng chờ Pi. Minor deferred ghi ở ledger SDD.
### 2026-11-30
- Pi online lại; ssh chập chờn ngay sau boot rồi ổn. Hailo-10H lên: driver hailo1x_pci, `/dev/h1x-0`, hailortcli identify OK.
- Owner: "chạy hailo đừng chạy cpu". Spike `docs/investigations/2026-11-30-pi5-hailo-spike/` (hailo_spike.py, score.py): fixed-22, arms st-small/st-base (Whisper TRANSLATE vi→en), asr-small + Qwen3-4B, Qwen3-4B trên D80 asr_text. Dùng venv55 owner (read-only). Governor=performance. Smoke 2 câu: init 6.1 s, ~4 s/câu, dịch kém/bịa.
- Spike kết quả sơ bộ fixed-22 (D80 Mac: BLEU 14.55, chrF 49.23, WERn 0.137): st_small BLEU 2.99 chrF 28.67 p50 2832 ms; st_base BLEU 0.42; asr_small WERn 0.602 p50 3340 ms → Whisper Hailo vi kém (lặp, bịa). Đang chạy Qwen3-4B (trên asr_small + trên D80 asr_text).
- Spike xong (report `docs/investigations/2026-11-30-pi5-hailo-spike/report.md`): Whisper Hailo vi hỏng (BLEU ≤3, WERn 0.60); Qwen3-4B Hailo MT chất lượng ≈ envit5 (BLEU 15.36 vs 14.55 trên D80 asr) nhưng 11.5 s/câu p50, cold load 75 s. Không HEF có sẵn nào dùng được. throttled 0x0, 52.7 °C.
- Owner: viết plan cả 1 (Hailo encoder HEF) và 2 (CPU); bên này chạy 2, máy khác chạy 1. Spec+plan 1 viết; D95 vào docs/KNOWLEDGE.md; commit d39dc0c, push origin phase-4-model-integration.
- T0 rep1 Pi screen22: 22/22 hyp = D80; e2s p50 10.2 s p95 20.5 s; stage p50 ASR 2563 ms (6x Mac), MT 7039 ms (15x Mac!), TTS 671 ms (4x); RSS 4.0 GB; 49.6→61.1 °C, 0x0. CT2 4.8.3 aarch64 wheel chỉ bundle libgomp, không OpenBLAS → nghi fp32 GEMM chậm; MT = lever số 1 (T0 s5 probe int8/int8_float32 + T5).
- T0 full-200 Pi xong: 200/200 hyp = D80 (BLEU 17.51); e2s p50 11.8 s p95 21.2 s, 200/200 >2 s; pipeline RTF 1.04 (không kịp real-time); MT 8.5 s p50 = 65% share, ASR 2.9 s 24%, TTS 0.84 s 7%; RSS 4.5 GB; 59.5→61.7 °C. Report `docs/investigations/2026-11-27-pi5-cpu-optimize/report.md`.
- T0 s5 MT probe Pi (fixed-22): CT2 fp32 7063 ms, int8 1888 ms (−73%), int8_float32 2100; int8 BLEU 13.67 vs 14.55, 4/22 giống → fail gate (a); cần owner quyết (b). Probe ASR đang chạy.
- T0 complete: ASR probe Pi encoder 2553 ms (4.9× Mac), decode b100 53 ms. Budget e2s 11.8 s ≈ MT 8.5 + ASR 2.9 + TTS 0.8. Commit ed25a97 (local, push bị chặn — chờ owner).
- Owner tự push ed25a97. T3 launched 23:31: round-robin base + a2_m2,a3_m1,a2_m1,a1_m2 ×2 + base, --skip-verify.
- Owner dừng T3 lúc 23:32 (t3_base_r1 3/22), chạy hôm khác. Pi idle, governor vẫn performance tới khi reboot.
- Chẩn đoán viết `docs/investigations/2026-11-30-pi5-diagnosis/report.md`: MT fp32 321 ms/token trên Pi (Mac 23) — giả thuyết kernel fp32 aarch64 kém (CT2 + torch), int8 86 ms/token; Hailo Whisper WERn 0.60 không phụ thuộc độ dài (≤10 s 0.601), 2/22 lẫn tiếng Anh, lặp; Qwen 1.9 tok/s. Phương án M1–M6, A1–A3; trần ~3 s nếu M1+A1, <2 s cần dịch luồng hoặc Jetson. Pi rớt mạng giữa probe thread. Chưa commit.
### 2026-12-01
- Owner: push mọi thứ + README cho collaborator. README viết lại (setup uv, model HF + KenLM zip + CT2 convert + Piper, rebuild corpus FLEURS, chạy bench_device, status, repo map). .gitignore thêm runs/ submissions/ DMH_OVC/ *.log. Commit kèm diagnosis, manifests refs_*, agent tooling. pytest 1067 pass; ruff lỗi chỉ ở script docs/investigations.
### 2026-12-05
- thread_probe.py chạy trên Pi (governor ondemand): CT2 fp32 ms/token 131/111/306 ở 1/2/4 luồng, int8 49/39/83; encoder 277/227/221 ms/s audio. 4 luồng chậm nhất → oversubscription, không phải fp32 A76.
- T3 sweep (performance, 0x0, 2 round + base r3): mọi arm 22/22, CI < 0. Thắng: a2_m2, e2s p50 10.2 → 5.5 s, RTF 0.55, MT flush −63 %. D96. Còn: a2_m2 full-200.
- a2_m2 full-200 Pi: 200/200 hyp, BLEU 17.51, e2s p50 11.8 → 6.5 s, RTF 0.60, MT −62 %. Adopt cho Pi 5. T3 xong.
- 2026-12-06: đọc kết quả overnight Pi. T5 int8 MT full-200: COMET +0.0002, BLEU −0.10, e2s 6.5 → 4.5 s → D98 adopt (lật D90). T6 chunk TTS: e2s −0.3 s 2 rep, RTF ngang → D97 adopt. Còn: T7 combined + T4 ONNX encoder.
- 2026-12-06: T7 combined full-200 ×2: e2s 11.8 → 4.1 s, RTF 0.41, 0x0, hyps = t5. D99 (chờ owner duyệt làm config Pi). CPU hết đòn bẩy → Hailo encoder.
- Viết bản Technical Proposal tổng thể (`docs/TECHNICAL_PROPOSAL.md`, tiếng Việt) dựa trên repo chính (`docs/KNOWLEDGE.md` D1–D95); cập nhật `docs/INDEX.md`.
### 2026-12-06
- Merge fast-forward `origin/Hin_deploy_test` (7 commits, `90fddc9..5ca652f`) vào `phase-4-model-integration`; gộp sạch `knowledge.md`.
- Cập nhật `docs/TECHNICAL_PROPOSAL.md` và `docs/INDEX.md` theo D96–D99 (Pi 5 combined 4.07 s / RTF 0.413, Hailo encoder Arm B + Kaggle DFC 5.4).
- Merge fast-forward `phase-4-model-integration` (`4046823`) vào `main` và push lên `origin/main`.
- Kiểm tra Kaggle CLI 2.2.3 (sẵn, thiếu `~/.kaggle/kaggle.json`); viết khảo sát paper tối ưu STT/MT/TTS (`docs/investigations/2026-12-06-module-optimization-survey/report.md`) và script đo Task 4 ORT encoder cho Pi 5 (`docs/investigations/2026-11-27-pi5-cpu-optimize/profile_encoder_pi.py`, ruff & py_compile pass).
- Kiểm tra `~/.kaggle/access_token` (auth `chrispham258` OK, nhưng thiếu wheel `hailo_dataflow_compiler-5.4.0-py3-none-linux_x86_64.whl` trên Mac & chưa có dataset trên Kaggle). Hoãn Task 4 Pi 5 ORT benchmark; hoàn thành Paper Study sâu 5 paper lõi (`docs/investigations/2026-12-06-paper-study/report.md`).
- Tìm thấy wheel `hailo_dataflow_compiler-5.4.0-py3-none-linux_x86_64 (5).whl` tại root (sha256 khớp); `build_job.py` xong (4 buckets ONNX + calib 256); đã đẩy Private Dataset `chrispham258/w2v2-hailo10h-dfc54-job` và kích hoạt Notebook `chrispham258/w2v2-hailo10h-dfc54-compile` (`RUNNING`).
- Thí nghiệm D (`exp_d_ort_int8.json`, screen22): `ort_fp32` khớp 22/22 `torch_fp32` (`BLEU 14.70`); `ort_int8` rớt BLEU **14.70 → 12.66 (−2.04)**, chrF `49.48 → 48.47`, trượt cổng D87.
- Thí nghiệm B (`exp_b_simulmt_la2.json`, screen22): LA-2 + `target_prefix` trên `envit5-ct2-int8`: `la2_step2` commit sớm **72.4%** (`tail_tokens_p50` 24→6.5), 0 flicker, BLEU **13.96**; `la2_step4` commit sớm **57.1%**, BLEU **14.52**, chrF **49.90** (vs `offline` 13.38).
- Thí nghiệm A (`exp_a_chunkformer.json`, screen22): `khanhld/chunkformer-ctc-large-vie` (`.venv-chunkformer`, không KenLM) đạt **`WERn 0.1186`** (tốt hơn D80 `0.1271`), `BLEU 14.48`, `chrF 49.02`, `ASR RTF p50 0.0521` (`610.8 ms`). Tổng hợp tại `docs/investigations/2026-12-06-mac-experiments/report.md`; `ruff` & `pytest` (25 passed) sạch.
- Tạo nhánh `feat/streaming-chunkformer-la2`; tải kết quả Kaggle DFC 5.4 Run 1 (`COMPLETE` nhưng 4/4 bucket fail khi import `ClientRunner`: `RuntimeError: operator torchvision::nms does not exist`, do `torch==2.9.1+cpu` lệch ABI với `torchvision==0.24.1` PyPI CUDA). Đã fix `torchvision==0.24.1` từ CPU index trong `w2v2-hailo10h-dfc54-kaggle.ipynb` + `KAGGLE.md` và đẩy Kernel **v2** (`RUNNING`). Implement `ChunkFormerASR` (6/6 tests pass) và `max_length_ratio` + `local_agreement` trong `t5_mt.py` (28/28 tests pass, `test_config` + `test_knowledge_ledger` 25/25 pass, `ruff` sạch).
### 2026-12-07
- Tải kết quả Kaggle DFC 5.4 **v2** (`runs/hailo/dfc54_v2/`): fix `torchvision::nms` qua, nhưng 4/4 bucket fail ở `parse_model_to_hn` (`KeyError: <ONNXGraphNode>` tại `edge_nn_translator.py:736`, cảnh báo thiếu `onnxsim` CLI). Đã thêm `SDK/bin` vào `PATH` (`RUN_ENV`) + `diag_8s.log` và đẩy Kernel **v3** (`RUNNING`). Cập nhật `docs/investigations/2026-11-30-hailo-encoder/report.md`.
- Tải kết quả Kaggle DFC 5.4 **v3** (`runs/hailo/dfc54_v3/`): `onnxsim` đã chạy, nhưng fail ở `translate_onnx_model` (`UnsupportedModelError: ew_mult1` tại `/pos_conv_embed/Transpose`: `[-1, 1, 399, 768]` vs `[-1, 1, 399, 399]`).
- Phase 1–2 streaming E2E: sửa multi-event aggregation ở `async_pipeline.py` & `pipeline.py` (39/39 pass); nâng cấp `ChunkFormerASR(streaming=True)` dùng `encoder.forward_chunk()` + `kaldi.fbank` trực tiếp, thêm `min_commit_words` ở `t5_mt.py` và 2 config streaming mới (31/31 pass, `ruff` sạch). Đọc `ZaloAIChallenge` + `Voice_Agent_Lifemate_73.92` và chốt kế hoạch Phase 4 (`gipformer1.5`, `punct-xlmr` ablation, Q5 `codec_sim` + nhiễu).
- Phase 3 (**Exp E** trên `refs_screen22.jsonl` qua `.venv-chunkformer`): xác nhận `ChunkFormerASR(streaming=True)` khớp 100% `forward_chunk_by_chunk` trên câu `1676`. Cả 5 cấu hình `22/22 ok, 0 flicker`: `stream_16_8_la2_vad400` đạt BLEU `16.66`, chrF `51.68` (vs batch `16.47 / 50.02`), `tts_first_audio - speech_end` p50 `94.1 ms` (`2.6 ms` với `vad700`, `-49.6 ms` với `16_0`). Cập nhật `docs/investigations/2026-12-06-mac-experiments/report.md`.
- Kaggle DFC 5.4 **v4** fix: xác định nguyên nhân `v3` (`hidden * key_mask.unsqueeze(-1)` tạo nút `/Mul` làm DFC 5.4 broadcast nhầm trong `ew_mult1`); sửa `build_job.py`, `compile_job.py`, `w2v2-hailo10h-dfc54-kaggle.ipynb` truyền thẳng `attn_bias [1,1,1,F]`, rebuild `runs/hailo-job/` (`cos >= 0.9999987`), đang upload dataset `v4` (`task-988`).
- Phase 4 (`refs_screen22.jsonl`): **Exp E1** `gipformer1.5-68M-rnnt` (`sherpa-onnx`, `.venv-sherpa`) đạt `WERn 0.1079`, `BLEU 20.36`, `chrF 54.16`, `ASR RTF 0.0152`; **Exp E2** `punct-xlmr` NO-GO (`ref_original` BLEU `24.81` vs `ref_lower_nopunct` `24.90`); **Exp E3** stress Q5 (`codec_sim` + pink noise SNR 15/10/5 dB): `gipformer1.5_beam8` giữ `0.1265` ở SNR 5 dB (vs `chunkformer_batch` `0.1838`, `chunkformer_stream_16_8` `0.2901`, `wav2vec2_kenlm` `0.2226`), `GTCRN` ONNX NO-GO (`snr5` tệ hơn `0.1754`). `ruff` & `pytest -m "not slow"` (`905 passed, 17 skipped`).
- Step 1 (`GipformerASR`): đã tích hợp `src/onevoice/components/gipformer_asr.py` (`@register("asr", "gipformer")`, `sherpa-onnx` offline + online streaming), `configs/full_vi_en_gipformer.yaml`, `tests/components/test_gipformer_asr.py` (28/28 pass, `ruff` sạch). Đang chạy Step 2 (`vibert-capu` ONNX) & Step 3 (`hynt/Zipformer-30M-RNNT-Streaming-6000h`).
