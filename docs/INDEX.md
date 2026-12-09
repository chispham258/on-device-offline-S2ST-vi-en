# Docs index

One line per doc. Start at `docs/KNOWLEDGE.md` (current state + ledger).
Closed docs are frozen evidence: they are linked from the ledger and are not
edited. Status: **active** = current reference; **closed** = finished,
historical; **superseded** = replaced (by what); **paused** = may resume.

## Reference (active)

| Doc | What | Status |
|---|---|---|
| `KNOWLEDGE.md` | Current status, decision ledger D1–D99, open questions | active |
| `TECHNICAL_PROPOSAL.md` | Technical proposal tổng thể (D1–D99: kiến trúc, số liệu đo, lộ trình Pi 5 / Hailo / Jetson) | active |
| `PROPOSAL_GIPFORMER_OFFLINE_STREAMING.md` | Proposal Dual-mode GipformerASR (offline vs streaming): kiến trúc, 17 thí nghiệm, multi-dataset 550 câu × 2, LID 2 chiều, đánh giá & lộ trình | active |
| `superpowers/specs/2026-08-01-onevoice-benchmark-framework-design.md` | Spec of record (framework); Snapdragon target superseded by D89 | active |
| `PROVENANCE.md` | Provenance schema (D46) | active |
| `INTERPRETATION.md` | Evidence/conclusion policy, bootstrap, classification (D48) | active |
| `BOUNDARY_METHODOLOGY.md` | Manifest `boundary_source` rules (D38) | active |
| `MODEL_TRIAL_ARCHIVE.md` | Evidence-retention checklist for model trials | active |
| `superpowers/specs/2026-08-14-evaluation-protocol.md` | Selection protocol (D60) | active |
| `superpowers/specs/2026-08-14-evaluation-substrate.md` | Corpora and coverage (D59) | active |
| `superpowers/specs/2026-10-20-phase6-async-pipeline-design.md` | Async per-stage pipeline design | active |
| `superpowers/plans/2026-11-22-pipeline-optimize.md` | Current pre-deploy optimisation plan (L1–L4) | **active, in progress** |
| `superpowers/plans/2026-11-22-segment-overlap.md`, `investigations/2026-11-22-segment-overlap/` | Segment-level overlap: Stage 0 proxy failed every gate | closed (D93) |
| `superpowers/plans/2026-11-23-pi5-deploy-kit.md`, `../deploy/pi5/README.md` | Pi 5 CPU deployment kit and runbook (D94) | active, waits for device |
| `investigations/2026-11-22-pipeline-optimize/report.md` | Stage 0 profile + envit5 CT2 (D90, D91) | active |
| `investigations/2026-10-22-asr-mt-bakeoff/report.md`, `g3-deployment.md` | D80 selection evidence, PhoWhisper base/small, resources | active |
| `investigations/2026-10-24-o0-pipeline-timing/report.md` | Post-speech latency breakdown (2275 ms p50) | active |
| `investigations/2026-10-24-vi-en-edge-pipeline-proposal.md` | Edge cascade candidates and overlap ideas | active (Snapdragon parts moot) |
| `investigations/2026-10-23-bleu20-error-attribution/report.md` | BLEU gap is ASR names/numbers (D81) | active |
| `investigations/2026-11-27-pi5-cpu-optimize/report.md` | Pi 5 CPU baseline & optimisation T0–T7 (D96–D99) | active |
| `investigations/2026-11-30-pi5-hailo-spike/report.md` | Hailo-10H GenAI HEF spike (D95) | closed (D95) |
| `investigations/2026-11-30-pi5-diagnosis/report.md` | Pi 5 latency diagnosis & thread_probe | active |
| `investigations/2026-11-30-hailo-encoder/report.md` | Hailo-10H wav2vec2 encoder Arm B + DFC 5.4 Kaggle job | active |
| `investigations/2026-12-06-module-optimization-survey/report.md` | Khảo sát paper & kỹ thuật tối ưu từng module (STT/MT/TTS) | active |
| `investigations/2026-12-06-paper-study/report.md` | Paper Study chuyên sâu 5 paper lõi (ChunkFormer, Emformer, LA-2, AlignAtt, Deep-Shallow) | active |
| `investigations/2026-12-06-mac-experiments/report.md` | Thực nghiệm Mac (ORT int8, SimulMT LA-2, ChunkFormer-vi) & Kaggle DFC 5.4 | active |
| `investigations/2026-12-07-ood-validation/report.md` | Kiểm chứng OOD đa miền (FLEURS/Zalo/VietMed/ESC-50/IWSLT15) cho Gipformer1.5, GTCRN, Punctuation | active |
| `investigations/2026-12-07-step2-3-punct-streaming/report.md` | Tích hợp GipformerASR, benchmark vibert-capu ONNX int8 & Zipformer-30M-Streaming (50.8 MB) | active |
| `investigations/2026-12-08-en-vi-bidirectional/report.md` | Benchmark en->vi full-200: Zipformer GigaSpeech int8 vs faster-whisper base.en + EnViT5 CT2 int8 + Piper vi | active |
| `investigations/2026-12-08-realtime-harness/report.md` | Real-time 1.0x pacing harness & paired screen22 benchmark: Version B leads Version A by 4.59 s at p50 | active |
| `AGENT_AUTHORING.md` | OpenCode agent/skill authoring (untracked, pending owner) | — |

## Phase 0–4.1 (closed)

| Doc | Status |
|---|---|
| `superpowers/plans/2026-08-0{1,2,3}-phase-{0..4}-*.md` (5 plans) | closed, executed |
| `superpowers/specs/2026-08-03-phase-4-model-integration-design.md` | closed |
| `PHASE_4_REVIEW.md` | closed, audit that led to 4.1 |
| `PHASE_4_1_CLOSING_REPORT.md`, `investigations/F2-*.md`, `F3-*.md`, `F5-*.md` | closed (D44–D50) |
| `benchmarks/2026-08-03-*.md`, `benchmarks/2026-08-04-*.md` | closed, Phase 4 baselines (Silero D43, Piper vs MMS) |

## Phase 5–6 selection tracks (closed unless noted)

| Doc | Status |
|---|---|
| `superpowers/specs/2026-08-06-phase-5-0-whisper-checkpoint-selection.md`, `benchmarks/2026-08-06-phase5-0-*.md` | closed (D51) |
| `superpowers/specs/2026-08-11-phase-6-1-qualcomm-*.md`, `benchmarks/2026-08-10-phase6-1-qualcomm-*.md` | superseded (Snapdragon dropped, D89) |
| `investigations/PHASE_6_READINESS_AUDIT.md`, `PHASE_6_EVIDENCE_AUDIT.md`, `PHASE_6_EVIDENCE_RECONCILIATION{,_2,_3}.md` | closed (D52–D54) |
| `superpowers/plans/2026-08-13-candidate-matrix-and-selection-rules.md`, `superpowers/plans/2026-08-13-model-candidate-evaluation-plan.md` | closed (D56–D60) |
| `superpowers/specs/2026-08-14-asr-vi-en-track-preregistration.md`, `benchmarks/2026-08-14-asr-vi-en-track-result.md`, `investigations/2026-08-14-asr-escalation-review.md` | closed, unresolved (D61) |
| `superpowers/specs/2026-08-15-mt-track-*.md`, `benchmarks/2026-08-15-mt-*.md` | closed (D65) |
| `superpowers/specs/2026-08-15-q8-selection-rule-correction.md` | closed (D66) |
| `superpowers/specs/2026-08-15-en-vi-track-preregistration.md`, `benchmarks/2026-08-15-en-vi-incumbent-baseline.md`, `2026-08-17-en-vi-track-result.md` | closed (D67, D68) |
| `investigations/2026-08-15-next-track-pre-scoring-audit.md`, `2026-08-17-next-track-decision-memo.md` | closed |
| `benchmarks/2026-08-19-full-proposed-vi-en-integration.md` | closed, superseded by D80 pipeline |

## TTS / MOS (paused, D79)

| Doc | Status |
|---|---|
| `superpowers/specs/2026-08-17-tts-*.md` (preregistration, protocol closure, MOS proposal), `investigations/2026-08-17-tts-pre-scoring-readiness.md` | paused (D69–D78, Q9) |
| `investigations/2026-10-22-tts-license-mos/license-audit.md`, `mos-plan.md` | paused |
| `investigations/2026-10-21-multilingual-tts/design.md` | closed, router built |
| `superpowers/plans/2026-10-19-en-vi-end-to-end-vieneu.md` | closed (D79 config) |

## Phase 6 async pipeline and BLEU > 20 (Oct 2026)

| Doc | Status |
|---|---|
| `HANDOFF_2026-10-21-async-pipeline.md` | superseded by KNOWLEDGE.md "Current status" |
| `superpowers/plans/2026-10-19-asr-optimization-phase6.md` | closed |
| `investigations/2026-10-21-asr-1664-slowdown/`, `2026-10-21-mt-deadlock/` | closed, bug fixed (async driver) |
| `superpowers/plans/2026-10-22-vad-d7-d8-quality.md`, `investigations/2026-10-22-vad-d7-d8/` | closed (VAD 700 ms) |
| `superpowers/plans/2026-10-22-asr-mt-bakeoff-rtf.md`, `2026-10-23-asr-wav2vec2-lm.md` | closed (D80) |
| `superpowers/plans/2026-10-23-bleu20-error-attribution.md` | closed (D81) |
| `superpowers/plans/2026-10-23-bleu20-step3a-asr-swap.md`, `investigations/2026-10-23-bleu20-step3a-asr-swap/` | closed, khanhld rejected |
| `superpowers/plans/2026-10-23-bleu20-step3b-phowhisper.md`, `investigations/2026-10-23-bleu20-step3b-phowhisper/` | closed (D82, D83) |
| `superpowers/plans/2026-10-23-bleu20-step3c-targeted-asr.md` | superseded by M1 (D88) |
| `superpowers/plans/2026-10-23-bleu20-step3d-runtime.md`, `investigations/2026-10-24-m0-backend-feasibility/` | paused, waits for devices (D89) |
| `superpowers/plans/2026-10-24-bleu20-large-speed.md` | closed (D84) |
| `superpowers/plans/2026-10-23-pifi-vi-en-experiment.md` | proposed, never executed |
| `superpowers/plans/2026-10-24-o1-sentence-tts.md`, `investigations/2026-10-24-o1-sentence-tts/` | closed (D86) |
| `superpowers/plans/2026-10-25-o2-encoder-cache.md`, `investigations/2026-10-25-o2-encoder-cache/` | closed (D87) |
| `superpowers/plans/2026-10-25-m1-itn-mtinput.md`, `investigations/2026-10-25-m1-itn/` | closed (D88) |
| `benchmarks/2026-10-21-200-*/report.md` | closed, en->vi CPU validation |

## Archive

| Doc | What |
|---|---|
| `archive/KNOWLEDGE-full-2026-11-22.md` | Full KNOWLEDGE.md before the 2026-11-22 condensation (all rationales, all measurement tables) |

Root inputs (`deep-research-report.md`, `GPT_suggestion.md`,
`GEMINI_REVIEW.md`, `DEEPSEEK_REVIEW.md`) are inputs, not ground truth.
