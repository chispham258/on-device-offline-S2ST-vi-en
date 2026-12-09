# OneVoice — Project Knowledge

Living state for the OneVoice S2S benchmark framework. Short by design: one
line per closed decision. Full pre-2026-11-22 text (every rationale, every
table) is in `docs/archive/KNOWLEDGE-full-2026-11-22.md`; doc map in
`docs/INDEX.md`. Spec of record:
`docs/superpowers/specs/2026-08-01-onevoice-benchmark-framework-design.md`.

## Current status

**Now (2026-11-22).** Pre-deploy optimisation of the vi->en pipeline on the
Mac, then on-device work on **Raspberry Pi 5 16 GB + AI HAT+ 2 (Hailo-10H)**
first, **Jetson Orin 32 GB** second (D89, D92). Snapdragon dropped.

Default vi->en pipeline, `configs/full_vi_en_hybrid_async.yaml`:

| Stage | Component | Decision |
|---|---|---|
| VAD | Silero, 700 ms min silence | see D43 |
| ASR | `nguyenvulebinh/wav2vec2-base-vietnamese-250h` + 4-gram KenLM (1.36 GB, CC-BY-NC), pyctcdecode beam 100 | see D80 |
| MT | `VietAI/envit5-translation` on CTranslate2 float32 (`models/envit5-ct2-float32`) | see D68, D91 |
| TTS | Piper via `language_router` (en: `en_US-lessac-medium`); vi target uses VieNeu | see D79, D86 |

Full-200 quality (D80): **BLEU 17.51**, chrF 50.59, **COMET 0.7545**, WER norm
**0.1373**, pipeline RTF p50 0.196. Latency on M1 (O0): post-speech p50 2275 ms,
p95 5795 ms; **120/200 > 2000 ms**. Stages run sequentially per utterance
(ASR flush 33 %, MT 37 %, TTS 24 %); ASR flush is the encoder (525 ms), beam
decode only 24 ms (D90).

**Open work, in order**
1. Pipeline optimisation plan `docs/superpowers/plans/2026-11-22-pipeline-optimize.md`:
   L1 done (D90/D91), L2 dropped, L3 (encoder backend) device-dependent,
   L4 TTS first audio not started; segment-level overlap closed (D93).
2. Pi 5 CPU run: kit built (D94, `deploy/pi5/README.md`); Pi set up 2026-11-24
   (`ssh pi5`, repo `/mnt/usb/OneVoiceDemo`, env on SD). 1-utt smoke matches
   D80 text; full-200 not run yet (stopped at 4/200, resumes). Hailo-10H driver
   loaded 2026-11-30 (`hailo1x_pci`, node `/dev/h1x-0`, HailoRT/FW 5.5.0). GenAI HEFs
   closed by D95. Two plans run in parallel: CPU `docs/superpowers/plans/2026-11-27-pi5-cpu-optimize.md`
   (Mac + Pi) and Hailo encoder `docs/superpowers/plans/2026-11-30-pi5-hailo-encoder.md`
   (x86 Linux DFC host, then Pi).
3. BLEU > 20 track: only PhoWhisper-large reaches it (20.26, D83) and it is 5.5x
   too slow on host. Small Whisper variants lose to D80 (PhoWhisper-base WER
   0.211, small 0.191 vs 0.137 on fixed-22; `docs/investigations/2026-10-22-asr-mt-bakeoff/report.md`).
4. Device role per slot/gate is owner-open.

**Paused / parked.** Phase 6C MOS (D69–D78, Q9): paused since D79, read
D77, D78, Q9 before resuming. MT zh->vi, ko->vi blocked (D67). TTS en/zh/ko
registry decision deferred (D69). ASR D60 selection unresolved (D61).

**Working rules that bite.** Never commit `CLAUDE.md` (owner edit),
`test_survey/`, `DMH_OVC/`; no `Co-Authored-By` trailer. Lint `src tests
scripts` (untracked `DMH_OVC/` fails repo-wide ruff). Default-config changes
need owner OK. Envs: `.venv` main (CT2, pyctcdecode, kenlm), `.venv-e2e`,
`.venv-mt` (COMET via `scripts/score_comet.py`), `.venv-tts-vieneu`
(`onnxruntime<1.23`), `.venv-ort` (ORT 1.32, ONNX probes). Screening protocol:
fixed-22 (`corpora/fleurs_vi_en_200/refs_screen22.jsonl`), paired base/candidate
reps run sequentially, pooled paired bootstrap; full-200 before any default change.
Screen runner: `runs/bakeoff_vi_en/run_arm.py --base-config ... --refs ... --out ...`.

| Phase | Scope | Status |
|---|---|---|
| 0–3 | Scaffolding, evaluator, interfaces/registry/config, dummy pipeline | Gates passed (import, ruff, pytest; CI run 30777808315) |
| 4 | Model integration: Whisper, Opus-MT/m2m100/NLLB, Piper/MMS, Silero | Gate passed 2026-08-04 (10/10 criteria; CI run 30872311456) |
| 4.1 | Framework hardening F1–F6 | Closed, framework frozen (D50); `docs/PHASE_4_1_CLOSING_REPORT.md` |
| 5.0 | Whisper checkpoint quality reference | Closed: `turbo` is quality reference (D51) |
| 6 | Track A selection per slot + async pipeline | **In progress** |
| 7–8 | Device port | Started as on-device plan (D89, D92); not designed |

| Slot / direction | Status |
|---|---|
| ASR vi->en | Working candidate wav2vec2 + LM (D80); turbo quality reference; D60 selection unresolved (D61) |
| MT vi->en, en->vi | `envit5-translation` (D65, D68); CT2 backend default for vi->en (D91) |
| MT vi->zh, vi->ko | `madlad400-3b-mt` (D65) |
| MT zh->vi, ko->vi | Blocked: Gate D / no corpus (D67) |
| TTS vi | `vieneu` (VieNeu-TTS v3 Turbo, voice `Mai Anh`), owner decision without MOS (D79) |
| TTS en/zh/ko | Piper voices in use; registry decision deferred (D69) |

## Decision ledger

One line each; full rationale in the archive file. "Superseded" names the row
that replaced it.

| # | Decision | Status |
|---|---|---|
| D1 | Mac-only development | Rationale (no Snapdragon) superseded by D89 |
| D2 | Synthetic fixtures as first dataset | Done |
| D3 | First session scoped to Phases 0–3 | Done |
| D4 | vi<->en both directions first-class | Active |
| D5 | Evaluator decoupled from pipeline via run manifest; evaluator imports no model/pipeline code | Active |
| D6 | Streaming-shaped interfaces `push/flush/reset`; batch models buffer until `flush` | Active |
| D7 | COMET optional extra, lazy import; scored by `scripts/score_comet.py`, not inside `evaluate()` | Active |
| D8 | Sequential driver first, async later | Async driver built (Phase 6) |
| D9 | Internal latency target 1500 ms vs 2000 ms limit | Framing corrected by D53 |
| D10 | Fixtures carry ground-truth speech boundaries, asserted against VAD | Active (EnergyVAD, D43) |
| D11 | `models` extra declared only when first model dependency exists | Done |
| D12 | Pivot MT is `PivotMT` composing two `BaseMT`, not driver branching | Active |
| D13 | vi<->en direct; vi->zh/ko, ko->vi pivot via en, m2m100 as competitor | Superseded in practice by D65/D68 selections |
| D14 | BLEU tokenizer by target: `13a` vi/en, `zh`, `ko-mecab` (raise if missing); chrF always | Active |
| D15 | `push()`/`flush()` return concrete `Sequence`, never generators | Active |
| D16 | `push()` after `flush()` raises until `reset()` | Active |
| D17 | Duplicate `(kind, name)` registration raises | Active |
| D18 | Dummy ASR derives text from audio, not a script | Active |
| D19 | Fixture audio via stdlib `wave` + numpy | Active |
| D20 | Dummy VAD is energy-based | Active |
| D21 | Benchmark interface/evaluator frozen; changes only via correctness exception | Active (see D50) |
| D22 | Model licences are not a selection gate (Q1); recorded as cost facts | Active |
| D23 | Piper `vi_VN-vais1000-medium` primary vi TTS baseline | Superseded by D79 |
| D24 | Q6 limitation statement composed outside `onevoice.eval` | Active |
| D25 | Q6 statement names what it does not affect | Active |
| D26 | `tests/test_rollback.py` runs every `configs/rollback_*.yaml` | Active |
| D27 | `whisper-small` reference ASR config | Superseded by D51 |
| D28 | Component benchmarks archive raw hypotheses per utterance (JSONL) | Active |
| D29 | `onevoice.mt_benchmark` scores MT on gold source (ceiling, `MT_ONLY_CAVEAT`) | Active |
| D30 | `experiment.notes` rendered beside every figure | Active |
| D31 | Benchmarks archive synthesized audio | Active |
| D32 | Correctness exception: certification `deterministic` flag; stochastic TTS length ratio <= 1.6x | Active |
| D33 | Components may implement `provenance()`, recorded in `metadata.json` | Active (schema D46) |
| D34 | `provenance()` expected from Phase 5; run reproducible from metadata | Active |
| D35 | TTS backends compared by one neutral instrument | Active |
| D36 | MeloTTS dropped (transformers pin conflict); Piper covers vi/en/zh/ko | Active |
| D37 | `tts_benchmark` names no backend in code (test-enforced) | Active |
| D38 | Manifests declare `boundary_source` sidecar; D10 assertion only when independent (`docs/BOUNDARY_METHODOLOGY.md`) | Active |
| D39 | FLEURS is the corpus; CoVoST2 rejected (no Vietnamese) | Active |
| D40 | Runs checkpoint per utterance, resume; metadata records `complete`/`resumed` | Active |
| D41 | Metadata records wall clock and host facts | Active |
| D42 | ASR gating replays from VAD `t_audio` via 500 ms `LookbackBuffer`; underrun raises (closes Q7) | Active |
| D43 | Silero is end-to-end VAD; EnergyVAD stays the D10-certified detector | Active |
| D44 | F1: VAD certification uses non-silent stimulus; 5 broken detectors must fail by timestamp | Active |
| D45 | F2 exception: `pipeline_rtf` (`stream_start->tts_done`) added beside `rtf`; `streaming_cost` paired | Active |
| D46 | F4: one provenance schema (`docs/PROVENANCE.md`); needs immutable anchor; `revision` distinct from `commit_hash` | Active |
| D47 | F6: runs record `config_hash`, `refs_hash`, framework commit/dirty, `config.snapshot.yaml` | Active |
| D48 | F3: `docs/INTERPRETATION.md`; paired bootstrap CI for comparisons; classification smoke/development/selection | Active |
| D49 | F5: `wer_normalized`/`cer_normalized` beside raw; `empty_outputs` count | Active |
| D50 | Phase 4.1 closed; framework changes only via correctness-exception process | Active |
| D51 | `whisper-large-v3-turbo` is quality reference checkpoint, not deployment model | Active |
| D52 | Phase 6 question: can the quality reference deploy within constraints | Context; deployment candidate is D80 |
| D53 | 2.0 s is a graded penalty, not a hard limit; 1500 ms stays an engineering target | Active |
| D54 | Quality-first order; tracks A quality / B system / C deployment never collapsed | Active (Qualcomm Track C moot after D89) |
| D55 | COMET required before any Track A selection (Gate 0) | Active |
| D56 | Gate D: >= 2 architecture families, >= 1 outside incumbent's family | Active |
| D57 | Components expose requested and effective precision/provider/device metadata | Active |
| D58 | Language-coverage evidence ranked `unverified` ... `output_tested` | Active |
| D59 | Five capability dimensions never collapsed (coverage, eval/deploy coverage, quality, performance) | Active |
| D60 | Selection hierarchy; delta = k x resolution, k = 1.5, per slot/metric/direction | Active |
| D61 | ASR vi->en selection UNRESOLVED; n=400 escalation not run; turbo working reference | Active |
| D62 | COMET primary for vi->en, vi->ko; chrF primary for vi->zh | Active |
| D63 | Post-hoc "cannot win" stopping rule not adopted | Active |
| D64 | Long runs use isolated env (`UV_PROJECT_ENVIRONMENT`); no `uv sync` mid-run | Active |
| D65 | MT: madlad400-3b selected vi->zh, vi->ko; vi->en no selection then (envit5 later via D66) | Active |
| D66 | Q8 fix: only decision-relevant unresolved candidates block selection | Active |
| D67 | en->vi track opened (COMET gate passed, delta 0.0183); zh->vi, ko->vi blocked | Active |
| D68 | en->vi: `envit5-translation` selected; madlad errored (execution failure, not a verdict) | Active |
| D69 | 6A TTS preregistration frozen: piper incumbent vs mms-tts-vie, f5 | Paused (D79) |
| D70 | 6B vi MOS manifest, n=40 (`corpora/tts_mos_vi_40/manifest.jsonl`) | Paused |
| D71 | Stimulus prep frozen (resample->degrade->normalise->encode) | Loudness superseded by D72 |
| D72 | Loudness -26 LUFS, -1 dBFS ceiling | Paused |
| D73 | Cloning-TTS checkpoint anchor is Hub commit or nothing | Active |
| D74 | Panel delivery offline HTML, Huggins headphone screen | Paused |
| D75 | Panel exclusion readings fixed | Paused |
| D76 | Unscored stereo check before headphone screen | Paused |
| D77 | Short 20-trial sessions, 8 blocks, >= 8 raters/block | Rater count superseded by D78 |
| D78 | Single-rater panel is official 6C result (post-hoc, report as such) | Paused; sub-decisions Q9 |
| D79 | VieNeu-TTS v3 Turbo is vi TTS, voice `Mai Anh`, no MOS (`.venv-tts-vieneu`) | Active |
| D80 | ASR vi->en working candidate: wav2vec2-vi-250h + 4-gram KenLM, beam 100, alpha 0.5, beta 1.5; full-200 BLEU 17.51 / COMET 0.7545 / WER 0.1373 / RTF 0.196. Not a D60 selection; LM kept unpruned | Active |
| D81 | BLEU gap attribution: ASR model 98.6 %, VAD 1.4 %, integration 0; names/numbers are the costly errors (gold-MT 23.86) | Active finding |
| D82 | PhoWhisper fixed-22: large speed_fallback (BLEU 17.40, RTF 1.79), medium reject | Closed |
| D83 | PhoWhisper-large full-200: BLEU 20.26 [18.34, 22.30], COMET 0.7907, WER 0.0912, RTF 1.078 -> quality pass, speed fail | Closed; quality-only |
| D84 | PhoWhisper-large CT2 decode flags: no variant >= 1.25x; speed needs backend/device work | Closed |
| D85 | Argos vi->en MT: COMET 0.6903 < 0.75 -> screen reject (latency fallback only) | Closed |
| D86 | O1 sentence-chunked English Piper: first audio -140 ms but RTF worse -> opt-in only | Closed |
| D87 | O2 incremental wav2vec2 encoder: all quality margins fail -> opt-in only | Closed |
| D88 | M1 number/date ITN on MT input: full-200 proxy +0.26 BLEU (17.77), gate 18.51 fails -> closed, not deployed | Closed |
| D89 | Targets are Jetson Orin 32 GB + Raspberry Pi 5 16 GB; Snapdragon dropped (owner) | Active |
| D90 | envit5 CTranslate2 float32 backend: byte-identical (66/66, 200/200), MT -19 %, post-speech -171 ms; int8 rejected (COMET -0.010); beam width not a lever; ORT encoder 2.2x slower on M1 (`docs/investigations/2026-11-22-pipeline-optimize/report.md`) | Active |
| D91 | CT2 float32 made default vi->en MT; owner waived the 25 % speed gate for this change only | Active |
| D92 | Pi 5 has AI HAT+ 2 (Hailo-10H, 8 GB): HEF models only, compiled on x86 Linux; envit5 stays on CPU; wav2vec2 encoder is NPU candidate (Assumed until measured) | Active |
| D93 | Segment-level stage overlap closed at Stage 0, 2026-11-22: offline full-200 proxy seg700 BLEU 15.56 (Δ -1.95 [-2.85, -1.04]), COMET 0.7170, WER 0.1492 vs D80 17.51 / 0.7545 / 0.1373 — every gate fails (seg400 worse); cutting at VAD segments loses LM/MT context. No source change (`docs/investigations/2026-11-22-segment-overlap/report.md`) | Closed |
| D94 | Pi 5 deployment kit (`deploy/pi5/`): rsync push, aarch64 uv env pinned to the Mac D80 versions, sha256 model lock + HF commit pins, offline bench recording device state (governor, temp, throttle, HAT presence). CPU only. Mac check: 22/22 hyps identical to D80 | Active |
| D95 | Hailo-10H GenAI HEFs closed for vi->en, 2026-11-30 spike (fixed-22, Pi 5): Whisper-Small/Base on Hailo fail Vietnamese (TRANSLATE BLEU 2.99/0.42, TRANSCRIBE WERn 0.602); Qwen3-4B MT on D80 ASR text BLEU 15.36 / chrF 48.21 (≈ envit5 14.55 / 49.23) but 11.5 s p50 per sentence, 75 s cold load. Next NPU lever is the D80 wav2vec2 encoder HEF (plan `2026-11-30-pi5-hailo-encoder.md`); CPU plan `2026-11-27-pi5-cpu-optimize.md` continues in parallel (`docs/investigations/2026-11-30-pi5-hailo-spike/report.md`) | Active |
| D96 | Pi 5 thread counts, 2026-12-05 T3 sweep (fixed-22, governor performance, 2 rounds): ASR torch_threads=2 + MT CT2 intra_threads=2 (`configs/pi5/threads_a2_m2.yaml`) cuts e2s p50 10.2 s → 5.5 s (Δ −4.79/−4.69 s, CI < 0 both rounds), pipeline RTF 1.03 → 0.55, MT flush −63 %, 22/22 hyps identical. Default 4/4 oversubscribes the 4 cores; CT2 fp32 is 2.7× slower at 4 threads than 2. Full-200 confirmed: 200/200 hyps identical, BLEU 17.51, e2s p50 11.8 s → 6.5 s (Δ −5.28 s [−6.31, −5.13]), RTF 1.04 → 0.60; adopted for Pi 5 (`docs/investigations/2026-11-27-pi5-cpu-optimize/report.md` §Threads) | Active |
| D97 | Pi 5 sentence-chunked English Piper (`configs/pi5/tts_chunk.yaml`, a2_m2 + chunking), 2026-12-05 screen22 2 reps: TTS process −26/−28 %, e2s p50 Δ −314 [−492, −19] / −287 [−549, −48] ms, pipeline RTF flat (±0.002), 22/22 hyps. D86's Mac RTF regression does not appear on Pi; adopted for Pi 5 (report §TTS) | Active |
| D98 | Pi 5 CT2 int8 envit5 (`configs/pi5/mt_int8.yaml`), 2026-12-05 full-200 vs a2_m2: BLEU 17.51→17.41, chrF −0.01, COMET 0.7545→0.7547, all D87 margins hold; MT flush −64.7 %, e2s p50 6.53→4.53 s (Δ −2.00 s [−2.27, −1.73]), RTF 0.60→0.41, RSS −0.8 GB. Reverses D90's int8 reject (n=22 Mac) for Pi 5; adopted (report §MT) | Active |
| D99 | Pi 5 combined CPU config (`configs/pi5/combined.yaml` = D96 + D97 + D98), 2026-12-06 full-200 ×2 sustained: e2s p50 11.81 → 4.07 / 4.13 s (Δ −7.74 s [−8.89, −7.53]), p95 21.2 → 7.2 s, RTF 1.04 → 0.41, RSS 4.5 → 3.6 GB, BLEU 17.41 / COMET 0.7547 / WERn unchanged, throttle 0x0. Still 200/200 > 2 s; remaining 4.1 s = ASR 2.5 + MT 1.1 + TTS 0.5 → Hailo encoder next. Recommended as Pi 5 config, pending owner OK (report §Combined) | Proposed |
| D100 | Owner approved Version A (`configs/full_vi_en_gipformer.yaml`: `Gipformer1.5-68M-rnnt` + `EnViT5 CT2 int8` + `Piper`) as default `vi->en` on 2026-12-08 (`scripts/bench_device.py` updated). Full-200 Mac M1: BLEU 20.13, COMET 0.7843, WERn 0.0938, e2s p50 1021 ms, pipeline_rtf 0.111, 0/200 empty; Pi 5 confirmation pending (`docs/PROPOSAL_GIPFORMER_OFFLINE_STREAMING.md`) | Active |
| D101 | Full-200 `en->vi` E2E (`fleurs_en_vi_200`, Mac M1, 2026-12-08): `configs/full_en_vi_faster_whisper.yaml` (`base.en` CT2 int8 + EnViT5 CT2 int8 + Piper vi) achieves WERn 0.1174, BLEU 30.23, COMET 0.8120, Term-Acc 0.8406, e2s p50 1132 ms, RTF 0.1395, 0/200 empty; `configs/full_en_vi_gipformer.yaml` (`zipformer-gigaspeech` int8) achieves WERn 0.1834, BLEU 30.48, COMET 0.7922, e2s p50 578 ms, RTF 0.0736, 0/200 empty (`docs/investigations/2026-12-08-en-vi-bidirectional/report.md`) | Active |
| D102 | Real-time 1.0x pacing harness (`real_time=True` in `async_pipeline.py`, `--real-time` in `bench_device.py`, `signed_end_to_speech_ms` in `timing.py`), paired `screen22` Mac M1 2026-12-08: Version B (`zipformer_streaming`) achieves `signed_e2s` p50 `-3907.4 ms` (20/22 before `speech_end`) vs Version A (`gipformer_offline`) `+681.1 ms` — paired median `-4283.8 ms` (95% CI `[-6833.7, -3277.3]`), passing Proposal §8 Step 2 (`>= 300 ms` gate). Both modes kept (`docs/investigations/2026-12-08-realtime-harness/report.md`) | Active |

## Assumed claims

Not measured by us. Promote only with a linked measurement on hardware we control.

| Claim | Value | Source |
|---|---|---|
| Streaming ASR / MT / TTS stage latency | 300–400 / 200–300 / 200–300 ms | `deep-research-report.md` |
| Total end-to-speech latency | ~1.2 s | `deep-research-report.md` |
| INT8 size reduction / NPU speedup | ~4x / ~3x (unrelated claims, never merge) | `deep-research-report.md`, `GPT_suggestion.md` |
| Hailo-10H runs Whisper-base; larger Whisper possible | vendor claim | Raspberry Pi / Hailo announcements, 2026-01 |
| BLEU >= 30, COMET >= 0.70, WER <= 25 %, MOS >= 3.8 targets | — | `GPT_suggestion.md` (not evidence) |

## Verified measurements

All host = Apple M1 16 GB unless stated. Device rows name the device. Older
measurement tables (Phase 4 MT/TTS/VAD smoke, Phase 5.0 Whisper sweep, ASR
track n=200) are in the archive file and their `docs/benchmarks/` reports.

| Measurement | Result | Evidence |
|---|---|---|
| Phase 5.0 Whisper, n=200 | turbo WER norm 0.0908, COMET 0.7220; small 0.2245 / 0.5992 | `docs/benchmarks/2026-08-06-phase5-0-whisper-checkpoint-selection.md` |
| ASR vi->en track n=200 | vs turbo: phowhisper-large, seamless unresolved; small, wav2vec2 (no LM) inferior | `docs/benchmarks/2026-08-14-asr-vi-en-track-result.md` |
| D80 pipeline full-200 | BLEU 17.51, chrF 50.59, COMET 0.7545, WER 0.1373, RTF p50 0.196; turbo+envit5 17.14 / 0.7602 / 0.0981 / 0.880 | `docs/investigations/2026-10-22-asr-mt-bakeoff/report.md` |
| D80 resources | init 6.4–7.0 s warm, peak RSS 1.79 GB (worst utt 2.36 GB) | `docs/investigations/2026-10-22-asr-mt-bakeoff/g3-deployment.md` |
| PhoWhisper-large full-200 | BLEU 20.26, COMET 0.7907, RTF 1.078 | D83, `docs/investigations/2026-10-23-bleu20-step3b-phowhisper/report.md` |
| Post-speech latency full-200 | p50 2275 ms, p95 5795 ms, 120/200 > 2000 ms | `docs/investigations/2026-10-24-o0-pipeline-timing/` |
| Stage 0 profile + CT2 | encoder 525 ms, decode 24 ms; CT2 MT ratio 0.810 | D90 report |
| D80 on Pi 5 full-200 (CPU, 2026-11-30) | 200/200 hyps = Mac D80; e2s p50 11807 / p95 21208 ms, 200/200 > 2000 ms; pipeline RTF p50 1.039; MT 8.5 s (65 %), ASR 2.9 s, TTS 0.84 s; Pi/Mac 5.2× e2s, MT 9.5–15×; MT int8 1888 vs fp32 7063 ms (BLEU −0.88 on 22) | `docs/investigations/2026-11-27-pi5-cpu-optimize/report.md` |
| Silero vs Energy VAD n=50 | WER 0.29 vs 0.61, 0 vs 12 empty | `docs/benchmarks/2026-08-04-task11-silero.md` |
| Piper vs MMS vi TTS n=50 | latency p50 241 vs 2904 ms | `docs/benchmarks/2026-08-04-tts-piper.md`, `...-tts-mms.md` |

Rule kept from the ASR track: `wer_normalized` stays primary; raw WER measures
text convention, not accuracy.

## Model registry (HF-verified)

Hub facts (licence, size), not performance. Detailed 2026-08-01 tables
(Whisper sizes, Opus-MT legs, MeloTTS, MMS) are in the archive file.

| Model | Role | Licence | Size |
|---|---|---|---|
| `nguyenvulebinh/wav2vec2-base-vietnamese-250h` + `vi_lm_4grams.bin` | ASR (D80) | CC-BY-NC-4.0 | ~95M + 1.36 GB LM |
| `openai/whisper-large-v3-turbo` | ASR quality reference | MIT | 808.9M |
| `vinai/PhoWhisper-{base,small,medium,large}` | ASR candidates | BSD-3 | CT2 INT8 in `models/` |
| `VietAI/envit5-translation` | MT vi<->en | OpenRAIL | CT2 in `models/envit5-ct2-*` |
| `google/madlad400-3b-mt` | MT vi->zh, vi->ko | Apache-2.0 | 3B |
| `pnnbao-ump/VieNeu-TTS-v3-Turbo` | TTS vi | Apache-2.0 | ONNX |
| Piper `rhasspy/piper-voices` (vi/en/zh/ko) | TTS | MIT | ONNX |

Lessons kept: `opus-mt-en-ko` does not exist (`opus-mt-tc-big-en-ko`); no
`opus-mt-vi-zh`; Opus-MT licences vary per repo; MeloTTS repos are all tagged
`language: ko`; `GPT_suggestion.md` misattributes MMS.

## Open questions

| # | Question | Blocks | Status |
|---|---|---|---|
| Q1 | Do competition rules permit CC-BY-NC models? | — | **Resolved 2026-08-03 (D22)**: licences are not a gate |
| Q2 | Vietnamese TTS quality under a usable licence | 6C | Answered in practice by D79 (VieNeu), quality unmeasured while 6C paused |
| Q3 | Streaming MT revision policy (commit vs retract a spoken partial) | Phase 6 | Open |
| Q4 | MOS panel recruitment | 6C | Superseded for vi by D78 (one rater); no recruitment |
| Q5 | Noise-robustness fixtures (target is noisy worksites; corpora are clean) | — | Open |
| Q6 | RTF/latency blind to work inside `push()` | — | Partially closed by D45; stage stamps added 2026-08-19 (`7642321`), observational only |
| Q7 | ASR gating ignored VAD `t_audio` | — | **Closed by D42** |
| Q8 | Selection hierarchy short-circuited on any unresolved comparison | — | **Resolved by D66** |
| Q9 | Single-rater panel analysis: (a) pilot data deleted, not official; (b) anchor rule failed — keep, re-rate or amend; (c) utterance-only bootstrap; (d) pool repeats or first session per block | 6C | Open; owner decides before any code |
