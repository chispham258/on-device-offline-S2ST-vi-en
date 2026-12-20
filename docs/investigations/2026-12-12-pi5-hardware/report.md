# OneVoice Raspberry Pi 5 benchmark

Measured December 11–12, 2026 (UTC+7) on Raspberry Pi 5 16 GB, governor
`ondemand`, using offline CPU inference from framework commit
`cd797ecc617b2c2355875bcc4984a06dfa34fad4`. The Vietnamese-to-English pair uses
Silero, EnViT5 CTranslate2 INT8 and Piper, with Gipformer in A and streaming
Zipformer plus LA-2 in B. Their configured VAD minimum-silence windows are
450 ms and 700 ms, respectively. English-to-Vietnamese compares the GigaSpeech
Zipformer INT8 export and Faster-Whisper base.en, with the shared TTS and MT
stages configured for Vietnamese. In a separate Hailo DFC 5.4.0 experiment,
the full encoders failed during parsing. A frontend-only Gipformer HEF built
and ran on the Pi but failed numerical parity against FP32. See the
[Hailo experiments](hailo10h.md) for the compiler and runtime logs.

## Vietnamese to English, real-time-paced FLEURS full200

| Metric | A, Gipformer | B, Zipformer + LA-2 |
|---|---:|---:|
| Successful utterances | 200/200 | 200/200 |
| Signed first synthesized audio relative to detected speech end, p50 | +2.31 s | −3.38 s |
| Signed first synthesized audio relative to detected speech end, p95 | +3.77 s | +2.35 s |
| Utterances with synthesized audio before detected speech end | 0/200 | 154/200 |
| Time from detected speech end to completed synthesis, p50 | 2.68 s | 3.86 s |
| Normalized ASR WER | 9.38% | 12.04% |
| BLEU | 19.64 | 18.00 |

B's paired median time to first synthesized audio was 5.52 s earlier
(95% bootstrap CI 4.57–6.37 s earlier). B's paired median time to completed
synthesis was 1.17 s longer (95% CI 1.01–1.40 s longer).
The difference between the two signed first-audio medians was 5.69 s.

## Fast-feed FLEURS full200

| Configuration | Success | BLEU | Normalized ASR WER | First synthesized audio after speech end, p50 | Pipeline RTF, p50 |
|---|---:|---:|---:|---:|---:|
| Vietnamese → English, A | 200/200 | 19.64 | 9.38% | 2.34 s | 0.258 |
| Vietnamese → English, B | 200/200 | 18.00 | 12.04% | 2.78 s | 0.966 |
| English → Vietnamese, Zipformer INT8 | 200/200 | 29.96 | 18.45% | 2.15 s | 0.287 |
| English → Vietnamese, Faster-Whisper base.en | 200/200 | 29.99 | 11.99% | 4.14 s | 0.526 |

The test harness stamps first synthesized audio and completion of TTS work.
It does not measure playback hardware. The fast-feed B run resumed after the
original time limit using the retained utterance records. Its saved device wall
time covers the resumed process only. A ran before B, so the pair does not
estimate run-order effects. The device flags sampled before and after the
retained runs were `0x0`. All comparisons use the fixed FLEURS references
recorded in [results.json](results.json).

## Reproduction and evidence

Use the existing `scripts.bench_device` entry point at the framework commit
above, with HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Pass --real-time
for the paced runs, and select the matching FLEURS reference file with --refs.
The accompanying configuration snapshots point to the local ASR and MT
model directories relative to the repository root. The Vi→En model and reference
digests are in [inputs.sha256](inputs.sha256). The JSON records ASR revisions,
reference hashes, per-arm timing and paired bootstrap results. Raw records and
synthesized audio stay in the private release assets.

- [Private board handoff release](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/tag/handoff-2026-12-11)
- [200-utterance paced comparison](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/pi5-onevoice-ab-full200-paced.tar.gz)
- [200-utterance fast-feed comparison](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/pi5-onevoice-ab-full200.tar.gz)
- [English-to-Vietnamese raw runs](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/pi5-onevoice-en-vi.tar.gz)
