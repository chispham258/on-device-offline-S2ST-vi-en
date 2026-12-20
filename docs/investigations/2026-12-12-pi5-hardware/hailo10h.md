# Hailo-10H experiments

The Pi CPU benchmark remains the reference for the full OneVoice pipeline.
These experiments use DFC 5.4.0 on Kaggle and target the Hailo-10H.

Both complete ASR encoder probes stopped during DFC parsing while
adding the input layers. Before the parser raised a `NoneType` error,
its ONNX Runtime shape-inference step reported a float/int64 mismatch at
`/encoder_embed/Sub` for Gipformer and an int64 output where it expected
float at `/Unsqueeze_9` for Zipformer. The legacy wav2vec2 8-second candidate passed
its ONNX simplification equivalence check and then stopped at a DFC
elementwise add with incompatible translated layouts.

The second experiment isolates the trained Gipformer convolutional subsampling
and ConvNeXt frontend. It used 128 distinct FLEURS validation examples for
calibration and 12 disjoint test examples for verification. The original
and rewritten FP32 frontend outputs agreed within 1.15e-5 absolute error.
The first attempt completed optimization and failed because the worker
environment did not define `USER`. The retry produced a frontend HEF.

The first CLI smoke log contains an error because it invoked `run` on a
device that requires `run2`. The subsequent `run2` smoke succeeded.

The 266,240-byte frontend HEF executed 12 real-speech feature tensors on the
Pi's Hailo-10H with finite outputs. Python HailoRT wall latency was 20.47 ms p50
and 20.55 ms p95. The same frontend in FP32 ORT with two CPU threads measured
77.45 ms p50 and 77.72 ms p95. The Hailo-10H CLI `run2` smoke separately
reported 9.74 ms hardware latency and 12.28 ms overall latency.

The frontend failed numerical parity. Mean cosine similarity to the FP32
outputs was 0.5858 and mean normalized L2 error was 7.79. Manual UINT8
quantization and dequantization produced identical outputs to the FLOAT32
runtime interface. These results apply only to the isolated frontend. There
is no verified end-to-end ASR quality or latency result for the HEF.

The DFC log records 64 entries for calibration statistics and 128 for
quantization-aware fine-tuning, below the requested 1,024. It also flags the
input feature range. These observations do not establish the cause of the
hardware parity failure. The DFC output SNR of 16.46 dB is an internal
optimization metric and does not replace a comparison against the original
ONNX outputs on the same verification inputs. That comparison still needs a
DFC emulator run before the remaining discrepancy can be localized.

[Structured results](hailo10h.json)

- [Full-encoder experiment logs](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/onevoice-pi5-hailo-dfc54-20261212.tar.gz)
- [Frontend HEF and compiler archive](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/onevoice-gipformer-frontend-dfc54-1212-v2.tar.gz)
- [Pi hardware verification](https://github.com/justasillyboy/edge-board-handoff-2026-12/releases/download/handoff-2026-12-11/onevoice-gipformer-frontend-pi5-hardware-1212.tar.gz)
