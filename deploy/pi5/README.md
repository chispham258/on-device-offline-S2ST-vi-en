# Raspberry Pi 5 Deployment Kit

Runs the OneVoice offline `vi ↔ en` pipelines on Raspberry Pi 5 (16 GB) CPU:
- **Default `vi → en` Offline:** `configs/full_vi_en_gipformer.yaml` (`Gipformer1.5-68M` + `EnViT5 CT2 int8` + `Piper`)
- **Streaming `vi → en`:** `configs/full_vi_en_zipformer_streaming.yaml` (`Zipformer-30M` + `EnViT5 LA-2` + `Piper`, pass `--real-time`)
- **`en → vi`:** `configs/full_en_vi_faster_whisper.yaml` / `configs/full_en_vi_gipformer.yaml`

Pure CPU is the verified Pi 5 runtime (`--skip-verify` when running `Gipformer`/`Zipformer` configs outside the legacy model lock).

## Before the run

- The Pi also runs the edge-ai stack, which uses the same Hailo NPU and CPU.
  Switch with `deploy/pi5/mode.sh onevoice` (stops edge-ai via its own
  `stop-stack.sh`) and confirm `deploy/pi5/mode.sh check` says ready; switch back
  with `deploy/pi5/mode.sh edge-ai`. OneVoice never touches the apt HailoRT
  5.5.0 driver, edge-ai's venvs or `/mnt/usb/hailo/`.

- Active cooler fitted, official 27 W USB-C supply. Under-voltage or thermal
  capping makes latency meaningless; the bench flags it.
- 64-bit Raspberry Pi OS, SSH enabled, about 10 GB free (KenLM 1.4 GB, envit5
  CT2 1 GB, HF caches, env).

## Steps

| # | Where | Command |
|---|---|---|
| 1 | Mac | `deploy/pi5/push.sh <user>@<pi-host>` (add `DRY_RUN=1` to list only) |
| 2 | Pi | `cd ~/OneVoiceDemo && bash deploy/pi5/setup.sh` (needs internet once; ends with `OK` from the model lock) |
| 3 | Pi | `.venv/bin/python -m scripts.bench_device --refs corpora/fleurs_vi_en_200/refs_1utt.jsonl --out runs/device/pi5_1utt` |
| 4 | Pi | `tmux new -s bench` then `.venv/bin/python -m scripts.bench_device --out runs/device/pi5_full200` (resumes if interrupted) |
| 5 | Mac | `rsync -a <user>@<pi-host>:OneVoiceDemo/runs/device/ runs/device/` |

## Repo on a USB stick

Measured 2026-11-24 on the SanDisk 3.2 Gen1 stick at `/mnt/usb`: small-file
writes ~250x slower than the SD card, so the env (~50k files) took >30 min
and never finished there. Keep repo, models and HF cache on USB, the env on SD:

```bash
deploy/pi5/push.sh pi5 /mnt/usb/OneVoiceDemo                       # Mac
VENV_DIR=$HOME/.venvs/onevoice HF_HOME=/mnt/usb/hf-cache \
  bash deploy/pi5/setup.sh                                          # Pi
HF_HOME=/mnt/usb/hf-cache .venv/bin/python -m scripts.bench_device ...  # Pi
```

`sudo` needs a password on this Pi: install the apt packages listed in
`setup.sh` once by hand (`sudo apt-get install ...`); setup then skips apt.
If a Piper voice download is reset, rsync `~/.cache/onevoice/piper/` from
the Mac instead.

## What to check

- `device_run.json`: `throttle_warning` must be `false`; `throttled` `0x0`
  before and after. `soc_temp_c` after shows thermal headroom.
- Hypotheses must match the D80 run (Mac check: 22/22 identical on
  `refs_screen22.jsonl`). A difference means an env mismatch, not a hardware
  effect: compare package versions with `deploy/pi5/constraints.txt`.
- Latency: `end_to_speech_ms` and `pipeline_rtf` p50/p95 in `report.md`, vs
  D80 on M1: 2275 ms / 0.196 p50.

## Files

- `push.sh`: rsync repo, `models/envit5-ct2-float32/`, KenLM `.bin`, corpus audio.
- `setup.sh`: apt build deps, uv, `.venv` (Python 3.11) with
  `constraints.txt`, HF downloads, Piper voices, model lock check.
- `models.lock.json`: sha256 of rsync'd files and the HF commits; regenerate
  with `.venv/bin/python scripts/model_lock.py write` when a model changes.
