#!/usr/bin/env bash
# Mac -> Pi: copy the repo, the non-HF model files and the vi->en corpus audio.
#
#   deploy/pi5/push.sh pi@raspberrypi.local [~/OneVoiceDemo]
#   DRY_RUN=1 deploy/pi5/push.sh /tmp/pi-copy   # list only; a local dir works too
#
# Hugging Face models are not copied: setup.sh downloads them on the Pi and
# model_lock.py checks they resolve to the D80 commits.
set -euo pipefail

host="${1:?usage: push.sh <ssh-host|local-dir> [remote-dir]}"
dir="${2:-OneVoiceDemo}"
cd "$(dirname "$0")/../.."

if [[ "$host" == /* ]]; then dest="$host"; else dest="$host:$dir"; fi
opts=(-a --partial --human-readable)
[[ "${DRY_RUN:-}" == 1 ]] && opts+=(-n -v)

# Repo: tracked code and configs, no envs, runs, models or local-only folders.
rsync "${opts[@]}" \
  --exclude '.git/' --exclude '.venv*/' --exclude 'runs/' --exclude 'models/' \
  --exclude 'outputs/' \
  --exclude 'DMH_OVC/' --exclude 'test_survey/' --exclude 'submissions/' \
  --exclude '__pycache__/' --exclude '.remember/' --exclude 'corpora/*/audio/' \
  ./ "$dest/"

# Model files covered by deploy/pi5/models.lock.json, and the corpus audio.
rsync "${opts[@]}" --relative \
  ./models/envit5-ct2-float32/ \
  ./models/envit5-ct2-int8/ \
  ./models/wav2vec2-vi-lm/vi_lm_4grams.bin \
  ./corpora/fleurs_vi_en_200/audio/ \
  "$dest/"
