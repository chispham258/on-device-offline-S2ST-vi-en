#!/usr/bin/env bash
# On the Pi 5, from the repo root after push.sh: build .venv and verify models.
#
#   bash deploy/pi5/setup.sh
#
# CPU only (D92 keeps envit5 on CPU; the HAT encoder path is a later step).
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ "$(uname -m)" != aarch64 ]]; then
  echo "setup.sh is for the Pi (aarch64); this is $(uname -m)" >&2
  exit 1
fi

# kenlm builds from source; these are its compression backends. apt (and so
# sudo) only runs when one is missing, so a prepared Pi needs no password.
apt_pkgs=(build-essential cmake zlib1g-dev libbz2-dev liblzma-dev rsync tmux)
if ! dpkg -s "${apt_pkgs[@]}" >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y "${apt_pkgs[@]}"
fi

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# VENV_DIR puts the env on another disk (the repo's .venv becomes a symlink):
# a USB stick writes the env's ~50k small files ~250x slower than the SD card.
venv="${VENV_DIR:-.venv}"
uv venv "$venv" --python 3.11 --clear
if [[ "$venv" != .venv ]]; then ln -sfn "$venv" .venv; fi
# The CPU index carries the aarch64 torch build without CUDA libraries.
uv pip install --python .venv/bin/python -e ".[asr,mt,tts-piper,vad]" \
  -c deploy/pi5/constraints.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match

.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

for repo in ("nguyenvulebinh/wav2vec2-base-vietnamese-250h",
             "VietAI/envit5-translation"):
    print(repo, snapshot_download(repo))
PY

for voice in vi_VN-vais1000-medium en_US-lessac-medium zh_CN-huayan-medium ko_KR-kss-medium; do
  .venv/bin/python scripts/fetch_piper_voice.py "$voice"
done

.venv/bin/python scripts/model_lock.py verify
.venv/bin/python -c "
import ctranslate2, kenlm, onnxruntime, torch, transformers
print('torch', torch.__version__, 'threads', torch.get_num_threads())
print('transformers', transformers.__version__, 'ctranslate2', ctranslate2.__version__)
print('onnxruntime', onnxruntime.__version__)
"
echo "setup OK. Next: .venv/bin/python -m scripts.bench_device --refs corpora/fleurs_vi_en_200/refs_1utt.jsonl --out runs/device/pi5_1utt"
