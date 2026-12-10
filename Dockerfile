FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install project dependencies + demo runtime (sherpa-onnx, faster-whisper, gradio, mt, piper, vad)
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv pip install --system \
    -e ".[asr-faster-whisper,mt,tts-piper,vad]" \
    "sherpa-onnx>=1.10" \
    "gradio>=5.0" \
    "soundfile>=0.12"

COPY configs ./configs
COPY scripts ./scripts

# Create mount points for local offline models and caches
RUN mkdir -p /app/models /root/.cache/huggingface /root/.cache/onevoice

EXPOSE 7860

ENTRYPOINT ["python", "scripts/demo_app.py", "--host", "0.0.0.0", "--port", "7860"]
