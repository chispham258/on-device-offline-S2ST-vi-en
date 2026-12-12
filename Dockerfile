FROM node:22-alpine AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY web/ ./
RUN npm run build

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

# Install project dependencies + MT/S2ST web demo runtime
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv pip install --system \
    -e ".[asr-faster-whisper,mt,tts-piper,vad,web]" \
    "sherpa-onnx>=1.10" \
    "gradio>=5.0" \
    "soundfile>=0.12"

COPY configs ./configs
COPY scripts ./scripts
COPY corpora ./corpora
COPY --from=web-builder /web/dist ./web/dist

# Create mount points for local offline models and caches
RUN mkdir -p /app/models /root/.cache/huggingface /root/.cache/onevoice

EXPOSE 7860

ENTRYPOINT ["python", "scripts/mt_web_app.py", "--host", "0.0.0.0", "--port", "7860"]
