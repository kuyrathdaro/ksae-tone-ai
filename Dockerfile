FROM python:3.12-slim

# ffmpeg decodes MP3/M4A and extracts audio tracks from MV (.mp4/.mov/.mkv) uploads.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api

# Install CPU-only PyTorch first so pip does not pull multi-GB CUDA wheels into a CPU container.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[api]" \
    && mkdir -p /app/data /app/models \
    && chown -R user:user /app

USER user

ENV PORT=7860 \
    KSAE_DB_PATH=/app/data/ksae_tone.db \
    KSAE_MODEL_DIR=/app/models/active \
    KSAE_MODELS_ROOT=/app/models

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
