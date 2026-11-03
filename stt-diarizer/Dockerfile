# Speaker diarization: NVIDIA Nemotron-3-Diarization on CPU.
# The model is baked into the image, so the container never needs Hugging Face
# at runtime and survives restarts without network access.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG MODEL_REPO=nvidia/Nemotron-3-Diarization
ARG MODEL_REVISION=f667ed73aee57d40cc39428eb768b4fd87a0a29e
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_REPO}', revision='${MODEL_REVISION}', local_dir='/models/nemotron-3-diarization', allow_patterns=['config.json', 'processor_config.json', 'model.safetensors', 'LICENSE*', 'README.md'])"

COPY server.py .

RUN useradd --system --uid 10001 diar
USER diar
# librosa (used by the feature extractor) compiles with numba, which needs a
# writable cache; the package folder is read-only for this user.
ENV HF_HUB_OFFLINE=1 \
    NUMBA_CACHE_DIR=/tmp/numba-cache

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
