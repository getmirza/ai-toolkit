# Free STT engine: Shenava Koochik v1.0 (sherpa-onnx CTC) on CPU.
# The model is baked into the image, so the container never needs Hugging Face
# at runtime and survives restarts without network access.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG MODEL_REPO=PersianML/Shenava-Koochik-v1.0-sherpa-onnx
ARG MODEL_REVISION=103ab95b7a3918031537d0b26f2cfa45a21831d5
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_REPO}', revision='${MODEL_REVISION}', local_dir='/models/shenava-koochik', allow_patterns=['model.onnx', 'tokens.txt', 'LICENSE'])"

COPY server.py .

RUN useradd --system --uid 10001 stt
USER stt

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
