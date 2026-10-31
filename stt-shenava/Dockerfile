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

# English model (NVIDIA Parakeet TDT 0.6B v2, int8) and the Whisper small
# language check (int8), both from the sherpa-onnx model releases. Only the
# int8 files are kept.
ARG SHERPA_MODELS=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
RUN apt-get update && apt-get install -y --no-install-recommends curl bzip2 \
    && mkdir -p /models/parakeet-tdt-0.6b-v2 /models/whisper-small /tmp/m \
    && curl -fsSL "${SHERPA_MODELS}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2" | tar xj -C /tmp/m \
    && mv /tmp/m/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/*.int8.onnx /tmp/m/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt /models/parakeet-tdt-0.6b-v2/ \
    && curl -fsSL "${SHERPA_MODELS}/sherpa-onnx-whisper-small.tar.bz2" | tar xj -C /tmp/m \
    && mv /tmp/m/sherpa-onnx-whisper-small/small-encoder.int8.onnx /tmp/m/sherpa-onnx-whisper-small/small-decoder.int8.onnx /tmp/m/sherpa-onnx-whisper-small/small-tokens.txt /models/whisper-small/ \
    && rm -rf /tmp/m && apt-get purge -y curl bzip2 && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* \
    && cd /models && printf '%s\n' \
       "b6bb64963457237b900e496ee9994b59294526439fbcc1fecf705b31a15c6b4e  parakeet-tdt-0.6b-v2/decoder.int8.onnx" \
       "a32b12d17bbbc309d0686fbbcc2987b5e9b8333a7da83fa6b089f0a2acd651ab  parakeet-tdt-0.6b-v2/encoder.int8.onnx" \
       "7946164367946e7f9f29a122407c3252b680dbae9a51343eb2488d057c3c43d2  parakeet-tdt-0.6b-v2/joiner.int8.onnx" \
       "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d  parakeet-tdt-0.6b-v2/tokens.txt" \
       "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9  whisper-small/small-encoder.int8.onnx" \
       "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee  whisper-small/small-decoder.int8.onnx" \
       | sha256sum -c -

COPY server.py .

RUN useradd --system --uid 10001 stt
USER stt

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
