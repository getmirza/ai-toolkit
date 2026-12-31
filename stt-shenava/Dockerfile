# Free STT engine: Persian = Shenava Rizeh v1.5 on the tinyasr engine (GPL-3.0-or-later), English =
# Parakeet and a Whisper language check (sherpa-onnx), all on CPU.
# The models are baked into the image, so the container never needs Hugging Face
# at runtime and survives restarts without network access.

# Stage 1: build rizeh-worker (a small program linking tinyasr; pinned commit, no other dependencies).
FROM rust:1-slim-bookworm AS worker
ARG TINYASR_COMMIT=5144cc9dc6251fc6f451d59f3431e1664ab07fc3
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /build && cd /build \
    && curl -fsSL "https://github.com/dkaraush/tinyasr/archive/${TINYASR_COMMIT}.tar.gz" | tar xz \
    && mv tinyasr-${TINYASR_COMMIT} tinyasr
COPY rizeh-worker /build/rizeh-worker
RUN cd /build/rizeh-worker && cargo build --release && cp target/release/rizeh-worker /rizeh-worker

# Stage 2: tiny-worker, Telegram's TinyASR (Apache-2.0) with its language packs and language check, for every
# language other than Persian and English. Its own pinned commit, so the Persian engine above stays as measured.
FROM rust:1-slim-bookworm AS tiny
ARG TINY_COMMIT=c2e03f2
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git clone -q https://github.com/dkaraush/tinyasr /build/tinyasr \
    && git -C /build/tinyasr checkout -q "${TINY_COMMIT}"
COPY tiny-worker /build/tiny-worker
RUN cd /build/tiny-worker && cargo build --release && cp target/release/tiny-worker /tiny-worker
RUN mkdir /packs && cd /build/tinyasr/models && rm -f fa.tzf.gz en-fa.tzf.gz tinypar.tpar.gz \
    && for f in *.gz; do gunzip -c "$f" > "/packs/${f%.gz}"; done && cp ../LICENSE /packs/

FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG MODEL_REPO=Reza2kn/Shenava-Rizeh-v1.5
ARG MODEL_REVISION=1ffa079afe0f093ce9074f1a5cebf8b7101d9813
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_REPO}', revision='${MODEL_REVISION}', local_dir='/models/shenava-rizeh', allow_patterns=['shenava-rizeh-v1.5.tzf', 'silero_vad.onnx', 'README.md'])" \
    && cd /models/shenava-rizeh && mv shenava-rizeh-v1.5.tzf model.tzf && rm -rf .cache \
    && printf '%s\n' \
       "e04254685527e8d8a708d0cfd2e0dc18d1a589a002e9beb898057c6904dfd78a  model.tzf" \
       "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31  silero_vad.onnx" \
       | sha256sum -c -
COPY --from=worker /rizeh-worker /usr/local/bin/rizeh-worker
COPY --from=tiny /tiny-worker /usr/local/bin/tiny-worker
COPY --from=tiny /packs /models/tinyasr

# English model (NVIDIA Parakeet TDT 0.6B v2, int8) and the Whisper small
# language check (int8), both from the sherpa-onnx model releases. Only the
# int8 files are kept.
# The upstream release was re-uploaded on 2026-11-07 (same model, slightly different int8 export); hashes below are the
# new files, same output as the old ones on the test clip (2026-12-03).
ARG SHERPA_MODELS=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
RUN apt-get update && apt-get install -y --no-install-recommends curl bzip2 \
    && mkdir -p /models/parakeet-tdt-0.6b-v2 /models/whisper-small /tmp/m \
    && curl -fsSL "${SHERPA_MODELS}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2" | tar xj -C /tmp/m \
    && mv /tmp/m/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/*.int8.onnx /tmp/m/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt /models/parakeet-tdt-0.6b-v2/ \
    && curl -fsSL "${SHERPA_MODELS}/sherpa-onnx-whisper-small.tar.bz2" | tar xj -C /tmp/m \
    && mv /tmp/m/sherpa-onnx-whisper-small/small-encoder.int8.onnx /tmp/m/sherpa-onnx-whisper-small/small-decoder.int8.onnx /tmp/m/sherpa-onnx-whisper-small/small-tokens.txt /models/whisper-small/ \
    && rm -rf /tmp/m && apt-get purge -y curl bzip2 && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* \
    && cd /models && printf '%s\n' \
       "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41  parakeet-tdt-0.6b-v2/decoder.int8.onnx" \
       "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b  parakeet-tdt-0.6b-v2/encoder.int8.onnx" \
       "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428  parakeet-tdt-0.6b-v2/joiner.int8.onnx" \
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
