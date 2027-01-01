# The running speech image plus the new worker, packs and server.py. The full stt-shenava/Dockerfile stops at its
# checksum since 2026-12-25: upstream replaced the Parakeet encoder again. The running image holds the checked files.
#   docker build --target tiny -t mirza-stt-tiny:tgstt2 stt-shenava
#   docker build -f deploy/test-free-languages/stt.Dockerfile --build-arg LIVE=<running image> -t mirza-stt-shenava:tgstt-2 stt-shenava
ARG LIVE
FROM mirza-stt-tiny:tgstt2 AS tiny
FROM ${LIVE}
COPY --from=tiny /tiny-worker /usr/local/bin/tiny-worker
COPY --from=tiny /packs /models/tinyasr
COPY server.py .
