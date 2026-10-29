# Dependency list only, without the project version. pyproject.toml changes on
# every release (version bump); requirements.in changes only when a dependency
# does, so the heavy install layer below stays cached and is shared on disk by
# every release built on this host (~1.7 GB per release before).
FROM python:3.12-slim AS deps-spec

COPY pyproject.toml /src/pyproject.toml
RUN python -c 'import tomllib; d = tomllib.load(open("/src/pyproject.toml", "rb")); open("/src/requirements.in", "w").write("\n".join(d["project"]["dependencies"]) + "\n")'


# Python dependencies. Only the site-packages tree reaches the final image.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS fast-uv

WORKDIR /app

COPY --from=deps-spec /src/requirements.in requirements.in

RUN uv pip install --system --no-cache-dir --upgrade -r requirements.in

# OpenCV: paddlex pins opencv-contrib-python and pyproject also asks for
# opencv-python-headless. Both wheels unpack into the same cv2/ folder, so
# whichever installs last wins: production 0.1.92-0.1.94 got contrib 4.10,
# a rebuild on 2026-10-28 got headless 5.0. Keep exactly one cv2: the contrib
# build paddlex requires (the one production runs), installed alone.
RUN set -eu; \
    cv="$(python -c 'import importlib.metadata as m; print(m.version("opencv-contrib-python"))')"; \
    uv pip uninstall --system opencv-python-headless opencv-contrib-python; \
    uv pip install --system --no-cache-dir --no-deps "opencv-contrib-python==$cv"; \
    sp=/usr/local/lib/python3.12/site-packages; \
    # paddle's C++ headers are only used to compile custom ops.
    rm -rf "$sp/paddle/include"; \
    find "$sp" -name '__pycache__' -type d -prune -exec rm -rf {} +


# The project itself (no dependencies): only its dist-info, which
# utils/version.py reads for the release version. A few KB per release.
FROM fast-uv AS project

COPY pyproject.toml pyproject.toml
RUN uv pip install --system --no-cache-dir --no-deps . \
    && mkdir -p /dist \
    && cp -a /usr/local/lib/python3.12/site-packages/ai_tools-*.dist-info /dist/


# Typst CLI (static binary). Fetched here so curl/xz never reach the final image.
FROM python:3.12-slim AS typst

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates xz-utils \
    && curl -fsSL https://github.com/typst/typst/releases/download/v0.15.1/typst-x86_64-unknown-linux-musl.tar.xz \
    | tar -xJ --strip-components=1 -C /usr/local/bin typst-x86_64-unknown-linux-musl/typst


FROM python:3.12-slim AS fast-server

WORKDIR /app

# Runtime libraries only. --no-install-recommends keeps out GPU drivers
# (mesa/vulkan/LLVM), speech models and GTK themes that ffmpeg and poppler
# would otherwise pull in. poppler-data was a recommend and is kept on
# purpose (CJK/encoding tables for pdftoppm). Fonts are unchanged: PDF/DOCX
# rendering falls back to whatever fontconfig finds.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libmagic1 poppler-utils poppler-data ffmpeg \
        libcairo2 libgdk-pixbuf-2.0-0 libharfbuzz-subset0 \
        libpango-1.0-0 libpangocairo-1.0-0 libpangoft2-1.0-0 \
        shared-mime-info librsvg2-common \
        fonts-liberation2 fonts-liberation-sans-narrow fonts-noto-core fonts-noto-extra fonts-noto-mono \
    # ffmpeg -> libavdevice -> libgbm/libGLX pull Mesa's GPU backend
    # (mesa-libgallium + LLVM + z3, ~200 MB, plus libGLX_mesa which links it).
    # Those are only dlopen()ed for on-screen/GPU
    # rendering, which this container never does. Drop them and fail the
    # build if any binary or library can no longer resolve a linked library.
    && dpkg --purge --force-depends libglx-mesa0 mesa-libgallium libllvm19 libz3-4 \
    && missing="$(find /usr/bin /usr/lib/x86_64-linux-gnu -maxdepth 1 -type f \( -perm -u+x -o -name '*.so*' \) \
            -exec ldd {} + 2>/dev/null | grep 'not found' | sort -u || true)" \
    && if [ -n "$missing" ]; then echo "$missing"; exit 1; fi \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/apt /var/log/dpkg.log

COPY --from=typst /usr/local/bin/typst /usr/local/bin/typst

# Copy installed site-packages from build stage (same layer across releases),
# then the per-release project metadata.
COPY --from=fast-uv /usr/local/lib/python3.12/site-packages \
                    /usr/local/lib/python3.12/site-packages
COPY --from=project /dist/ /usr/local/lib/python3.12/site-packages/

RUN addgroup --system --gid 1000 user \
    && adduser --system --uid 1000 --ingroup user --disabled-password --gecos '' --home /home/user user \
    && mkdir -p /app/logs \
    && chown -R user:user /app/logs

USER user
RUN mkdir -p /tmp/mitex-pin \
    && printf '%s\n' '#import "@preview/mitex:0.2.7": mitex' '#mitex(`x`)' \
        > /tmp/mitex-pin/doc.typ \
    && typst compile --root /tmp/mitex-pin /tmp/mitex-pin/doc.typ /tmp/mitex-pin/out.pdf \
    && rm -rf /tmp/mitex-pin
# Copy application code (tests, coverage and caches are in .dockerignore)
COPY --chown=user:user . .

# Commit the image is built from (compose passes GIT_SHA): logged at startup
# and part of the Sentry release. Declared last so it does not bust the cache.
ARG GIT_SHA=""
ENV APP_GIT_SHA=${GIT_SHA}
# glibc keeps one malloc arena per thread and rarely returns freed memory.
# OCR runs layout detection (paddle) and model calls in many threads, so a
# 20-page PDF grew the process to 5.0 GB (Python objects: ~300 MB) and long
# PDFs crossed the 6 GB limit. With 2 arenas the same run stays at 2.3 GB
# (measured on uln, 2026-10-29).
ENV MALLOC_ARENA_MAX=2
LABEL org.opencontainers.image.revision=${GIT_SHA}

CMD [ "python", "main.py" ]
