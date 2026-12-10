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


# Page-mode layout model (PP-DocLayoutV4, ~135 MB), fetched at build time so
# OCR never downloads it at runtime (apps/ocr/document_intelligence/page_figures.py).
FROM fast-uv AS layout-model

# Same files and folder paddlex fetches on first use, pinned to one revision.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('PaddlePaddle/PP-DocLayoutV4', revision='d77d29861881a39d6ca2585a586c34d8e0caffb1', local_dir='/root/.paddlex/official_models/PP-DocLayoutV4', allow_patterns=['inference.*'])" \
    && echo "7d05848c1c8639b11c550b3579c46050079489d1dceb236e84c373ba29cbcc8b  /root/.paddlex/official_models/PP-DocLayoutV4/inference.pdiparams" | sha256sum -c - \
    && rm -rf /root/.paddlex/official_models/PP-DocLayoutV4/.cache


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


# Persian fonts, all under the SIL Open Font License, pinned and checked.
# - IRFonts: the Information Technology Organization of Iran's free fonts,
#   one per well-known "B" design (IRZar for B Zar, IRNazanin for B Nazanin,
#   ...); app/fonts/60-persian-aliases.conf makes each the backup of its B font.
# - Saber Rastikerdar's fonts (Vazirmatn, Sahel, Samim, Shabnam, Tanha,
#   Parastoo, Gandom), common in Persian designs.
# Fetched here so curl/unzip never reach the final image.
FROM python:3.12-slim AS fonts

RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl ca-certificates unzip; \
    mkdir -p /fonts/ir /fonts/rastikerdar /tmp/f; cd /tmp/f; \
    get() { curl -fsSL -o "$1" "$2"; echo "$3  $1" | sha256sum -c -; }; \
    get ir.tgz https://codeload.github.com/farsi-fonts/IRFonts/tar.gz/18ddafe9572499818d6ff647f7b31b2872814f82 \
        8442def2b65ea214bd3e58497ca901164e2851601d463e47b8745a80f7d07c6a; \
    tar -xzf ir.tgz; \
    cp IRFonts-*/ttf/*.ttf IRFonts-*/licences/* /fonts/ir/; \
    rk=https://github.com/rastikerdar; \
    get vazirmatn.zip $rk/vazirmatn/releases/download/v33.003/vazirmatn-v33.003.zip \
        0a9afd41967e6f57096a56a181a23f81a2b999b62f1f2a4e4b26736580854fdb; \
    get sahel.zip $rk/sahel-font/releases/download/v3.4.0/sahel-font-v3.4.0.zip \
        3437606dbc3044289310dde3a9b63decdc7727e10dd01a4889cf5a04dfe070ad; \
    get samim.zip $rk/samim-font/releases/download/v4.0.5/samim-font-v4.0.5.zip \
        35df990be0a5a24d0e59d02bd94a9eef5e9461a75f69c054641eb9d6df8f87f6; \
    get shabnam.zip $rk/shabnam-font/releases/download/v5.0.1/shabnam-font-v5.0.1.zip \
        cf3bca0e2f2366f70b3a970d50461d86980d49e2412a8aa23bb84f2c5b4bb718; \
    get tanha.zip $rk/tanha-font/releases/download/v0.10/tanha-font-v0.10.zip \
        5707650a2e7ee0e669bfdcb94b93de92a5c55a37257030d39a5b854b19864547; \
    get parastoo.zip $rk/parastoo-font/releases/download/v2.0.1/parastoo-font-v2.0.1.zip \
        cfa4622b7733330d898e7f228924e5952f14fb62091cf9ddebdc3633b673e43f; \
    get gandom.zip $rk/gandom-font/releases/download/v0.8/gandom-font-v0.8.zip \
        a02f88ef41938332dc07a174af554494631ef756d076799ea18d1e6af2e5af66; \
    # Only each family's main files: no variable, no-Latin or Farsi-digit copies
    # (same family name, they would compete in fontconfig).
    unzip -q -j vazirmatn.zip 'fonts/ttf/*.ttf' -d /fonts/rastikerdar/vazirmatn; \
    for f in sahel samim shabnam tanha gandom; do \
        unzip -q -j "$f.zip" '*.ttf' -x '*/*' -d "/fonts/rastikerdar/$f"; \
    done; \
    unzip -q -j parastoo.zip 'print/*.ttf' -x 'print/*/*' -d /fonts/rastikerdar/parastoo; \
    test "$(ls /fonts/ir/*.ttf | wc -l)" -ge 58


FROM python:3.12-slim AS fast-server

WORKDIR /app

# Runtime libraries only. --no-install-recommends keeps out GPU drivers
# (mesa/vulkan/LLVM), speech models and GTK themes that ffmpeg and poppler
# would otherwise pull in. poppler-data was a recommend and is kept on
# purpose (CJK/encoding tables for pdftoppm). Carlito and Caladea stand in
# for Calibri and Cambria with the same letter widths; the Persian fonts
# come from the fonts stage below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libmagic1 poppler-utils poppler-data ffmpeg \
        libcairo2 libgdk-pixbuf-2.0-0 libharfbuzz-subset0 \
        libpango-1.0-0 libpangocairo-1.0-0 libpangoft2-1.0-0 \
        shared-mime-info librsvg2-common \
        fonts-liberation2 fonts-liberation-sans-narrow fonts-noto-core fonts-noto-extra fonts-noto-mono \
        fonts-crosextra-carlito fonts-crosextra-caladea fontconfig \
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

COPY --from=fonts /fonts /usr/share/fonts/truetype/persian
# The B fonts (B Nazanin, B Zar, ...), licensed for this business by the
# owner (2026-11-01); the repository is private.
COPY fonts/b /usr/share/fonts/truetype/persian/b
COPY fonts/60-persian-aliases.conf /etc/fonts/conf.d/60-persian-aliases.conf
RUN fc-cache -f >/dev/null \
    && fc-match -f '%{family[0]}\n' 'B Zar' | grep -qx 'B Zar' \
    && fc-match -f '%{family[0]}\n' 'BNazanin' | grep -qx 'B Nazanin' \
    && fc-match -f '%{family[0]}\n' 'B Elham' | grep -qx 'B Elham' \
    && fc-match -f '%{family[0]}\n' 'IRZar' | grep -qx IRZar \
    && fc-match -f '%{family[0]}\n' 'Calibri' | grep -qx Carlito

# Copy installed site-packages from build stage (same layer across releases),
# then the per-release project metadata.
COPY --from=fast-uv /usr/local/lib/python3.12/site-packages \
                    /usr/local/lib/python3.12/site-packages
COPY --from=project /dist/ /usr/local/lib/python3.12/site-packages/

RUN addgroup --system --gid 1000 user \
    && adduser --system --uid 1000 --ingroup user --disabled-password --gecos '' --home /home/user user \
    && mkdir -p /app/logs \
    && chown -R user:user /app/logs

COPY --from=layout-model --chown=user:user /root/.paddlex/official_models/PP-DocLayoutV4 \
                    /home/user/.paddlex/official_models/PP-DocLayoutV4
# Use the baked model as is; no start-up check of the model hosts.
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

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
