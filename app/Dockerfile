FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS fast-uv

WORKDIR /app

COPY pyproject.toml pyproject.toml

# RUN uv sync --no-dev --no-cache --no-install-project
RUN uv pip install --system --no-cache-dir --upgrade .


FROM python:3.12-slim AS fast-server

WORKDIR /app

RUN apt-get update \
    && apt-get install -y curl xz-utils libmagic1 poppler-utils ffmpeg \
        libcairo2 libffi-dev libgdk-pixbuf-2.0-0 libharfbuzz-subset0 \
        libpango-1.0-0 libpangocairo-1.0-0 libpangoft2-1.0-0 \
        shared-mime-info fonts-liberation2 fonts-noto-core fonts-noto-extra fonts-noto-mono \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://github.com/typst/typst/releases/download/v0.15.1/typst-x86_64-unknown-linux-musl.tar.xz \
    | tar -xJ --strip-components=1 -C /usr/local/bin typst-x86_64-unknown-linux-musl/typst

# Copy installed site-packages from build stage
COPY --from=fast-uv /usr/local/lib/python3.12/site-packages \
                    /usr/local/lib/python3.12/site-packages

RUN addgroup --system --gid 1000 user \
    && adduser --system --uid 1000 --ingroup user --disabled-password --gecos '' --home /home/user user \
    # && mkdir -p /home/user \
    # && chown -R user:user /home/user \
    && mkdir -p /app/logs \
    && chown -R user:user /app/logs

USER user
RUN mkdir -p /tmp/mitex-pin \
    && printf '%s\n' '#import "@preview/mitex:0.2.7": mitex' '#mitex(`x`)' \
        > /tmp/mitex-pin/doc.typ \
    && typst compile --root /tmp/mitex-pin /tmp/mitex-pin/doc.typ /tmp/mitex-pin/out.pdf \
    && rm -rf /tmp/mitex-pin
# Copy application code
COPY --chown=user:user . .

# Commit the image is built from (compose passes GIT_SHA): logged at startup
# and part of the Sentry release. Declared last so it does not bust the cache.
ARG GIT_SHA=""
ENV APP_GIT_SHA=${GIT_SHA}
LABEL org.opencontainers.image.revision=${GIT_SHA}

CMD [ "python", "main.py" ]
