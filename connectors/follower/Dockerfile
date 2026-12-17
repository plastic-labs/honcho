# syntax=docker/dockerfile:1
#
# One image that follows sources into a Honcho workspace: the CLI, every
# connector under connectors/, and the supervisor (follow.py). Build it from
# the repository root:
#
#   docker build -f connectors/follower/Dockerfile -t honcho-follower .
#
# Dockerfile.dockerignore beside this file limits the context to what it needs.
FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    # Ingest is experimental in the CLI.
    HONCHO_EXPERIMENTAL=1

WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY sdks/python sdks/python
COPY honcho-cli honcho-cli
COPY connectors connectors

# The local SDK, CLI and connectors, each third-party version pinned to the
# lock. Any directory under connectors/ with a pyproject.toml is a connector.
# --no-sources: the workspace's sources would install the SDK editable, from
# /build, which is removed below.
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    uv export --frozen --all-packages --no-emit-workspace --no-hashes \
        --format requirements-txt > /tmp/constraints.txt; \
    set -- ./sdks/python ./honcho-cli; \
    for dir in connectors/*/; do \
        if [ -f "${dir}pyproject.toml" ]; then set -- "$@" "./${dir%/}"; fi; \
    done; \
    uv venv "$VIRTUAL_ENV"; \
    uv pip install --no-sources --constraint /tmp/constraints.txt "$@"; \
    rm /tmp/constraints.txt

WORKDIR /app
COPY connectors/follower/follow.py /app/follow.py
RUN rm -rf /build \
    && useradd --create-home --shell /usr/sbin/nologin follower \
    && mkdir -p /run/secrets \
    && chown follower /run/secrets
USER follower

CMD ["python", "/app/follow.py"]
