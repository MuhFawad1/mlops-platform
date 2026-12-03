# syntax=docker/dockerfile:1.7
# One image serves three roles: scoring API (default), MLflow tracking server and
# pipeline jobs. CLOUD selects the artifact-store driver baked in (aws|azure|gcp).
# Base images are pinned by digest; Dependabot moves the tag and digest together.

FROM ghcr.io/astral-sh/uv:0.13@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
ARG CLOUD=""
WORKDIR /app

# Dependencies first: this layer is reused until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$CLOUD" ]; then extras="--extra $CLOUD --extra postgres"; else extras=""; fi; \
    uv sync --frozen --no-dev --no-install-project $extras

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$CLOUD" ]; then extras="--extra $CLOUD --extra postgres"; else extras=""; fi; \
    uv sync --frozen --no-dev --no-editable $extras

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime
LABEL org.opencontainers.image.source="https://github.com/MuhFawad1/mlops-platform" \
      org.opencontainers.image.description="MLOps platform: scoring API, MLflow server and pipeline jobs" \
      org.opencontainers.image.licenses="MIT"
# Pick up Debian security fixes released after the base image was published.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app \
 && mkdir -p /data /predictions /reports \
 && chown app:app /data /predictions /reports
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app configs ./configs
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLOPS_REPORT_DIR=/reports
USER 10001
EXPOSE 8080 5000
CMD ["uvicorn", "mlops_platform.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
