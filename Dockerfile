# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Estagio 1 - builder: instala as dependencias em um virtualenv isolado.
# Roda como usuario sem privilegios (UID 10001); nenhuma etapa usa root.
# Camadas ordenadas da que menos muda para a que mais muda.
# ---------------------------------------------------------------------------
FROM python:3.14.10-slim-trixie@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f AS builder

ARG POETRY_VERSION=2.5.1

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_CACHE_DIR=/tmp/cache/pip \
    POETRY_CACHE_DIR=/tmp/cache/poetry \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PATH="/tmp/poetry-venv/bin:$PATH"

USER 10001:10001

RUN --mount=type=cache,target=/tmp/cache/pip,uid=10001,gid=10001 \
    python -m venv /tmp/poetry-venv \
    && /tmp/poetry-venv/bin/pip install "poetry==${POETRY_VERSION}"

COPY --chown=10001:10001 pyproject.toml poetry.lock README.md /app/
WORKDIR /app

RUN --mount=type=cache,target=/tmp/cache/pip,uid=10001,gid=10001 \
    --mount=type=cache,target=/tmp/cache/poetry,uid=10001,gid=10001 \
    poetry install --only main --no-root \
    && find .venv -type d -name "__pycache__" -prune -exec rm -rf {} + \
    && find .venv -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete \
    && rm -rf /tmp/poetry-venv /tmp/tmp* /tmp/*.log \
              /app/pyproject.toml /app/poetry.lock /app/README.md

RUN mkdir /app/mlflow-data

# ---------------------------------------------------------------------------
# Estagio 2 - runtime: imagem final enxuta, sem poetry/pip de build.
# O usuario de execucao e referenciado por UID/GID numericos, entao nao ha
# nenhum RUN como root (sem useradd/chown/chmod).
# ---------------------------------------------------------------------------
FROM python:3.14.10-slim-trixie@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f AS runtime

ARG PROJECT_NAME="tech-challenge-intention-purchasing"
ARG PROJECT_VERSION="0.1.2"
ARG PROJECT_DESCRIPTION="Sistema preditivo de analise de propensao de compra de usuarios em uma plataforma de e-commerce"

LABEL org.opencontainers.image.title="${PROJECT_NAME}" \
      org.opencontainers.image.version="${PROJECT_VERSION}" \
      org.opencontainers.image.description="${PROJECT_DESCRIPTION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Gustavo de Almeida Pacheco"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    GIT_PYTHON_REFRESH=quiet \
    USER=batch \
    PYTHONPATH=/app/src \
    PATH="/app/.venv/bin:$PATH" \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

COPY --from=builder --chown=0:0 --chmod=a=rX /app/.venv /app/.venv

COPY --from=builder --chown=10001:10001 /app/mlflow-data /app/mlflow-data

COPY --chown=0:0 --chmod=a=rX data/raw/ ./data/raw/

COPY --chown=10001:10001 models/ ./models/

COPY --chown=0:0 --chmod=a=rX src/ ./src/

USER 10001:10001


ENTRYPOINT ["python", "-m", "tech_challenge_intention_purchasing.app"]
