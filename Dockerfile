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
    USER=batch \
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

RUN mkdir /app/mlflow-data /app/reports \
    && mkdir -p /app/data/processed /app/models

# Repositorio DVC sem git (--no-scm); o cache do DVC fica em /tmp (tmpfs).
RUN .venv/bin/dvc init --no-scm \
    && .venv/bin/dvc config core.analytics false \
    && .venv/bin/dvc config core.check_update false \
    && .venv/bin/dvc config cache.dir /tmp/dvc-cache \
    && mkdir /tmp/dvc-stage \
    && mv .dvc /tmp/dvc-stage/.dvc \
    && mv /tmp/dvc-stage/.dvc/tmp /tmp/dvc-stage/dvc-tmp \
    && printf "schema: '2.0'\n" > /tmp/dvc-stage/dvc.lock

# ---------------------------------------------------------------------------
# Estagio 2 - runtime: imagem final enxuta, sem poetry/pip de build.
# O usuario de execucao e referenciado por UID/GID numericos, entao nao ha
# nenhum RUN como root (sem useradd/chown/chmod).
# ---------------------------------------------------------------------------
FROM python:3.14.10-slim-trixie@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f AS runtime

ARG PROJECT_NAME="tech-challenge-intention-purchasing"
ARG PROJECT_VERSION="0.1.5"
ARG PROJECT_DESCRIPTION="Sistema preditivo de analise de propensao de compra de usuarios em uma plataforma de e-commerce"

LABEL org.opencontainers.image.title="${PROJECT_NAME}" \
      org.opencontainers.image.version="${PROJECT_VERSION}" \
      org.opencontainers.image.description="${PROJECT_DESCRIPTION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Gustavo de Almeida Pacheco, Joao Victor Menezes"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    GIT_PYTHON_REFRESH=quiet \
    USER=batch \
    PYTHONPATH=/app/src \
    PATH="/app/.venv/bin:$PATH" \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    DVC_NO_ANALYTICS=1 \
    DVC_SITE_CACHE_DIR=/tmp/dvc-site \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Privilegios minimos: /app e tudo nele pertencem ao root (somente leitura).
# O usuario 10001 so e dono do que o app/dvc precisa gravar: .dvc/tmp,
# dvc.lock, reports, data/processed e mlflow-data.
COPY --from=builder --chown=0:0 --chmod=a=rX /tmp/dvc-stage/.dvc /app/.dvc
COPY --from=builder --chown=10001:10001 /tmp/dvc-stage/dvc-tmp /app/.dvc/tmp
COPY --from=builder --chown=10001:10001 /tmp/dvc-stage/dvc.lock /app/dvc.lock
COPY --from=builder --chown=10001:10001 /app/reports /app/reports

COPY --from=builder --chown=0:0 --chmod=a=rX /app/.venv /app/.venv

COPY --from=builder --chown=10001:10001 /app/mlflow-data /app/mlflow-data

COPY --from=builder --chown=10001:10001 /app/data/processed /app/data/processed

COPY --from=builder --chown=10001:10001 /app/models /app/models

COPY --chown=0:0 --chmod=a=rX data/raw/ ./data/raw/

COPY --chown=0:0 --chmod=a=rX src/ ./src/

# Hash do commit Git do codigo na imagem: o container nao tem .git, entao o
# MLflow registra este valor (tag mlflow.source.git.commit) em cada run.
# Declarado depois dos COPY de codigo para nao invalidar as camadas acima.
ARG GIT_COMMIT=desconhecido
ENV GIT_COMMIT=${GIT_COMMIT}

# Pipeline: unica porta de entrada do container (chama o app.py por etapa)
COPY --chown=0:0 --chmod=a=rX dvc.yaml ./dvc.yaml

USER 10001:10001


# O container so depende do dvc.yaml: `dvc repro` executa os estagios.
ENTRYPOINT ["dvc", "repro"]
