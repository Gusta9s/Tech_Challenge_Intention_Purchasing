"""Inicializacao: roda o batch (dvc repro) e depois serve a API."""

import logging
import subprocess
import sys

import uvicorn

from tech_challenge_intention_purchasing.api.aplicacao import criar_app
from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.model.registrador import FORMATO_LOG

logger = logging.getLogger(__name__)

# Escuta em todas as interfaces: o IP da maquina e resolvido pelo sistema em
# runtime, sem configuracao manual.
TODAS_AS_INTERFACES = "0.0.0.0"


def executar_batch() -> None:
    """Roda o pipeline do dvc.yaml (dados, treino, registro e promocao)."""
    logger.info("Executando o batch (dvc repro) antes de subir a API")
    subprocess.run([sys.executable, "-m", "dvc", "repro"], check=True)


def main() -> None:
    """Roda o batch uma vez e mantem a API no ar (so a API continua)."""
    config = Config.from_env()
    logging.basicConfig(level=config.log_level, format=FORMATO_LOG)
    executar_batch()
    app = criar_app(config)
    uvicorn.run(app, host=TODAS_AS_INTERFACES, port=config.api_port)
