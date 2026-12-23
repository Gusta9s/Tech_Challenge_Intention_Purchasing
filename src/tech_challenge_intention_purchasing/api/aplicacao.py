"""Fabrica da aplicacao FastAPI."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from tech_challenge_intention_purchasing.api.rotas import router
from tech_challenge_intention_purchasing.api.servico import ServicoPredicao
from tech_challenge_intention_purchasing.config import Config

logger = logging.getLogger(__name__)


def _carregar_servico(config: Config) -> ServicoPredicao | None:
    """
    Carrega o modelo em production; None se ainda nao houver um.

    Parameters
    ----------
    config : Config
        Configuracao da aplicacao.

    Returns
    -------
    ServicoPredicao or None
        Servico pronto, ou None se nao houver modelo.
    """
    try:
        return ServicoPredicao.carregar(
            config.mlflow_tracking_uri,
            config.mlflow_registered_model_name,
            config.limiar,
        )
    except FileNotFoundError as erro:
        logger.warning("%s", erro)
        return None


@asynccontextmanager
async def _ciclo_de_vida(app: FastAPI) -> AsyncIterator[None]:
    """
    Carrega o modelo em production quando a API inicia.

    Parameters
    ----------
    app : FastAPI
        Aplicacao FastAPI que esta iniciando.

    Yields
    ------
    None
        Cede o controle enquanto a API esta no ar.
    """
    app.state.servico = _carregar_servico(app.state.config)
    yield


def criar_app(config: Config) -> FastAPI:
    """
    Cria a aplicacao com as rotas /health e /predict.

    Parameters
    ----------
    config : Config
        Configuracoes do projeto.

    Returns
    -------
    FastAPI
        Aplicacao; o modelo em production e carregado ao iniciar.
    """
    app = FastAPI(title="Intencao de Compra", lifespan=_ciclo_de_vida)
    app.state.config = config
    app.include_router(router)
    return app
