"""Rotas da API: /health e /predict."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from tech_challenge_intention_purchasing.api.esquemas import (
    RespostaPredicao,
    RespostaSaude,
    SessaoEntrada,
)
from tech_challenge_intention_purchasing.api.servico import (
    MENSAGEM_SEM_PRODUCTION,
    ServicoPredicao,
)

router = APIRouter()


def obter_servico(request: Request) -> ServicoPredicao:
    """
    Entrega o servico de predicao (503 se nao houver modelo em production).

    Parameters
    ----------
    request : Request
        Requisicao atual; o servico fica em app.state.

    Returns
    -------
    ServicoPredicao
        Servico carregado na inicializacao.
    """
    servico = request.app.state.servico
    if servico is None:
        raise HTTPException(status_code=503, detail=MENSAGEM_SEM_PRODUCTION)
    return servico


@router.get("/health", response_model=RespostaSaude)
def saude() -> RespostaSaude:
    """
    Indica que a API subiu e esta respondendo.

    Returns
    -------
    RespostaSaude
        Resposta indicando que a API esta no ar.
    """
    return RespostaSaude(status="ok")


@router.post("/predict", response_model=RespostaPredicao)
def prever(
    sessao: SessaoEntrada,
    servico: Annotated[ServicoPredicao, Depends(obter_servico)],
) -> RespostaPredicao:
    """
    Preve a intencao de compra com o modelo em production.

    Parameters
    ----------
    sessao : SessaoEntrada
        Sessao de navegacao a ser avaliada.
    servico : Annotated[ServicoPredicao, Depends(obter_servico)]
        Servico de predicao carregado na inicializacao.

    Returns
    -------
    RespostaPredicao
        Predicao legivel e probabilidade da sessao.
    """
    return servico.prever(sessao)
