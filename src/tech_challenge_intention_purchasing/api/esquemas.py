"""Contratos de entrada e de saida da API."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Contagem = Annotated[int, Field(ge=0)]
Duracao = Annotated[float, Field(ge=0)]
Taxa = Annotated[float, Field(ge=0, le=1)]
Mes = Literal[
    "Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]
TipoVisitante = Literal["Returning_Visitor", "New_Visitor", "Other"]


class SessaoEntrada(BaseModel):
    """Sessao de navegacao, nas colunas do CSV e sem a coluna Revenue."""

    Administrative: Contagem
    Administrative_Duration: Duracao
    Informational: Contagem
    Informational_Duration: Duracao
    ProductRelated: Contagem
    ProductRelated_Duration: Duracao
    BounceRates: Taxa
    ExitRates: Taxa
    PageValues: Duracao
    SpecialDay: Taxa
    Month: Mes
    OperatingSystems: Contagem
    Browser: Contagem
    Region: Contagem
    TrafficType: Contagem
    VisitorType: TipoVisitante
    Weekend: bool


class RespostaPredicao(BaseModel):
    """Resultado da predicao de uma sessao."""

    predicao: str = Field(description="Resultado legivel da predicao.")
    probabilidade: float = Field(description="Probabilidade de compra.")
    timestamp_inicializacao: datetime = Field(
        description="Momento (UTC) em que a API carregou o modelo."
    )
    versao_modelo: str = Field(
        description="Versao em production no Model Registry do MLflow."
    )


class RespostaSaude(BaseModel):
    """Estado de saude da API."""

    status: str
