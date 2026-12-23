"""Servico de predicao com o modelo em production do Model Registry."""

from typing import Self
from datetime import UTC, datetime

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.api.esquemas import (
    RespostaPredicao,
    SessaoEntrada,
)
from tech_challenge_intention_purchasing.metrics.evaluator import (
    aplicar_limiar,
)
from tech_challenge_intention_purchasing.model.registrador import (
    RegistradorMlflow,
)
from tech_challenge_intention_purchasing.model.registro import (
    PRODUCTION,
    RegistroModelos,
)

MENSAGEM_SEM_PRODUCTION = (
    "Nenhum modelo em production no Model Registry. "
    "Rode o treinamento para registrar e promover um modelo."
)
ROTULOS = {1: "Vai comprar", 0: "Nao vai comprar"}


class ServicoPredicao:
    """
    Preve a intencao de compra com o modelo em production.

    Parameters
    ----------
    pipeline : Pipeline
        Pipeline treinado, baixado do Model Registry.
    versao : str
        Versao do modelo no Model Registry.
    limiar : float
        Limiar de decisao para classificar uma sessao como compradora.
    """

    def __init__(
        self: Self, pipeline: Pipeline, versao: str, limiar: float
    ) -> None:
        """
        Guarda o modelo e registra o momento da inicializacao (UTC).

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline treinado (preprocessador e modelo).
        versao : str
            Versao do modelo carregada do registry.
        limiar : float
            Limiar de decisao entre compra e nao compra.
        """
        self._pipeline = pipeline
        self._limiar = limiar
        self.versao = versao
        self.inicializado_em = datetime.now(UTC)

    @classmethod
    def carregar(
        cls: type[Self], tracking_uri: str, nome_modelo: str, limiar: float
    ) -> "ServicoPredicao":
        """
        Baixa do Model Registry a versao que esta em production.

        Parameters
        ----------
        tracking_uri : str
            URI do servidor MLflow.
        nome_modelo : str
            Nome do modelo no Model Registry.
        limiar : float
            Limiar de decisao entre compra e nao compra.

        Returns
        -------
        ServicoPredicao
            Servico com o modelo que esta em production.

        Raises
        ------
        FileNotFoundError
            Se nao houver modelo em production.
        """
        mlflow.set_tracking_uri(tracking_uri)
        registro = RegistroModelos(tracking_uri, nome_modelo)
        versao = registro.versao_do_alias(PRODUCTION)
        if versao is None:
            raise FileNotFoundError(MENSAGEM_SEM_PRODUCTION)
        modelo = RegistradorMlflow.carregar_modelo(nome_modelo, versao)
        return cls(modelo, versao, limiar)

    def prever(self: Self, sessao: SessaoEntrada) -> RespostaPredicao:
        """
        Preve a intencao de compra de uma sessao.

        Parameters
        ----------
        sessao : SessaoEntrada
            Sessao de navegacao a ser avaliada.

        Returns
        -------
        RespostaPredicao
            Predicao legivel, probabilidade, inicializacao e versao.
        """
        dados = pd.DataFrame([sessao.model_dump()])
        probabilidade = float(self._pipeline.predict_proba(dados)[0, 1])
        classe = int(aplicar_limiar([probabilidade], self._limiar)[0])
        return RespostaPredicao(
            predicao=ROTULOS[classe],
            probabilidade=probabilidade,
            timestamp_inicializacao=self.inicializado_em,
            versao_modelo=self.versao,
        )
