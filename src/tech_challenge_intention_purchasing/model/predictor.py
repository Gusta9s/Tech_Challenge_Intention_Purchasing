"""Predicao com o modelo em staging do Model Registry."""

from typing import Self
import mlflow
import mlflow.sklearn
import pandas as pd

from tech_challenge_intention_purchasing.metrics.evaluator import (
    aplicar_limiar,
)
from tech_challenge_intention_purchasing.model.promotor import (
    Candidato,
    PromotorModelo,
)
from tech_challenge_intention_purchasing.model.registro import STAGING

MENSAGEM_SEM_STAGING = (
    "Nenhum modelo em staging no Model Registry. "
    "Rode o treinamento para registrar um modelo."
)


class Preditor:
    """
    Preve a intencao de compra com o modelo em staging do Model Registry.

    Depois de prever, valida o modelo em staging: se ele atender o criterio
    de producao, o promotor o move para production (e arquiva o anterior).

    Parameters
    ----------
    tracking_uri : str
        Endereco do servidor MLflow (tracking e Model Registry).
    promotor : PromotorModelo
        Localiza o modelo em staging e faz a promocao a production; deve
        obter a acuracia das versoes do proprio Model Registry.
    limiar : float
        Limiar de decisao para classificar uma sessao como compradora.

    Raises
    ------
    FileNotFoundError
        Se nao houver modelo em staging.
    """

    def __init__(
        self: Self, tracking_uri: str, promotor: PromotorModelo, limiar: float
    ) -> None:
        """
        Carrega do Model Registry a versao que esta em staging.

        Parameters
        ----------
        tracking_uri : str
            URI do servidor MLflow.
        promotor : PromotorModelo
            Promotor que decide e aplica a promocao de estagios.
        limiar : float
            Limiar de decisao entre compra e nao compra.
        """
        mlflow.set_tracking_uri(tracking_uri)
        self._promotor = promotor
        self._limiar = limiar
        self._versao = self._versao_em_staging()
        nome = promotor.registro.nome_modelo
        self._uri_modelo = f"models:/{nome}/{self._versao}"
        self._pipeline = mlflow.sklearn.load_model(self._uri_modelo)

    @property
    def uri_modelo(self: Self) -> str:
        """
        URI da versao do modelo carregada do Model Registry.

        Returns
        -------
        str
            URI da versao do modelo carregada.
        """
        return self._uri_modelo

    def prever(self: Self, sessoes: pd.DataFrame) -> pd.DataFrame:
        """
        Preve a intencao de compra de cada sessao.

        Parameters
        ----------
        sessoes : pd.DataFrame
            Sessoes no formato do CSV, sem a coluna Revenue.

        Returns
        -------
        pd.DataFrame
            Colunas "vai_comprar" (0/1) e "probabilidade".
        """
        probabilidades = self._pipeline.predict_proba(sessoes)[:, 1]
        self._promover()
        previsoes = aplicar_limiar(probabilidades, self._limiar)
        resultado = {"vai_comprar": previsoes, "probabilidade": probabilidades}
        return pd.DataFrame(resultado, index=sessoes.index)

    def _versao_em_staging(self: Self) -> str:
        """
        Busca a versao em staging (FileNotFoundError se nao houver).

        Returns
        -------
        str
            Numero da versao em staging.
        """
        versao = self._promotor.registro.versao_do_alias(STAGING)
        if versao is None:
            raise FileNotFoundError(MENSAGEM_SEM_STAGING)
        return versao

    def _promover(self: Self) -> None:
        """Tenta levar a versao em uso de staging para production."""
        acuracia = self._promotor.registro.acuracia(self._versao)
        self._promotor.avancar_estagio(Candidato(self._versao, acuracia))
