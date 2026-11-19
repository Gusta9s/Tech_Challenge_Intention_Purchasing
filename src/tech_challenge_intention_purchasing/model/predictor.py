import os

import joblib
import pandas as pd

from tech_challenge_intention_purchasing.metrics.evaluator import (
    aplicar_limiar,
)


class Preditor:
    """
    Carrega o Pipeline salvo e preve a intencao de compra de novas sessoes.

    Parameters
    ----------
    caminho_modelo : str
        Caminho do arquivo do Pipeline treinado.
    limiar : float
        Limiar de decisao para classificar uma sessao como compradora.

    Raises
    ------
    FileNotFoundError
        Se o arquivo do modelo nao existir.
    """

    def __init__(self, caminho_modelo: str, limiar: float) -> None:
        if not os.path.exists(caminho_modelo):
            raise FileNotFoundError(
                f"Modelo não encontrado em '{caminho_modelo}'. "
                "Rode 'python -m tech_challenge_intention_purchasing.app' "
                "para treinar o modelo."
            )

        self._pipeline = joblib.load(caminho_modelo)
        self._limiar = limiar

    def prever(self, sessoes: pd.DataFrame) -> pd.DataFrame:
        """
        Preve a intencao de compra de cada sessao.

        Parameters
        ----------
        sessoes : pd.DataFrame
            Sessoes no formato do CSV, sem a coluna Revenue.

        Returns
        -------
        pd.DataFrame
            Colunas "vai_comprar" (0/1) e "probabilidade" de cada sessao.
        """
        probabilidades = self._pipeline.predict_proba(sessoes)[:, 1]
        previsoes = aplicar_limiar(probabilidades, self._limiar)

        return pd.DataFrame(
            {"vai_comprar": previsoes, "probabilidade": probabilidades},
            index=sessoes.index,
        )
