import os

import joblib
import pandas as pd

from src.metrics.evaluator import aplicar_limiar


class Preditor:
    """
    Carrega o Pipeline salvo e preve a intencao de compra de novas sessoes.
    """

    def __init__(self, caminho_modelo: str, limiar: float) -> None:
        """Carrega o Pipeline treinado (pre-processador + Random Forest)."""
        if not os.path.exists(caminho_modelo):
            raise FileNotFoundError(
                f"Modelo não encontrado em '{caminho_modelo}'. "
                "Rode 'python -m src.app' para treinar o modelo."
            )

        self._pipeline = joblib.load(caminho_modelo)
        self._limiar = limiar

    def prever(self, dados: pd.DataFrame) -> pd.DataFrame:
        """
        Recebe sessoes no formato do CSV, sem a coluna Revenue, e devolve
        a previsao (0/1) e a probabilidade de compra de cada uma.
        """
        proba = self._pipeline.predict_proba(dados)[:, 1]
        previsao = aplicar_limiar(proba, self._limiar)

        return pd.DataFrame(
            {"vai_comprar": previsao, "probabilidade": proba},
            index=dados.index,
        )
