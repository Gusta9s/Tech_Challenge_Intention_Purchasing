import joblib
import pandas as pd

from tech_challenge_intention_purchasing.metrics.evaluator import (
    aplicar_limiar,
)
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)


class Preditor:
    """
    Carrega a versao mais recente do modelo e preve a intencao de compra.

    Usa apenas a versao mais recente do Pipeline salvo para prever novas
    sessoes.

    Parameters
    ----------
    versionador : VersionadorArquivo
        Localiza as versoes salvas do modelo; so a mais recente e usada.
    limiar : float
        Limiar de decisao para classificar uma sessao como compradora.

    Raises
    ------
    FileNotFoundError
        Se nao houver nenhuma versao do modelo salva.
    """

    def __init__(self, versionador: VersionadorArquivo, limiar: float) -> None:
        caminho_modelo = versionador.caminho_mais_recente()
        if caminho_modelo is None:
            raise FileNotFoundError(
                "Nenhuma versao do modelo encontrada. "
                "Rode 'python -m tech_challenge_intention_purchasing.app' "
                "para treinar o modelo."
            )

        self._caminho_modelo = caminho_modelo
        self._pipeline = joblib.load(caminho_modelo)
        self._limiar = limiar

    @property
    def caminho_modelo(self) -> str:
        """Caminho do arquivo da versao do modelo carregada."""
        return self._caminho_modelo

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
