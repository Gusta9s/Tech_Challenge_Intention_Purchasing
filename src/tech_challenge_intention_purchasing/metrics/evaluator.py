import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def aplicar_limiar(probabilidades: ArrayLike, limiar: float) -> np.ndarray:
    """
    Converte probabilidades em classes 0/1.

    Parameters
    ----------
    probabilidades : ArrayLike
        Probabilidades previstas da classe positiva.
    limiar : float
        Valor a partir do qual a classe prevista e 1.

    Returns
    -------
    np.ndarray
        Classes 0/1: 1 quando a probabilidade e maior ou igual ao limiar.
    """
    probabilidades = np.asarray(probabilidades)
    return (probabilidades >= limiar).astype(int)


class AvaliadorModelo:
    """
    Calcula e reporta as metricas de avaliacao do modelo a partir de um limiar.

    Parameters
    ----------
    limiar : float
        Limiar de decisao usado para converter probabilidades em classes.
    """

    def __init__(self, limiar: float) -> None:
        self._limiar = limiar

    def calcular_metricas(
        self, valores_reais: ArrayLike, probabilidades: ArrayLike
    ) -> dict[str, float]:
        """
        Calcula accuracy, precision, recall, F1 e ROC-AUC.

        Parameters
        ----------
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.

        Returns
        -------
        dict of str to float
            Nome da metrica e seu valor.
        """
        previsoes = aplicar_limiar(probabilidades, self._limiar)

        return {
            "accuracy": accuracy_score(valores_reais, previsoes),
            "precision": precision_score(valores_reais, previsoes),
            "recall": recall_score(valores_reais, previsoes),
            "f1_score": f1_score(valores_reais, previsoes),
            "roc_auc": roc_auc_score(valores_reais, probabilidades),
        }

    def imprimir_relatorio(
        self, valores_reais: ArrayLike, probabilidades: ArrayLike
    ) -> None:
        """
        Imprime a matriz de confusao e o relatorio de classificacao.

        Parameters
        ----------
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.
        """
        previsoes = aplicar_limiar(probabilidades, self._limiar)

        print("Matriz de confusão:")
        print(confusion_matrix(valores_reais, previsoes))
        print("\nRelatório de Classificação:")
        print(classification_report(valores_reais, previsoes))

    @staticmethod
    def importancia_features(modelo: Pipeline) -> pd.Series:
        """
        Retorna as features ordenadas da mais para a menos importante.

        Parameters
        ----------
        modelo : Pipeline
            Pipeline treinado com as etapas "preprocessador" e "modelo".

        Returns
        -------
        pd.Series
            Importancia de cada feature, em ordem decrescente.
        """
        floresta = modelo.named_steps["modelo"]
        nomes = modelo.named_steps["preprocessador"].get_feature_names_out()

        importancia = pd.Series(floresta.feature_importances_, index=nomes)
        importancia = importancia.sort_values(ascending=False)

        return importancia
