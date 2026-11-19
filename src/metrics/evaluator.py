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


def aplicar_limiar(y_proba: ArrayLike, limiar: float) -> np.ndarray:
    """
    Converte probabilidades em classes 0/1: 1 quando a
    probabilidade é maior ou igual ao limiar.
    """
    y_proba = np.asarray(y_proba)
    return (y_proba >= limiar).astype(int)


class AvaliadorModelo:
    """
    Calcula e reporta as métricas de avaliação do modelo a partir de um limiar
    """

    def __init__(self, limiar: float) -> None:
        self._limiar = limiar

    def calcular_metricas(
        self, y_true: ArrayLike, y_proba: ArrayLike
    ) -> dict[str, float]:
        """Calcula accuracy, precision, recall, F1 e ROC-AUC."""
        y_pred = aplicar_limiar(y_proba, self._limiar)

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_proba),
        }

    def imprimir_relatorio(
        self, y_true: ArrayLike, y_proba: ArrayLike
    ) -> None:
        """Imprime a matriz de confusao e o relatorio de classificacao."""
        y_pred = aplicar_limiar(y_proba, self._limiar)

        print("Matriz de confusão:")
        print(confusion_matrix(y_true, y_pred))
        print("\nRelatório de Classificação:")
        print(classification_report(y_true, y_pred))

    @staticmethod
    def importancia_features(modelo: Pipeline) -> pd.Series:
        """
        Retorna de forma ordenada as features com maior importancia
        para a previsão do modelo
        """
        rf = modelo.named_steps["modelo"]
        nomes = modelo.named_steps["preprocessador"].get_feature_names_out()

        importancia = pd.Series(rf.feature_importances_, index=nomes)
        importancia = importancia.sort_values(ascending=False)

        return importancia
