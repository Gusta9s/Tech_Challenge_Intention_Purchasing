"""Metricas de avaliacao do modelo."""

from typing import Self
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.extract_data.divisao import Amostra

Metrica = Callable[[ArrayLike, ArrayLike], float]
MODELO_RELATORIO = (
    "Matriz de confusão:\n{matriz}\n\nRelatório de Classificação:\n{relatorio}"
)


def aplicar_limiar(probabilidades: ArrayLike, limiar: float) -> np.ndarray:
    """
    Transforma probabilidades em classes 0/1.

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


def especificidade(reais: ArrayLike, previsoes: ArrayLike) -> float:
    """
    Calcula a especificidade: verdadeiros negativos / todos os negativos.

    Parameters
    ----------
    reais : ArrayLike
        Classes verdadeiras (0/1).
    previsoes : ArrayLike
        Classes previstas (0/1).

    Returns
    -------
    float
        Proporcao de nao compradores identificados corretamente.
    """
    negativos, falsos, _, _ = confusion_matrix(
        reais, previsoes, labels=[0, 1]
    ).ravel()
    return negativos / (negativos + falsos)


def prefixar(prefixo: str, metricas: dict[str, float]) -> dict[str, float]:
    """
    Coloca o mesmo prefixo no nome de todas as metricas.

    Parameters
    ----------
    prefixo : str
        Texto colocado antes do nome (ex.: "treino_").
    metricas : dict of str to float
        Nome e valor de cada metrica.

    Returns
    -------
    dict of str to float
        Metricas com o nome prefixado.
    """
    return {f"{prefixo}{nome}": valor for nome, valor in metricas.items()}


perda_log = partial(log_loss, labels=[0, 1])

METRICAS_CLASSE: dict[str, Metrica] = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1_score": f1_score,
    "specificity": especificidade,
    "balanced_accuracy": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
}
METRICAS_PROB: dict[str, Metrica] = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "loss": perda_log,
}


class AvaliadorModelo:
    """
    Calcula e reporta as metricas de avaliacao do modelo a partir de um limiar.

    Parameters
    ----------
    limiar : float
        Limiar de decisao usado para converter probabilidades em classes.
    """

    def __init__(self: Self, limiar: float) -> None:
        """
        Guarda o limiar de decisao.

        Parameters
        ----------
        limiar : float
            Limiar de decisao entre compra e nao compra.
        """
        self._limiar = limiar

    def calcular_metricas(
        self: Self, reais: ArrayLike, probabilidades: ArrayLike
    ) -> dict[str, float]:
        """
        Calcula as metricas por classe (com o limiar) e por probabilidade.

        Parameters
        ----------
        reais : ArrayLike
        probabilidades : ArrayLike

        Returns
        -------
        dict of str to float
        """
        previsoes = self.classes_previstas(probabilidades)
        por_classe = self._aplicar(METRICAS_CLASSE, reais, previsoes)
        por_prob = self._aplicar(METRICAS_PROB, reais, probabilidades)
        return {**por_classe, **por_prob}

    @staticmethod
    def _aplicar(
        metricas: dict[str, Metrica], reais: ArrayLike, previstos: ArrayLike
    ) -> dict[str, float]:
        """
        Aplica cada metrica aos valores reais e previstos.

        Parameters
        ----------
        metricas : dict of str to Metrica
        reais : ArrayLike
        previstos : ArrayLike

        Returns
        -------
        dict of str to float
        """
        return {nome: fn(reais, previstos) for nome, fn in metricas.items()}

    def gerar_relatorio(
        self: Self, reais: ArrayLike, probabilidades: ArrayLike
    ) -> str:
        """
        Monta o texto com a matriz de confusao e o relatorio de classificacao.

        Parameters
        ----------
        reais : ArrayLike
        probabilidades : ArrayLike

        Returns
        -------
        str
        """
        previsoes = self.classes_previstas(probabilidades)
        return MODELO_RELATORIO.format(
            matriz=confusion_matrix(reais, previsoes),
            relatorio=classification_report(reais, previsoes),
        )

    def classes_previstas(self: Self, probabilidades: ArrayLike) -> np.ndarray:
        """
        Transforma probabilidades em classes 0/1 usando o limiar do avaliador.

        Parameters
        ----------
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.

        Returns
        -------
        np.ndarray
            Classes 0/1.
        """
        return aplicar_limiar(probabilidades, self._limiar)

    @staticmethod
    def curva_loss(modelo: Pipeline, amostra: Amostra) -> list[float] | None:
        """
        Calcula a loss apos cada iteracao de um modelo de boosting.

        Parameters
        ----------
        modelo : Pipeline
        amostra : Amostra

        Returns
        -------
        list of float or None
            Loss por iteracao; None se o algoritmo nao treina por iteracoes.
        """
        if not hasattr(modelo[-1], "staged_predict_proba"):
            return None
        transformadas = modelo[:-1].transform(amostra.features)
        estagios = modelo[-1].staged_predict_proba(transformadas)
        return [perda_log(amostra.alvo, previstos) for previstos in estagios]

    @staticmethod
    def importancia_features(modelo: Pipeline) -> pd.Series:
        """
        Retorna as features ordenadas da mais para a menos importante.

        Parameters
        ----------
        modelo : Pipeline
            Pipeline treinado (preprocessador + modelo).

        Returns
        -------
        pd.Series
            Importancia de cada feature, em ordem decrescente.
        """
        nomes = modelo[0].get_feature_names_out()
        importancia = pd.Series(
            AvaliadorModelo._pesos_das_features(modelo[-1]), index=nomes
        )
        return importancia.sort_values(ascending=False)

    @staticmethod
    def _pesos_das_features(estimador: object) -> np.ndarray:
        """
        Mede a influencia de cada feature segundo o tipo do estimador.

        Arvores: feature_importances_; regressao logistica: modulo dos
        coeficientes; MLP: media do modulo dos pesos da 1a camada.

        Parameters
        ----------
        estimador : object
            Estimador final do pipeline.

        Returns
        -------
        np.ndarray
            Um valor por feature, maior = mais influente.
        """
        if hasattr(estimador, "feature_importances_"):
            return estimador.feature_importances_
        if hasattr(estimador, "coef_"):
            return np.abs(estimador.coef_).mean(axis=0)
        return np.abs(estimador.coefs_[0]).mean(axis=1)
