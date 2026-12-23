"""Montagem e treino do Pipeline."""

from typing import Self
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tech_challenge_intention_purchasing.extract_data.divisao import Amostra
from tech_challenge_intention_purchasing.model.algoritmos import (
    EstrategiaAlgoritmo,
)
from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)


class Treinador:
    """
    Monta, treina e salva o Pipeline (pre-processador + algoritmo).

    Parameters
    ----------
    preprocessador : Preprocessador
        Responsavel por criar o ColumnTransformer do Pipeline.
    estrategia : EstrategiaAlgoritmo
        Estrategia que cria o algoritmo de classificacao do Pipeline.
    """

    def __init__(
        self: Self,
        preprocessador: Preprocessador,
        estrategia: EstrategiaAlgoritmo,
    ) -> None:
        """
        Guarda o preprocessador e a estrategia do algoritmo.

        Parameters
        ----------
        preprocessador : Preprocessador
            Preprocessador das features.
        estrategia : EstrategiaAlgoritmo
            Estrategia do algoritmo escolhido.
        """
        self._preprocessador = preprocessador
        self._estrategia = estrategia
        self._pipeline: Pipeline | None = None

    def _criar_pipeline(self: Self) -> Pipeline:
        """
        Cria um Pipeline novo, ainda nao treinado.

        Returns
        -------
        Pipeline
            Pre-processador, padronizacao (so para os algoritmos sensiveis
            a escala, como regressao logistica e MLP) e algoritmo escolhido.
        """
        etapas = [
            ("preprocessador", self._preprocessador.criar_preprocessador())
        ]
        if self._estrategia.precisa_padronizar:
            etapas.append(("padronizacao", StandardScaler()))
        etapas.append(("modelo", self._estrategia.criar()))
        return Pipeline(etapas)

    def _verificar_treinado(self: Self) -> None:
        """
        Garante que treinar() foi chamado antes de usar o modelo.

        Raises
        ------
        RuntimeError
            Se o modelo ainda nao foi treinado.
        """
        if self._pipeline is None:
            raise RuntimeError(
                "O modelo ainda nao foi treinado. Chame treinar() antes."
            )

    def treinar(self: Self, amostra: Amostra) -> Pipeline:
        """
        Treina o Pipeline, guarda no objeto e o retorna.

        Parameters
        ----------
        amostra : Amostra
            Features e target do conjunto de treino.

        Returns
        -------
        Pipeline
        """
        modelo = self._criar_pipeline()
        pesos = self._estrategia.pesos_amostra(amostra.alvo)
        peso = {} if pesos is None else {"modelo__sample_weight": pesos}
        self._pipeline = modelo.fit(amostra.features, amostra.alvo, **peso)
        return self._pipeline

    def prever_proba(self: Self, features: pd.DataFrame) -> np.ndarray:
        """
        Retorna a probabilidade de compra (classe 1) de cada linha.

        Parameters
        ----------
        features : pd.DataFrame
            Features no mesmo formato usado no treino.

        Returns
        -------
        np.ndarray
            Probabilidade da classe positiva para cada linha.
        """
        self._verificar_treinado()
        return self._pipeline.predict_proba(features)[:, 1]
