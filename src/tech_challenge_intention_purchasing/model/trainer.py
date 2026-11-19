import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)


class Treinador:
    """
    Monta, treina e salva o Pipeline (pre-processador + Random Forest).

    Parameters
    ----------
    preprocessador : Preprocessador
        Responsavel por criar o ColumnTransformer do Pipeline.
    n_estimators : int
        Numero de arvores da Random Forest.
    max_depth : int
        Profundidade maxima de cada arvore.
    class_weight : str
        Estrategia de balanceamento de classes.
    random_state : int
        Semente para reproducibilidade.
    """

    def __init__(
        self,
        preprocessador: Preprocessador,
        n_estimators: int,
        max_depth: int,
        class_weight: str,
        random_state: int,
    ) -> None:
        self._preprocessador = preprocessador
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._class_weight = class_weight
        self._random_state = random_state
        self._pipeline: Pipeline | None = None

    def _criar_pipeline(self) -> Pipeline:
        """
        Cria um Pipeline novo, ainda nao treinado.

        Returns
        -------
        Pipeline
            Pre-processador seguido da Random Forest.
        """
        floresta = RandomForestClassifier(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            class_weight=self._class_weight,
            random_state=self._random_state,
        )

        return Pipeline(
            [
                (
                    "preprocessador",
                    self._preprocessador.criar_preprocessador(),
                ),
                ("modelo", floresta),
            ]
        )

    def _verificar_treinado(self) -> None:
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

    def treinar(
        self, features_treino: pd.DataFrame, alvo_treino: pd.Series
    ) -> Pipeline:
        """
        Treina o Pipeline, guarda no objeto e o retorna.

        Parameters
        ----------
        features_treino : pd.DataFrame
            Features do conjunto de treino.
        alvo_treino : pd.Series
            Target do conjunto de treino.

        Returns
        -------
        Pipeline
            Pipeline treinado.
        """
        modelo = self._criar_pipeline()
        modelo.fit(features_treino, alvo_treino)

        self._pipeline = modelo

        return modelo

    def prever_proba(self, features: pd.DataFrame) -> np.ndarray:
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

        Raises
        ------
        RuntimeError
            Se o modelo ainda nao foi treinado.
        """
        self._verificar_treinado()
        return self._pipeline.predict_proba(features)[:, 1]

    def salvar(self, caminho: str) -> None:
        """
        Salva o Pipeline treinado no caminho informado.

        Parameters
        ----------
        caminho : str
            Caminho do arquivo de saida; os diretorios sao criados.

        Raises
        ------
        RuntimeError
            Se o modelo ainda nao foi treinado.
        """
        self._verificar_treinado()
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        joblib.dump(self._pipeline, caminho)
