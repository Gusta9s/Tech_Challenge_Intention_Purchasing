import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.preprocessor import PreProcessador


class Treinador:
    """
    Monta, treina e salva o Pipeline (pre-processador + Random Forest).
    """

    def __init__(
        self,
        preprocessador: PreProcessador,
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
        """Cria um Pipeline novo, ainda nao treinado."""
        rf = RandomForestClassifier(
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
                ("modelo", rf),
            ]
        )

    def _verificar_treinado(self) -> None:
        """Garante que treinar() foi chamado antes de usar o modelo."""
        if self._pipeline is None:
            raise RuntimeError(
                "O modelo ainda nao foi treinado. Chame treinar() antes."
            )

    def treinar(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Treina o Pipeline, guarda no objeto e o retorna."""
        modelo = self._criar_pipeline()
        modelo.fit(X_train, y_train)

        self._pipeline = modelo

        return modelo

    def prever_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna a probabilidade de compra (classe 1) de cada linha."""
        self._verificar_treinado()
        return self._pipeline.predict_proba(X)[:, 1]

    def salvar(self, caminho: str) -> None:
        """Salva o Pipeline treinado no caminho informado."""
        self._verificar_treinado()
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        joblib.dump(self._pipeline, caminho)
