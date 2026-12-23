"""Registro dos artefatos de avaliacao no MLflow."""

import logging
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.extract_data.divisao import (
    DivisaoDados,
)
from tech_challenge_intention_purchasing.metrics import graficos
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
)
from tech_challenge_intention_purchasing.model.rastreabilidade import (
    ModeloSerializado,
    hash_valores,
)
from tech_challenge_intention_purchasing.model.registrador import (
    RegistradorMlflow,
)

logger = logging.getLogger(__name__)

FIGURAS_DE_PROBABILIDADE = {
    "curva_roc": graficos.figura_curva_roc,
    "curva_precisao_recall": graficos.figura_curva_precisao_recall,
}


class ResultadoTreino(NamedTuple):
    """Pipeline treinado, os dados, os segundos e o modelo serializado."""

    pipeline: Pipeline
    divisao: DivisaoDados
    segundos: float
    serializado: ModeloSerializado


class RegistroAvaliacao:
    """
    Registra no MLflow os artefatos da avaliacao de um modelo treinado.

    Relatorio de classificacao, graficos de performance, importancia das
    features, curvas de loss e o hash das previsoes (que prova que duas
    execucoes geraram exatamente as mesmas previsoes).

    Parameters
    ----------
    registrador : RegistradorMlflow
        Registrador da run aberta.
    avaliador : AvaliadorModelo
        Calcula relatorio, classes previstas e curvas de loss.
    """

    def __init__(
        self: Self, registrador: RegistradorMlflow, avaliador: AvaliadorModelo
    ) -> None:
        """
        Guarda o registrador da run e o avaliador.

        Parameters
        ----------
        registrador : RegistradorMlflow
            Registrador da run no MLflow.
        avaliador : AvaliadorModelo
            Avaliador que calcula as metricas do modelo.
        """
        self._registrador = registrador
        self._avaliador = avaliador

    def registrar(self: Self, resultado: ResultadoTreino) -> None:
        """
        Registra todos os artefatos de avaliacao do resultado.

        Parameters
        ----------
        resultado : ResultadoTreino
            Pipeline treinado e dados de treino e de teste.
        """
        teste = resultado.divisao.teste
        probabilidades = resultado.pipeline.predict_proba(teste.features)
        probabilidades = probabilidades[:, 1]
        self._registrar_relatorio(teste.alvo, probabilidades)
        self._registrar_graficos(teste.alvo, probabilidades)
        self._registrar_importancia(resultado.pipeline)
        self._registrar_curva_loss(resultado)
        self._registrador.definir_tags(
            {"sha256_predicoes": hash_valores(probabilidades)}
        )

    def _registrar_relatorio(
        self: Self, alvo: pd.Series, prob: np.ndarray
    ) -> None:
        """
        Registra o relatorio de classificacao no log e como artefato.

        Parameters
        ----------
        alvo : pd.Series
            Classes verdadeiras do teste.
        prob : np.ndarray
            Probabilidades previstas para o teste.
        """
        relatorio = self._avaliador.gerar_relatorio(alvo, prob)
        logger.info("Relatorio de avaliacao:\n%s", relatorio)
        self._registrador.registrar_texto(
            relatorio, "relatorio_classificacao.txt"
        )

    def _registrar_graficos(
        self: Self, alvo: pd.Series, prob: np.ndarray
    ) -> None:
        """
        Registra matriz de confusao, curva ROC e curva precisao x recall.

        Parameters
        ----------
        alvo : pd.Series
            Classes verdadeiras do teste.
        prob : np.ndarray
            Probabilidades previstas para o teste.
        """
        previsoes = self._avaliador.classes_previstas(prob)
        matriz = graficos.figura_matriz_confusao(alvo, previsoes)
        self._registrador.registrar_figura(matriz, "matriz_confusao")
        for nome, desenhar in FIGURAS_DE_PROBABILIDADE.items():
            self._registrador.registrar_figura(desenhar(alvo, prob), nome)

    def _registrar_importancia(self: Self, pipeline: Pipeline) -> None:
        """
        Registra as features que mais influenciaram, em log, CSV e grafico.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        """
        importancia = AvaliadorModelo.importancia_features(pipeline)
        logger.info("Top 10 features:\n%s", importancia.head(10).to_string())
        csv = importancia.to_csv(header=["importancia"])
        self._registrador.registrar_texto(csv, "importancia_features.csv")
        figura = graficos.figura_importancia_features(importancia)
        self._registrador.registrar_figura(figura, "importancia_features")

    def _registrar_curva_loss(self: Self, resultado: ResultadoTreino) -> None:
        """
        Registra a loss de treino e de teste a cada iteracao (so boosting).

        Parameters
        ----------
        resultado : ResultadoTreino
            Pipeline treinado e dados de treino e de teste.
        """
        pipeline, divisao = resultado.pipeline, resultado.divisao
        treino = self._avaliador.curva_loss(pipeline, divisao.treino)
        if treino is None:
            logger.info("Algoritmo sem loss por iteracao; curva nao gerada.")
            return
        teste = self._avaliador.curva_loss(pipeline, divisao.teste)
        self._registrar_series(treino, teste)

    def _registrar_series(
        self: Self, treino: list[float], teste: list[float]
    ) -> None:
        """
        Registra as series de loss e o grafico que as compara.

        Parameters
        ----------
        treino : list of float
        teste : list of float
        """
        self._registrador.registrar_serie("treino_loss_iteracao", treino)
        self._registrador.registrar_serie("teste_loss_iteracao", teste)
        figura = graficos.figura_curva_loss(treino, teste)
        self._registrador.registrar_figura(figura, "curva_loss")
