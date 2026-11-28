import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tech_challenge_intention_purchasing.metrics import graficos
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
)

REAIS = np.array([0, 0, 0, 1, 1, 1])
PROBABILIDADES = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.9])


def test_metricas_incluem_padrao_e_customizadas() -> None:
    """Calcula as metricas padrao e as customizadas, incluindo a loss."""
    metricas = AvaliadorModelo(0.5).calcular_metricas(REAIS, PROBABILIDADES)

    assert set(metricas) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "specificity",
        "balanced_accuracy",
        "pr_auc",
        "mcc",
        "loss",
    }
    # limiar 0.5: previsoes [0, 0, 1, 0, 1, 1]
    assert metricas["specificity"] == pytest.approx(2 / 3)
    assert metricas["recall"] == pytest.approx(2 / 3)
    assert metricas["loss"] > 0


def test_relatorio_tem_matriz_e_classificacao() -> None:
    """O relatorio em texto traz a matriz de confusao e o classification."""
    relatorio = AvaliadorModelo(0.5).gerar_relatorio(REAIS, PROBABILIDADES)

    assert "Matriz de confusão" in relatorio
    assert "precision" in relatorio


def _treinar(estimador) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """Treina um pipeline pequeno com as etapas esperadas pelo avaliador."""
    rng = np.random.default_rng(0)
    dados = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
    alvo = (dados["a"] > 0).astype(int)
    pipeline = Pipeline(
        [("preprocessador", StandardScaler()), ("modelo", estimador)]
    )
    return pipeline.fit(dados, alvo), dados, alvo


def test_curva_loss_por_iteracao_no_boosting() -> None:
    """Boosting devolve uma loss por estagio, decrescendo no treino."""
    pipeline, dados, alvo = _treinar(
        GradientBoostingClassifier(n_estimators=5, random_state=0)
    )

    curva = AvaliadorModelo.curva_loss(pipeline, dados, alvo)

    assert len(curva) == 5
    assert curva[-1] < curva[0]


def test_curva_loss_ausente_na_random_forest() -> None:
    """Random Forest nao treina por iteracoes, entao nao tem curva."""
    pipeline, dados, alvo = _treinar(
        RandomForestClassifier(n_estimators=3, random_state=0)
    )

    assert AvaliadorModelo.curva_loss(pipeline, dados, alvo) is None


def test_graficos_retornam_figuras() -> None:
    """Cada grafico de performance e uma Figure do matplotlib."""
    previsoes = (PROBABILIDADES >= 0.5).astype(int)
    importancia = pd.Series([0.7, 0.3], index=["x", "y"])

    figuras = [
        graficos.figura_matriz_confusao(REAIS, previsoes),
        graficos.figura_curva_roc(REAIS, PROBABILIDADES),
        graficos.figura_curva_precisao_recall(REAIS, PROBABILIDADES),
        graficos.figura_importancia_features(importancia),
        graficos.figura_curva_loss([0.6, 0.5], [0.65, 0.6]),
    ]

    assert all(isinstance(figura, Figure) for figura in figuras)
