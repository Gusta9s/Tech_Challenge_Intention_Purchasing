"""Graficos de performance do modelo."""

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

TAMANHO_PADRAO = (6, 5)
ROTULO_ITERACAO = "Iteração"
ROTULO_LOSS = "Loss (log loss)"


def _nova_figura(titulo: str) -> tuple[Figure, Axes]:
    """
    Cria uma figura com um eixo (Figure, sem backend global do pyplot).

    Parameters
    ----------
    titulo : str
        Titulo do grafico.

    Returns
    -------
    tuple of (Figure, Axes)
        Figura e seu eixo, prontos para receber o grafico.
    """
    figura = Figure(figsize=TAMANHO_PADRAO, layout="constrained")
    eixo = figura.subplots()
    eixo.set_title(titulo)
    return figura, eixo


def figura_matriz_confusao(reais: ArrayLike, previsoes: ArrayLike) -> Figure:
    """
    Desenha a matriz de confusao (classes reais x previstas 0/1).

    Parameters
    ----------
    reais : ArrayLike
    previsoes : ArrayLike

    Returns
    -------
    Figure
    """
    figura, eixo = _nova_figura("Matriz de confusão")
    ConfusionMatrixDisplay.from_predictions(
        reais, previsoes, ax=eixo, colorbar=False
    )
    return figura


def figura_curva_roc(reais: ArrayLike, probabilidades: ArrayLike) -> Figure:
    """
    Desenha a curva ROC com a diagonal do acaso.

    Parameters
    ----------
    reais : ArrayLike
    probabilidades : ArrayLike

    Returns
    -------
    Figure
    """
    figura, eixo = _nova_figura("Curva ROC")
    RocCurveDisplay.from_predictions(
        reais, probabilidades, ax=eixo, plot_chance_level=True
    )
    return figura


def figura_curva_precisao_recall(
    reais: ArrayLike, probabilidades: ArrayLike
) -> Figure:
    """
    Desenha a curva precisao x recall.

    Parameters
    ----------
    reais : ArrayLike
    probabilidades : ArrayLike

    Returns
    -------
    Figure
    """
    figura, eixo = _nova_figura("Curva precisão x recall")
    PrecisionRecallDisplay.from_predictions(
        reais, probabilidades, ax=eixo, plot_chance_level=True
    )
    return figura


def figura_importancia_features(
    importancia: pd.Series, quantidade: int = 15
) -> Figure:
    """
    Desenha as features mais importantes (em ordem decrescente).

    Parameters
    ----------
    importancia : pd.Series
    quantidade : int

    Returns
    -------
    Figure
    """
    figura, eixo = _nova_figura(f"Top {quantidade} features")
    principais = importancia.head(quantidade)[::-1]
    eixo.barh(principais.index, principais.to_numpy())
    eixo.set_xlabel("Importância")
    return figura


def _figura_de_linhas(titulo: str, series: dict[str, list[float]]) -> Figure:
    """
    Desenha uma linha por serie, com o numero da iteracao no eixo x.

    Parameters
    ----------
    titulo : str
    series : dict of str to list of float

    Returns
    -------
    Figure
    """
    figura, eixo = _nova_figura(titulo)
    for nome, valores in series.items():
        eixo.plot(range(1, len(valores) + 1), valores, label=nome)
    eixo.set(xlabel=ROTULO_ITERACAO, ylabel=ROTULO_LOSS)
    eixo.legend()
    return figura


def figura_curva_loss(treino: list[float], teste: list[float]) -> Figure:
    """
    Desenha a loss de treino e de teste a cada iteracao.

    Parameters
    ----------
    treino : list of float
    teste : list of float

    Returns
    -------
    Figure
    """
    series = {"treino": treino, "teste": teste}
    return _figura_de_linhas("Loss por iteração", series)
