import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

# Figure (e nao pyplot): nao depende de backend grafico nem acumula figuras
# abertas, o que importa em um container sem display e com pouca memoria.
TAMANHO_PADRAO = (6, 5)


def _nova_figura(titulo: str) -> tuple[Figure, Axes]:
    """
    Cria uma figura com um unico eixo e o titulo informado.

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


def figura_matriz_confusao(
    valores_reais: ArrayLike, previsoes: ArrayLike
) -> Figure:
    """
    Desenha a matriz de confusao.

    Parameters
    ----------
    valores_reais : ArrayLike
        Classes verdadeiras (0/1).
    previsoes : ArrayLike
        Classes previstas (0/1), ja com o limiar aplicado.

    Returns
    -------
    Figure
        Grafico da matriz de confusao.
    """
    figura, eixo = _nova_figura("Matriz de confusão")
    ConfusionMatrixDisplay.from_predictions(
        valores_reais, previsoes, ax=eixo, colorbar=False
    )
    return figura


def figura_curva_roc(
    valores_reais: ArrayLike, probabilidades: ArrayLike
) -> Figure:
    """
    Desenha a curva ROC.

    Parameters
    ----------
    valores_reais : ArrayLike
        Classes verdadeiras (0/1).
    probabilidades : ArrayLike
        Probabilidades previstas da classe positiva.

    Returns
    -------
    Figure
        Grafico da curva ROC com a diagonal do acaso.
    """
    figura, eixo = _nova_figura("Curva ROC")
    RocCurveDisplay.from_predictions(
        valores_reais, probabilidades, ax=eixo, plot_chance_level=True
    )
    return figura


def figura_curva_precisao_recall(
    valores_reais: ArrayLike, probabilidades: ArrayLike
) -> Figure:
    """
    Desenha a curva precisao x recall.

    Parameters
    ----------
    valores_reais : ArrayLike
        Classes verdadeiras (0/1).
    probabilidades : ArrayLike
        Probabilidades previstas da classe positiva.

    Returns
    -------
    Figure
        Grafico da curva precisao x recall.
    """
    figura, eixo = _nova_figura("Curva precisão x recall")
    PrecisionRecallDisplay.from_predictions(
        valores_reais, probabilidades, ax=eixo, plot_chance_level=True
    )
    return figura


def figura_importancia_features(
    importancia: pd.Series, quantidade: int = 15
) -> Figure:
    """
    Desenha as features mais importantes do modelo.

    Parameters
    ----------
    importancia : pd.Series
        Importancia de cada feature, em ordem decrescente.
    quantidade : int
        Quantas features mostrar.

    Returns
    -------
    Figure
        Grafico de barras horizontais, da mais para a menos importante.
    """
    figura, eixo = _nova_figura(f"Top {quantidade} features")
    principais = importancia.head(quantidade)
    eixo.barh(principais.index[::-1], principais.to_numpy()[::-1])
    eixo.set_xlabel("Importância")
    return figura


def figura_curva_loss(
    loss_treino: list[float], loss_teste: list[float]
) -> Figure:
    """
    Desenha a loss de treino e de teste a cada iteracao.

    Parameters
    ----------
    loss_treino : list of float
        Loss no conjunto de treino apos cada iteracao.
    loss_teste : list of float
        Loss no conjunto de teste apos cada iteracao.

    Returns
    -------
    Figure
        Grafico com as duas curvas de loss.
    """
    figura, eixo = _nova_figura("Loss por iteração")
    eixo.plot(range(1, len(loss_treino) + 1), loss_treino, label="treino")
    eixo.plot(range(1, len(loss_teste) + 1), loss_teste, label="teste")
    eixo.set_xlabel("Iteração")
    eixo.set_ylabel("Loss (log loss)")
    eixo.legend()
    return figura
