"""Divisao dos dados em treino e teste."""

from typing import NamedTuple, Self

import pandas as pd
from sklearn.model_selection import train_test_split


class Amostra(NamedTuple):
    """Features e target de um conjunto de linhas."""

    features: pd.DataFrame
    alvo: pd.Series


class DivisaoDados(NamedTuple):
    """Dados separados em treino e teste."""

    treino: Amostra
    teste: Amostra


class Divisor:
    """
    Separa treino e teste mantendo a proporcao de compradores.

    Parameters
    ----------
    test_size : float
        Proporcao do conjunto de teste.
    semente : int
        Semente da divisao, para reproducibilidade.
    """

    def __init__(self: Self, test_size: float, semente: int) -> None:
        """
        Guarda a proporcao de teste e a semente.

        Parameters
        ----------
        test_size : float
            Proporcao de dados reservada para teste.
        semente : int
            Semente aleatoria, para resultados reproduziveis.
        """
        self._opcoes = {"test_size": test_size, "random_state": semente}

    def dividir(self: Self, amostra: Amostra) -> DivisaoDados:
        """
        Divide features e target em treino e teste estratificados.

        Parameters
        ----------
        amostra : Amostra
            Features e target completos.

        Returns
        -------
        DivisaoDados
            Amostras de treino e de teste.
        """
        partes = train_test_split(
            *amostra, stratify=amostra.alvo, **self._opcoes
        )
        return DivisaoDados(Amostra(*partes[0::2]), Amostra(*partes[1::2]))
