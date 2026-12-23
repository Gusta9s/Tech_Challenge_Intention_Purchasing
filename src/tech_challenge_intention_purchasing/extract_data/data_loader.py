"""Leitura do dataset bruto em CSV."""

from typing import Self
import os

import pandas as pd

MENSAGEM_AUSENTE = (
    "Dataset não encontrado em '{caminho}'. "
    "Favor inserir o arquivo no local indicado."
)


class CarregadorDados:
    """
    Le o dataset bruto a partir de um arquivo CSV.

    Parameters
    ----------
    caminho : str
        Caminho do arquivo CSV.
    """

    def __init__(self: Self, caminho: str) -> None:
        """
        Guarda o caminho do CSV.

        Parameters
        ----------
        caminho : str
            Caminho do arquivo CSV.
        """
        self._caminho = caminho

    def carregar(self: Self) -> pd.DataFrame:
        """
        Le o CSV e devolve um DataFrame; falha cedo se ele nao existir.

        Returns
        -------
        pd.DataFrame
            Dados brutos lidos do arquivo.

        Raises
        ------
        FileNotFoundError
            Se o arquivo nao existir no caminho informado.
        """
        if not os.path.exists(self._caminho):
            raise FileNotFoundError(
                MENSAGEM_AUSENTE.format(caminho=self._caminho)
            )
        return pd.read_csv(self._caminho)
