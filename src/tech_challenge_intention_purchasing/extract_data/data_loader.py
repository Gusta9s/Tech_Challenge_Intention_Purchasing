import os

import pandas as pd


class CarregadorDados:
    """
    Le o dataset bruto a partir de um arquivo CSV.

    Parameters
    ----------
    caminho : str
        Caminho do arquivo CSV.
    """

    def __init__(self, caminho: str) -> None:
        self._caminho = caminho

    def carregar(self) -> pd.DataFrame:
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
                f"Dataset não encontrado em '{self._caminho}'. "
                "Favor inserir o arquivo no local indicado."
            )

        return pd.read_csv(self._caminho)
