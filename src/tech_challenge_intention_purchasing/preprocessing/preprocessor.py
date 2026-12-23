"""Separacao de features e alvo e transformacoes do Pipeline."""

from typing import Self
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from tech_challenge_intention_purchasing.extract_data.divisao import Amostra


def converter_para_int(colunas: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma colunas booleanas em 0/1.

    Fica fora da classe para que o joblib consiga salvar o Pipeline (ele
    guarda so a referencia).

    Parameters
    ----------
    colunas : pd.DataFrame
        DataFrame com as colunas booleanas a converter.

    Returns
    -------
    pd.DataFrame
        DataFrame com os mesmos dados convertidos para inteiros.
    """
    return colunas.astype(int)


class Preprocessador:
    """
    Separa features e target e monta o ColumnTransformer do Pipeline.

    Parameters
    ----------
    target : str
        Nome da coluna alvo.
    colunas_categoricas : tuple of str
        Colunas que recebem codificacao one-hot.
    colunas_booleanas : tuple of str
        Colunas booleanas convertidas para 0/1.
    """

    def __init__(
        self: Self,
        target: str,
        colunas_categoricas: tuple[str, ...],
        colunas_booleanas: tuple[str, ...],
    ) -> None:
        """
        Guarda o alvo e as colunas categoricas e booleanas.

        Parameters
        ----------
        target : str
            Nome da coluna alvo.
        colunas_categoricas : tuple[str, ...]
            Colunas categoricas, codificadas com one-hot.
        colunas_booleanas : tuple[str, ...]
            Colunas booleanas, convertidas para inteiro.
        """
        self._target = target
        self._colunas_categoricas = colunas_categoricas
        self._colunas_booleanas = colunas_booleanas

    def separar_features_target(self: Self, dados: pd.DataFrame) -> Amostra:
        """
        Separa os dados do DataFrame em features e target.

        Parameters
        ----------
        dados : pd.DataFrame
            DataFrame completo, incluindo a coluna alvo.

        Returns
        -------
        Amostra
            Features (sem o target) e target convertido para inteiro.
        """
        features = dados.drop(columns=[self._target])
        return Amostra(features, dados[self._target].astype(int))

    def gerar_dataset_processado(self: Self, amostra: Amostra) -> pd.DataFrame:
        """
        Gera o dataset final, depois de todo o pre-processamento.

        Parameters
        ----------
        amostra : Amostra
            Features e target completos.

        Returns
        -------
        pd.DataFrame
            Features processadas com a coluna alvo no final.
        """
        transformador = self.criar_preprocessador()
        transformador.set_params(categoricas__sparse_output=False)
        transformador.set_output(transform="pandas")
        processado = transformador.fit_transform(amostra.features)
        return processado.assign(**{self._target: amostra.alvo})

    def _transformador_categorico(self: Self) -> tuple:
        """
        Monta a etapa de codificacao one-hot das colunas categoricas.

        Returns
        -------
        tuple
            Tupla (nome, transformador, colunas) para o ColumnTransformer.
        """
        return (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            self._colunas_categoricas,
        )

    def _transformador_booleano(self: Self) -> tuple:
        """
        Monta a etapa de conversao das colunas booleanas para 0/1.

        Returns
        -------
        tuple
            Tupla (nome, transformador, colunas) para o ColumnTransformer.
        """
        return (
            "booleanas",
            FunctionTransformer(
                converter_para_int,
                feature_names_out="one-to-one",
            ),
            self._colunas_booleanas,
        )

    def criar_preprocessador(self: Self) -> ColumnTransformer:
        """
        Cria o ColumnTransformer do Pipeline.

        Categoricas recebem one-hot, booleanas sao convertidas para 0/1 e
        numericas passam direto.

        Returns
        -------
        ColumnTransformer
            Transformador pronto para ser usado no Pipeline.
        """
        return ColumnTransformer(
            transformers=[
                self._transformador_categorico(),
                self._transformador_booleano(),
            ],
            remainder="passthrough",
        )
