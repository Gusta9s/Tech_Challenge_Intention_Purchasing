import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def converter_para_int(colunas: pd.DataFrame) -> pd.DataFrame:
    """
    Converte colunas booleanas em 0/1.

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
        self,
        target: str,
        colunas_categoricas: tuple[str, ...],
        colunas_booleanas: tuple[str, ...],
    ) -> None:
        self._target = target
        self._colunas_categoricas = colunas_categoricas
        self._colunas_booleanas = colunas_booleanas

    def separar_features_target(
        self, dados: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Separa os dados do DataFrame em features e target.

        Parameters
        ----------
        dados : pd.DataFrame
            DataFrame completo, incluindo a coluna alvo.

        Returns
        -------
        tuple of (pd.DataFrame, pd.Series)
            Features (sem o target) e target convertido para inteiro.
        """
        features = dados.drop(columns=[self._target])
        alvo = dados[self._target].astype(int)
        return features, alvo

    def gerar_dataset_processado(
        self, features: pd.DataFrame, alvo: pd.Series
    ) -> pd.DataFrame:
        """
        Gera o dataset final, depois de todo o pre-processamento.

        Aplica o ColumnTransformer nas features e anexa o target, no estado
        em que os dados chegam ao algoritmo.

        Parameters
        ----------
        features : pd.DataFrame
            Features sem o target.
        alvo : pd.Series
            Target convertido para inteiro.

        Returns
        -------
        pd.DataFrame
            Features processadas com a coluna alvo no final.
        """
        transformador = self.criar_preprocessador()
        transformador.set_params(categoricas__sparse_output=False)
        transformador.set_output(transform="pandas")
        processado = transformador.fit_transform(features)
        processado[self._target] = alvo
        return processado

    def _transformador_categorico(self) -> tuple:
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

    def _transformador_booleano(self) -> tuple:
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

    def criar_preprocessador(self) -> ColumnTransformer:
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
