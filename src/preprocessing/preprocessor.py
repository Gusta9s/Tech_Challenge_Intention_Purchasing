import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def converter_para_int(X: pd.DataFrame) -> pd.DataFrame:
    """
    Converte colunas booleanas em 0/1. Fica fora da classe para que o
    joblib consiga salvar o Pipeline (ele guarda so a referencia).
    """
    return X.astype(int)


class PreProcessador:
    """
    Separa features e target e monta o ColumnTransformer usado no Pipeline.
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

    def separar_x_y(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Separa os dados do data frame em
        X: features
        y: target
        """
        X = df.drop(columns=[self._target])
        y = df[self._target].astype(int)
        return X, y

    def criar_preprocessador(self) -> ColumnTransformer:
        """
        Cria o ColumnTransformer:
        - categoricas: one-hot
        - booleanas: convertidas para 0/1
        - numericas: passam direto
        """
        return ColumnTransformer(
            transformers=[
                (
                    "categoricas",
                    OneHotEncoder(handle_unknown="ignore"),
                    self._colunas_categoricas,
                ),
                (
                    "booleanas",
                    FunctionTransformer(
                        converter_para_int,
                        feature_names_out="one-to-one",
                    ),
                    self._colunas_booleanas,
                ),
            ],
            remainder="passthrough",
        )
