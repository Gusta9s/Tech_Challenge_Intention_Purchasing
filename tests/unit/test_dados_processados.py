"""Testes do dataset processado."""

import pandas as pd
import pytest

from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)


@pytest.fixture
def dados() -> pd.DataFrame:
    """Cria um dataset bruto pequeno com categorica, booleana e target."""
    return pd.DataFrame(
        {
            "PageValues": [0.0, 5.5, 1.2],
            "Month": ["Feb", "Nov", "Nov"],
            "Weekend": [True, False, True],
            "Revenue": [False, True, False],
        }
    )


def test_dataset_processado_fica_numerico_com_target(
    dados: pd.DataFrame,
) -> None:
    """O dataset final tem one-hot, booleanas 0/1 e o target no fim."""
    preprocessador = Preprocessador("Revenue", ("Month",), ("Weekend",))
    amostra = preprocessador.separar_features_target(dados)

    processado = preprocessador.gerar_dataset_processado(amostra)

    assert processado.columns[-1] == "Revenue"
    assert "categoricas__Month_Nov" in processado.columns
    assert processado["booleanas__Weekend"].tolist() == [1, 0, 1]
    assert processado["Revenue"].tolist() == [0, 1, 0]
    assert len(processado) == len(dados)
