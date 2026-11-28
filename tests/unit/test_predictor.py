import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from tech_challenge_intention_purchasing.model.predictor import Preditor
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)


def _salvar_modelo(caminho: str, compradores: int) -> None:
    """Salva um classificador cuja probabilidade e a taxa de compradores."""
    modelo = DummyClassifier(strategy="prior")
    alvo = [1] * compradores + [0] * (10 - compradores)
    modelo.fit([[0]] * 10, alvo)
    joblib.dump(modelo, caminho)


def test_preditor_carrega_apenas_a_versao_mais_recente(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """Com varias versoes salvas, a mais recente e a usada."""
    versionador = VersionadorArquivo(str(tmp_path), "random_forest.joblib")
    antigo = versionador.reservar_proxima_versao()
    recente = versionador.reservar_proxima_versao()
    _salvar_modelo(antigo, 1)
    _salvar_modelo(recente, 9)

    preditor = Preditor(versionador, limiar=0.5)
    previsao = preditor.prever(pd.DataFrame({"x": [0, 1]}))

    assert preditor.caminho_modelo == recente
    assert previsao["vai_comprar"].tolist() == [1, 1]


def test_preditor_sem_modelo_levanta_erro(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """Sem nenhuma versao salva, o Preditor levanta FileNotFoundError."""
    versionador = VersionadorArquivo(str(tmp_path), "random_forest.joblib")

    with pytest.raises(FileNotFoundError):
        Preditor(versionador, limiar=0.5)
