"""Testes do Preditor."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from tech_challenge_intention_purchasing.model.predictor import Preditor
from tech_challenge_intention_purchasing.model.promotor import (
    Candidato,
    PromotorModelo,
)
from tech_challenge_intention_purchasing.model.registro import RegistroModelos

NOME = "modelo-teste"


@pytest.fixture
def uri(tmp_path: Path) -> str:
    """Cria um Model Registry local e temporario."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    artefatos = (tmp_path / "art").as_uri()
    experimento = MlflowClient(uri).create_experiment("exp", artefatos)
    mlflow.set_experiment(experiment_id=experimento)
    return uri


@pytest.fixture
def registro(uri: str) -> RegistroModelos:
    """Cria o acesso ao Model Registry de teste."""
    return RegistroModelos(uri, NOME)


@pytest.fixture
def promotor(registro: RegistroModelos) -> PromotorModelo:
    """Cria um promotor com minimos de 0.60 (staging) e 0.70 (production)."""
    return PromotorModelo(registro, "10001", 0.6, 0.7, registro.acuracia)


def _em_staging(
    registro: RegistroModelos, promotor: PromotorModelo, acuracia: float
) -> str:
    """Registra um classificador com a acuracia dada e o leva a staging."""
    modelo = DummyClassifier(strategy="prior").fit([[0]] * 10, [1] * 9 + [0])
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            modelo, name="modelo", registered_model_name=NOME
        )
    versao = str(info.registered_model_version)
    registro.gravar_tags(versao, {"metrica.teste_accuracy": str(acuracia)})
    promotor.avancar_estagio(Candidato(versao, acuracia))
    return versao


def test_preditor_usa_staging_e_promove_a_production(
    uri: str, registro: RegistroModelos, promotor: PromotorModelo
) -> None:
    """Prediz com o staging e, se atende o criterio, ele vai a production."""
    versao = _em_staging(registro, promotor, 0.9)

    preditor = Preditor(uri, promotor, limiar=0.5)
    previsao = preditor.prever(pd.DataFrame({"x": [0, 1]}))

    assert preditor.uri_modelo == f"models:/{NOME}/{versao}"
    assert previsao["vai_comprar"].tolist() == [1, 1]
    assert registro.versao_do_alias("production") == versao
    assert registro.versao_do_alias("staging") is None


def test_staging_abaixo_de_70_nao_vai_a_production(
    uri: str, registro: RegistroModelos, promotor: PromotorModelo
) -> None:
    """Com acuracia registrada de 0.65, o staging e rejeitado."""
    versao = _em_staging(registro, promotor, 0.65)

    Preditor(uri, promotor, limiar=0.5).prever(pd.DataFrame({"x": [0]}))

    assert registro.versao_do_alias("production") is None
    assert registro.estagio(versao) == "rejeitado"


def test_preditor_sem_modelo_em_staging_levanta_erro(
    uri: str, promotor: PromotorModelo
) -> None:
    """Sem modelo em staging, o Preditor levanta FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        Preditor(uri, promotor, limiar=0.5)
