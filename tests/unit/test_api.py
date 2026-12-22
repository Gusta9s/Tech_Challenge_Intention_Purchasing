"""Testes da API REST (/health e /predict) e da sua inicializacao."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from tech_challenge_intention_purchasing.api import servidor
from tech_challenge_intention_purchasing.api.aplicacao import criar_app
from tech_challenge_intention_purchasing.api.servico import (
    MENSAGEM_SEM_PRODUCTION,
)
from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.model.registro import (
    PRODUCTION,
    RegistroModelos,
)

SESSAO = {
    "Administrative": 2,
    "Administrative_Duration": 40.5,
    "Informational": 0,
    "Informational_Duration": 0,
    "ProductRelated": 15,
    "ProductRelated_Duration": 600.0,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "PageValues": 12.5,
    "SpecialDay": 0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


@pytest.fixture
def config_api(config: Config, tmp_path: Path) -> Config:
    """Config apontando para um Model Registry local e temporario."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    artefatos = (tmp_path / "art").as_uri()
    experimento = MlflowClient(uri).create_experiment("exp", artefatos)
    mlflow.set_experiment(experiment_id=experimento)
    return replace(config, mlflow_tracking_uri=uri)


def _registrar(config: Config, compradores: int, em_production: bool) -> str:
    """Registra um classificador com 'compradores' de 10 positivos."""
    alvo = [1] * compradores + [0] * (10 - compradores)
    modelo = DummyClassifier(strategy="prior").fit([[0]] * 10, alvo)
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            modelo,
            name="modelo",
            registered_model_name=config.mlflow_registered_model_name,
        )
    versao = str(info.registered_model_version)
    if em_production:
        registro = RegistroModelos(
            config.mlflow_tracking_uri, config.mlflow_registered_model_name
        )
        registro.definir_alias(versao, PRODUCTION)
    return versao


def test_health_responde_ok(config_api: Config) -> None:
    """/health confirma que a API subiu, mesmo sem modelo em production."""
    with TestClient(criar_app(config_api)) as cliente:
        resposta = cliente.get("/health")

    assert resposta.status_code == 200
    assert resposta.json() == {"status": "ok"}


def test_predict_usa_o_modelo_em_production(config_api: Config) -> None:
    """/predict devolve predicao, probabilidade, inicio e versao."""
    versao = _registrar(config_api, compradores=9, em_production=True)

    with TestClient(criar_app(config_api)) as cliente:
        resposta = cliente.post("/predict", json=SESSAO)

    corpo = resposta.json()
    assert resposta.status_code == 200
    assert corpo["predicao"] == "Vai comprar"
    assert corpo["probabilidade"] == pytest.approx(0.9)
    assert corpo["versao_modelo"] == versao
    assert datetime.fromisoformat(corpo["timestamp_inicializacao"])


def test_predict_abaixo_do_limiar_nao_compra(config_api: Config) -> None:
    """Probabilidade abaixo do limiar vira 'Nao vai comprar'."""
    _registrar(config_api, compradores=1, em_production=True)

    with TestClient(criar_app(config_api)) as cliente:
        corpo = cliente.post("/predict", json=SESSAO).json()

    assert corpo["predicao"] == "Nao vai comprar"
    assert corpo["probabilidade"] == pytest.approx(0.1)


def test_predict_ignora_modelo_fora_de_production(
    config_api: Config,
) -> None:
    """Sem alias production a API sobe, mas /predict responde 503."""
    _registrar(config_api, compradores=9, em_production=False)

    with TestClient(criar_app(config_api)) as cliente:
        resposta = cliente.post("/predict", json=SESSAO)

    assert resposta.status_code == 503
    assert resposta.json()["detail"] == MENSAGEM_SEM_PRODUCTION


@pytest.mark.parametrize(
    ("campo", "valor"),
    [("Month", "Xyz"), ("BounceRates", 2), ("Region", -1), ("Weekend", "x")],
)
def test_predict_rejeita_payload_invalido(
    config_api: Config, campo: str, valor: object
) -> None:
    """Valores fora do contrato geram 422."""
    _registrar(config_api, compradores=9, em_production=True)

    with TestClient(criar_app(config_api)) as cliente:
        resposta = cliente.post("/predict", json={**SESSAO, campo: valor})

    assert resposta.status_code == 422


def test_inicializacao_roda_o_batch_antes_da_api(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Primeiro o dvc repro; depois so a API fica no ar."""
    eventos = []
    monkeypatch.setattr(servidor.Config, "from_env", lambda: config)
    monkeypatch.setattr(
        servidor.subprocess,
        "run",
        lambda comando, check: eventos.append(("batch", comando, check)),
    )
    monkeypatch.setattr(
        servidor.uvicorn,
        "run",
        lambda app, host, port: eventos.append(("api", host, port)),
    )

    servidor.main()

    assert eventos[0][0] == "batch"
    assert eventos[0][1][-2:] == ["dvc", "repro"]
    assert eventos[0][2] is True
    assert eventos[1] == ("api", servidor.TODAS_AS_INTERFACES, 8000)
