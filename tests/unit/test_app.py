"""Testes do orquestrador principal (PipelineTreinamento e main)."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from tech_challenge_intention_purchasing import app
from tech_challenge_intention_purchasing.app import PipelineTreinamento
from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.model.registro import (
    ARCHIVED,
    PRODUCTION,
    REJEITADO,
    STAGING,
    RegistroModelos,
)

LINHAS = 200


def _dados_sinteticos() -> pd.DataFrame:
    """Gera sessoes em que PageValues > 0 indica compra (sinal claro)."""
    gerador = np.random.default_rng(0)
    compra = gerador.random(LINHAS) < 0.3
    return pd.DataFrame(
        {
            "PageValues": np.where(compra, gerador.uniform(5, 50, LINHAS), 0),
            "ExitRates": gerador.uniform(0, 0.2, LINHAS),
            "Month": gerador.choice(["Feb", "May", "Nov"], LINHAS),
            "Weekend": gerador.random(LINHAS) < 0.25,
            "Revenue": compra,
        }
    )


@pytest.fixture
def config_app(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Config:
    """Config com CSV bruto e MLflow locais em uma pasta temporaria."""
    monkeypatch.chdir(tmp_path)
    Path(config.data_raw_dir).mkdir(parents=True)
    _dados_sinteticos().to_csv(config.raw_file_path, index=False)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    MlflowClient(uri).create_experiment(
        config.mlflow_experiment, (tmp_path / "art").as_uri()
    )
    return replace(config, mlflow_tracking_uri=uri)


def _registro(config: Config) -> RegistroModelos:
    """Abre o Model Registry usado pelo pipeline."""
    return RegistroModelos(
        config.mlflow_tracking_uri, config.mlflow_registered_model_name
    )


def test_preparar_dados_grava_versoes_processadas(config_app: Config) -> None:
    """Cada execucao grava uma nova versao (_v1, _v2) com one-hot e alvo."""
    pipeline = PipelineTreinamento(config_app)

    pipeline.preparar_dados()
    pipeline.preparar_dados()

    pasta = Path(config_app.data_processed_dir)
    assert sorted(p.name for p in pasta.iterdir()) == [
        "processado_v1.csv",
        "processado_v2.csv",
    ]
    processado = pd.read_csv(pasta / "processado_v1.csv")
    assert len(processado) == LINHAS
    assert "Month" not in processado.columns
    assert processado.columns[-1] == config_app.target


def test_executar_devolve_e_salva_as_metricas(config_app: Config) -> None:
    """O fluxo completo devolve metricas de treino e teste e grava o JSON."""
    metricas = PipelineTreinamento(config_app).executar()

    assert {"treino_accuracy", "teste_accuracy", "teste_recall"} <= set(
        metricas
    )
    assert all(n.startswith(("treino_", "teste_")) for n in metricas)
    salvas = json.loads(Path(config_app.metrics_file).read_text("utf-8"))
    assert salvas == pytest.approx(metricas)
    assert metricas["teste_accuracy"] > config_app.min_accuracy_production


def test_treinar_salva_copia_local_do_modelo(config_app: Config) -> None:
    """O modelo vai para models/<modelo>-v1.joblib e consegue prever."""
    PipelineTreinamento(config_app).treinar()

    caminho = Path(config_app.models_dir) / "teste-v1.joblib"
    modelo = joblib.load(caminho)
    entrada = _dados_sinteticos().drop(columns=config_app.target).head(3)
    assert modelo.predict_proba(entrada).shape == (3, 2)


def test_primeiro_treino_vai_para_production(config_app: Config) -> None:
    """Sem modelos anteriores, a v1 passa por staging e chega a production."""
    PipelineTreinamento(config_app).treinar()

    registro = _registro(config_app)
    assert registro.versao_do_alias(PRODUCTION) == "1"
    assert registro.versao_do_alias(STAGING) is None
    assert registro.estagio("1") == PRODUCTION


def test_run_recebe_nome_e_tags_do_estagio(config_app: Config) -> None:
    """A run e nomeada com a versao e marcada com o estagio do modelo."""
    PipelineTreinamento(config_app).treinar()

    mlflow.set_tracking_uri(config_app.mlflow_tracking_uri)
    run = mlflow.search_runs(
        experiment_names=[config_app.mlflow_experiment], output_format="list"
    )[0]
    assert run.info.run_name == "rf_n5_d3_v1"
    assert run.data.tags["versao_modelo"] == "1"
    assert run.data.tags["estagio"] == PRODUCTION


def test_treinos_iguais_nao_substituem_production(config_app: Config) -> None:
    """
    Com a mesma acuracia, a v1 segue em production.

    2o treino: a v2 so chega a staging. 3o treino: a v3 empata com a v2
    (rejeitada) e a v2 empata com a v1 ao tentar production (archived).
    """
    pipeline = PipelineTreinamento(config_app)
    registro = _registro(config_app)
    pipeline.treinar()
    pipeline.treinar()
    assert registro.estagio("2") == STAGING

    pipeline.treinar()

    assert registro.versao_do_alias(PRODUCTION) == "1"
    assert registro.estagio("2") == ARCHIVED
    assert registro.estagio("3") == REJEITADO


def test_treinar_sem_csv_bruto_falha(config_app: Config) -> None:
    """Sem o CSV bruto o treino para com FileNotFoundError."""
    Path(config_app.raw_file_path).unlink()

    with pytest.raises(FileNotFoundError):
        PipelineTreinamento(config_app).treinar()


def test_algoritmo_invalido_falha_na_criacao(config_app: Config) -> None:
    """Um ALGORITMO desconhecido e recusado ao montar o pipeline."""
    with pytest.raises(ValueError, match="Algoritmo invalido"):
        PipelineTreinamento(replace(config_app, algoritmo="xgboost"))


class _PipelineFalso:
    """Substituto do PipelineTreinamento que so anota a etapa chamada."""

    chamadas: list[str] = []

    def __init__(self, config: Config) -> None:
        """Ignora a Config."""

    def preparar_dados(self) -> None:
        """Anota a etapa de dados."""
        self.chamadas.append("preparar_dados")

    def treinar(self) -> None:
        """Anota a etapa de treino."""
        self.chamadas.append("treinar")

    def executar(self) -> None:
        """Anota o fluxo completo."""
        self.chamadas.append("completo")


@pytest.mark.parametrize(
    ("argumentos", "esperado"),
    [
        ([], "completo"),
        (["completo"], "completo"),
        (["preparar_dados"], "preparar_dados"),
        (["treinar"], "treinar"),
    ],
)
def test_main_roda_a_etapa_pedida(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    argumentos: list[str],
    esperado: str,
) -> None:
    """O main le a etapa da linha de comando e chama o metodo certo."""
    _PipelineFalso.chamadas = []
    monkeypatch.setattr(sys, "argv", ["app", *argumentos])
    monkeypatch.setattr(app.Config, "from_env", lambda: config)
    monkeypatch.setattr(app, "PipelineTreinamento", _PipelineFalso)

    app.main()

    assert _PipelineFalso.chamadas == [esperado]


def test_main_recusa_etapa_invalida(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uma etapa fora de ETAPAS encerra com erro de argumento."""
    monkeypatch.setattr(sys, "argv", ["app", "deploy"])

    with pytest.raises(SystemExit):
        app.main()
