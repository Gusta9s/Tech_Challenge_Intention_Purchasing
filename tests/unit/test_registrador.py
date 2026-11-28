"""Testes do registro no MLflow."""

import logging
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tech_challenge_intention_purchasing.metrics import graficos
from tech_challenge_intention_purchasing.model.registrador import (
    Dataset,
    MetadadosVersao,
    ModeloParaRegistro,
    RegistradorMlflow,
)


@pytest.fixture
def registrador(tmp_path: Path) -> RegistradorMlflow:
    """Cria um registrador com MLflow local e artefatos em pasta temporaria."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artefatos = (tmp_path / "artefatos").as_uri()
    MlflowClient(uri).create_experiment("exp", artifact_location=artefatos)
    return RegistradorMlflow(uri, "exp", "modelo-teste", "descricao do modelo")


@pytest.fixture
def dados() -> pd.DataFrame:
    """Cria um dataset minimo com a coluna alvo."""
    return pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "Revenue": [0, 1, 0, 1]})


def _registrar_tudo(
    registrador: RegistradorMlflow, dados: pd.DataFrame
) -> str:
    """Grava na run aberta parametros, metricas, artefatos e o modelo."""
    registrador.registrar_parametros({"algoritmo": "dummy", "limiar": 0.4})
    registrador.registrar_metricas({"treino_recall": 0.5})
    registrador.registrar_serie("treino_loss_iteracao", [0.9, 0.7, 0.6])
    registrador.registrar_dataset(
        Dataset(dados, "dados", "dados.csv", "Revenue"), "treino"
    )
    figura = graficos.figura_curva_loss([1.0, 0.5], [1.0, 0.6])
    registrador.registrar_figura(figura, "curva_loss")
    registrador.registrar_texto("relatorio", "relatorio.txt")
    registrador.registrar_json({"k": 1}, "configuracao.json")
    registrador.nomear_run("dummy_n1_d1_v1")
    registrador.definir_tags({"sha256_modelo": "abc"})
    return registrador.registrar_modelo(
        _modelo(dados), MetadadosVersao("descricao da versao", {"k": "v"})
    )


def _modelo(dados: pd.DataFrame) -> ModeloParaRegistro:
    """Treina um pipeline minimo e o prepara para o registro."""
    features = dados[["a"]]
    pipeline = Pipeline(
        [("pre", StandardScaler()), ("modelo", DummyClassifier())]
    )
    pipeline.fit(features, dados["Revenue"])
    return ModeloParaRegistro(pipeline, features, ["scikit-learn"])


def test_run_guarda_parametros_metricas_tags_e_artefatos(
    registrador: RegistradorMlflow, dados: pd.DataFrame
) -> None:
    """Uma run completa registra tudo o que o tracking deve conter."""
    with registrador.iniciar_run({"autor": "teste"}):
        _registrar_tudo(registrador, dados)
        run_id = mlflow.active_run().info.run_id

    cliente = MlflowClient()
    run = cliente.get_run(run_id)
    artefatos = {a.path for a in cliente.list_artifacts(run_id)}
    assert run.data.params == {"algoritmo": "dummy", "limiar": "0.4"}
    assert run.data.metrics["treino_recall"] == 0.5
    assert run.data.tags["mlflow.runName"] == "dummy_n1_d1_v1"
    assert run.inputs.dataset_inputs[0].dataset.name == "dados"
    assert {"logs", "graficos", "relatorio.txt"} <= artefatos


def test_serie_de_metricas_guarda_um_ponto_por_passo(
    registrador: RegistradorMlflow,
) -> None:
    """Cada valor da serie vira um ponto com o seu passo."""
    with registrador.iniciar_run({}):
        registrador.registrar_serie("loss", [0.9, 0.7, 0.6])
        run_id = mlflow.active_run().info.run_id

    historico = MlflowClient().get_metric_history(run_id, "loss")
    assert [m.step for m in historico] == [1, 2, 3]


def test_versao_do_modelo_recebe_descricao_e_tags(
    registrador: RegistradorMlflow, dados: pd.DataFrame
) -> None:
    """A versao registrada guarda a descricao do modelo, da versao e tags."""
    with registrador.iniciar_run({}):
        versao = _registrar_tudo(registrador, dados)

    cliente = MlflowClient()
    registrada = cliente.get_model_version("modelo-teste", versao)
    modelo = cliente.get_registered_model("modelo-teste")
    assert registrada.description == "descricao da versao"
    assert registrada.tags["k"] == "v"
    assert modelo.description == "descricao do modelo"


def test_log_de_treino_vai_para_artefato_mesmo_com_falha(
    registrador: RegistradorMlflow,
) -> None:
    """Se o treino falha, o log ate a falha continua anexado a run."""
    with pytest.raises(RuntimeError):
        with registrador.iniciar_run({}):
            run_id = mlflow.active_run().info.run_id
            logging.getLogger("teste").warning("antes da falha")
            raise RuntimeError("falhou")

    cliente = MlflowClient()
    caminho = cliente.download_artifacts(run_id, "logs/treino.log")
    with open(caminho, encoding="utf-8") as arquivo:
        assert "antes da falha" in arquivo.read()
    assert cliente.get_run(run_id).info.status == "FAILED"
