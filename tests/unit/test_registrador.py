import logging

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tech_challenge_intention_purchasing.metrics import graficos
from tech_challenge_intention_purchasing.model.registrador import (
    RegistradorMlflow,
)


@pytest.fixture
def registrador(tmp_path) -> RegistradorMlflow:
    """Cria um registrador apontando para um MLflow local temporario."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    # Sem isto, os artefatos iriam para ./mlruns, dentro do projeto
    MlflowClient(uri).create_experiment(
        "experimento-teste",
        artifact_location=(tmp_path / "artefatos").as_uri(),
    )
    return RegistradorMlflow(uri, "experimento-teste", "modelo-teste")


def test_run_guarda_parametros_metricas_tags_artefatos_e_modelo(
    registrador: RegistradorMlflow,
) -> None:
    """Uma run completa registra tudo o que o tracking deve conter."""
    dados = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "Revenue": [0, 1, 0, 1]})
    features = dados[["a"]]
    pipeline = Pipeline(
        [
            ("preprocessador", StandardScaler()),
            ("modelo", DummyClassifier(strategy="prior")),
        ]
    ).fit(features, dados["Revenue"])

    with registrador.iniciar_run({"autor": "teste"}):
        logging.getLogger("teste").warning("mensagem do treino")
        registrador.registrar_parametros({"algoritmo": "dummy", "limiar": 0.4})
        registrador.registrar_metricas({"treino_recall": 0.5})
        registrador.registrar_serie("treino_loss_iteracao", [0.9, 0.7, 0.6])
        registrador.registrar_dataset(
            dados, "dados", "dados.csv", "treino", "Revenue"
        )
        registrador.registrar_figura(
            graficos.figura_curva_loss([1.0, 0.5], [1.0, 0.6]), "curva_loss"
        )
        registrador.registrar_texto("relatorio", "relatorio.txt")
        registrador.registrar_json({"k": 1}, "configuracao.json")
        registrador.nomear_run("dummy_n1_d1_v1")
        registrador.definir_tags({"sha256_volume": "abc"})
        versao = registrador.registrar_modelo(pipeline, features, 1, "staging")
        run_id = mlflow.active_run().info.run_id

    cliente = MlflowClient()
    run = cliente.get_run(run_id)
    artefatos = {a.path for a in cliente.list_artifacts(run_id)}
    graficos_run = {a.path for a in cliente.list_artifacts(run_id, "graficos")}
    historico = cliente.get_metric_history(run_id, "treino_loss_iteracao")

    assert run.data.params == {"algoritmo": "dummy", "limiar": "0.4"}
    assert run.data.metrics["treino_recall"] == 0.5
    assert [m.step for m in historico] == [1, 2, 3]
    assert run.data.tags["autor"] == "teste"
    assert run.data.tags["sha256_volume"] == "abc"
    assert run.data.tags["mlflow.runName"] == "dummy_n1_d1_v1"
    assert run.inputs.dataset_inputs[0].dataset.name == "dados"
    assert {"logs", "graficos", "relatorio.txt", "configuracao.json"} <= (
        artefatos
    )
    assert "graficos/curva_loss.png" in graficos_run
    assert versao == "1"
    modelo = cliente.get_model_version_by_alias("modelo-teste", "staging")
    assert str(modelo.version) == "1"
    assert modelo.tags["estagio"] == "staging"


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
