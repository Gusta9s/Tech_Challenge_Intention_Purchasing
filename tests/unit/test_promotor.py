"""Testes da promocao entre estagios."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from tech_challenge_intention_purchasing.model.promotor import PromotorModelo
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


def _promotor(
    registro: RegistroModelos, acuracias: dict[str, float] | None = None
) -> PromotorModelo:
    """Cria o promotor com minimos 0.60 e 0.70 e as acuracias informadas."""
    reavaliar = (acuracias or {}).get
    return PromotorModelo(registro, "10001", 0.6, 0.7, reavaliar)


def _nova_versao() -> str:
    """Registra uma versao nova do modelo e devolve o seu numero."""
    modelo = DummyClassifier().fit([[0], [1]], [0, 1])
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            modelo, name="modelo", registered_model_name=NOME
        )
    return str(info.registered_model_version)


def test_modelo_acima_de_60_vai_para_staging(
    registro: RegistroModelos,
) -> None:
    """Acuracia maior que 0.60 autoriza staging, com autor e historico."""
    promotor = _promotor(registro)
    promotor.executar(_nova_versao(), 0.9)
    versao = _nova_versao()

    estagio = promotor.executar(versao, 0.65)
    tags = registro.tags(versao)

    assert estagio == "staging"
    assert registro.versao_do_alias("staging") == versao
    assert tags["autor_transicao"] == "10001"
    assert "Aprovada para staging" in tags["anotacao_staging"]
    assert "sem_estagio -> staging" in tags["historico_transicoes"]


def test_modelo_no_limite_e_rejeitado(registro: RegistroModelos) -> None:
    """O criterio e estritamente maior: 0.60 exato e rejeitado."""
    versao = _nova_versao()

    assert _promotor(registro).executar(versao, 0.6) == "rejeitado"
    assert registro.versao_do_alias("staging") is None


def test_primeiro_modelo_usa_a_si_mesmo_como_referencia(
    registro: RegistroModelos,
) -> None:
    """Sem staging nem production, o modelo atual passa pelos dois passos."""
    versao = _nova_versao()

    assert _promotor(registro).executar(versao, 0.9) == "production"
    assert registro.versao_do_alias("production") == versao
    assert registro.versao_do_alias("staging") is None


def test_staging_melhor_vira_production_e_arquiva_a_antiga(
    registro: RegistroModelos,
) -> None:
    """Na rodada seguinte o staging melhor vira production."""
    v1, v2, v3 = _nova_versao(), _nova_versao(), _nova_versao()
    promotor = _promotor(registro, {v1: 0.8, v2: 0.85})
    promotor.executar(v1, 0.8)
    promotor.executar(v2, 0.85)

    promotor.executar(v3, 0.9)

    assert registro.versao_do_alias("production") == v2
    assert registro.versao_do_alias("staging") == v3
    assert registro.estagio(v1) == "archived"
    assert len(registro.tags(v1)["historico_transicoes"].splitlines()) == 3


def test_staging_anterior_abaixo_de_70_e_rejeitado(
    registro: RegistroModelos,
) -> None:
    """Se a revalidacao nao passa de 0.70, o anterior e rejeitado."""
    v1, v2, v3 = _nova_versao(), _nova_versao(), _nova_versao()
    promotor = _promotor(registro, {v2: 0.65})
    promotor.executar(v1, 0.9)
    promotor.executar(v2, 0.65)

    promotor.executar(v3, 0.75)

    assert registro.estagio(v2) == "rejeitado"
    assert registro.versao_do_alias("staging") == v3
    assert registro.versao_do_alias("production") == v1


def test_novo_nao_vai_a_staging_se_o_da_ultima_execucao_for_melhor(
    registro: RegistroModelos,
) -> None:
    """Staging de acuracia maior ou igual e mantido; o novo so e registrado."""
    v1, v2, v3 = _nova_versao(), _nova_versao(), _nova_versao()
    promotor = _promotor(registro, {v1: 0.9, v2: 0.8})
    promotor.executar(v1, 0.9)
    promotor.executar(v2, 0.8)

    estagio = promotor.executar(v3, 0.8)

    assert estagio == "rejeitado"
    assert "maior ou igual" in registro.tags(v3)["anotacao_rejeitado"]
    assert "Nao promovida a staging" in registro.anotacao(v3)


def test_staging_nao_sobe_se_production_for_melhor_ou_igual(
    registro: RegistroModelos,
) -> None:
    """O staging que nao supera o production e arquivado, sem promocao."""
    v1, v2, v3 = _nova_versao(), _nova_versao(), _nova_versao()
    promotor = _promotor(registro, {v1: 0.9, v2: 0.8})
    promotor.executar(v1, 0.9)
    promotor.executar(v2, 0.8)

    promotor.executar(v3, 0.95)

    assert registro.estagio(v2) == "archived"
    assert registro.versao_do_alias("production") == v1
    assert registro.versao_do_alias("staging") == v3


def test_aprovacao_grava_aprovador_e_data(registro: RegistroModelos) -> None:
    """Quem chega a staging ou production recebe aprovador e data."""
    versao = _nova_versao()

    _promotor(registro).executar(versao, 0.9)
    tags = registro.tags(versao)

    assert tags["aprovado_por"] == "10001"
    assert tags["aprovado_em"]
