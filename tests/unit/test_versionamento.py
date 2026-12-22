"""Testes do versionamento de arquivos."""

import os

import pytest

from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)


@pytest.fixture
def versionador(tmp_path: pytest.TempPathFactory) -> VersionadorArquivo:
    """Cria um versionador apontando para um diretorio temporario."""
    return VersionadorArquivo(str(tmp_path), "random_forest.joblib")


def test_primeira_versao_e_1(versionador: VersionadorArquivo) -> None:
    """Sem modelos salvos, a proxima versao e a 1."""
    caminho = versionador.reservar_proxima_versao()

    assert os.path.basename(caminho) == "random_forest_v1.joblib"


def test_versoes_nao_sobrescrevem_e_incrementam(
    versionador: VersionadorArquivo,
) -> None:
    """Cada reserva cria um arquivo novo com a versao seguinte."""
    caminhos = [versionador.reservar_proxima_versao() for _ in range(3)]

    assert [versionador.versao_de(c) for c in caminhos] == [1, 2, 3]
    assert all(os.path.exists(c) for c in caminhos)


def test_caminho_mais_recente_usa_a_maior_versao(
    versionador: VersionadorArquivo,
) -> None:
    """A versao 10 e mais recente que a 9 (comparacao numerica)."""
    for versao in (2, 9, 10):
        caminho = os.path.join(
            os.path.dirname(versionador.reservar_proxima_versao()),
            f"random_forest_v{versao}.joblib",
        )
        open(caminho, "wb").close()

    recente = versionador.caminho_mais_recente()

    assert recente is not None
    assert versionador.versao_de(recente) == 10


def test_sem_modelos_nao_ha_versao_recente(
    versionador: VersionadorArquivo,
) -> None:
    """Diretorio vazio nao tem versao mais recente."""
    assert versionador.caminho_mais_recente() is None


def test_versao_de_rejeita_nome_fora_do_padrao(
    versionador: VersionadorArquivo,
) -> None:
    """Arquivos sem sufixo de versao levantam ValueError."""
    with pytest.raises(ValueError):
        versionador.versao_de("models/random_forest.joblib")


def test_separador_customizado_gera_nome_com_hifen(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """Com separador "-v", os modelos seguem <modelo>-v<N>.joblib."""
    versionador = VersionadorArquivo(
        str(tmp_path), "modelo.joblib", separador="-v"
    )
    open(tmp_path / "modelo-v7.joblib", "wb").close()

    caminho = versionador.reservar_proxima_versao()

    assert os.path.basename(caminho) == "modelo-v8.joblib"
