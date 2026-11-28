"""Testes de rastreabilidade."""

import random
from pathlib import Path

import numpy as np
import pytest

from tech_challenge_intention_purchasing.model import rastreabilidade


def test_sha256_do_arquivo_e_deterministico(tmp_path: Path) -> None:
    """O mesmo conteudo gera o mesmo hash; conteudos diferentes, nao."""
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x")
    b.write_text("y")
    hash_a = rastreabilidade.calcular_sha256(str(a))

    assert hash_a == rastreabilidade.calcular_sha256(str(a))
    assert hash_a != rastreabilidade.calcular_sha256(str(b))


def test_hash_valores_ignora_ruido_de_ponto_flutuante() -> None:
    """Diferencas abaixo da precisao arredondada nao mudam o hash."""
    base = np.array([0.1, 0.2, 0.3])
    hash_base = rastreabilidade.hash_valores(base)

    assert hash_base == rastreabilidade.hash_valores(base + 1e-15)
    assert hash_base != rastreabilidade.hash_valores(base + 1e-3)


def test_commit_vem_da_variavel_de_ambiente(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dentro do Docker, o commit vem de GIT_COMMIT."""
    monkeypatch.setenv("GIT_COMMIT", "abc123")

    assert rastreabilidade.hash_commit_git() == "abc123"


def _sem_git(*_: object, **__: object) -> None:
    """Simula um sistema sem o executavel git."""
    raise FileNotFoundError


def test_commit_desconhecido_sem_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sem GIT_COMMIT e sem git, devolve o valor padrao."""
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    monkeypatch.setattr(rastreabilidade.subprocess, "run", _sem_git)

    assert rastreabilidade.hash_commit_git() == "desconhecido"


def test_versoes_ambiente_traz_bibliotecas_e_variaveis() -> None:
    """O ambiente registra Python, bibliotecas e variaveis de hash/threads."""
    ambiente = rastreabilidade.versoes_ambiente()

    for chave in ("python", "scikit-learn", "pandas", "PYTHONHASHSEED"):
        assert chave in ambiente


@pytest.mark.parametrize("semente", [0, 42])
def test_fixar_semente_repete_sequencias(semente: int) -> None:
    """Com a mesma semente, random e numpy repetem os mesmos valores."""
    rastreabilidade.fixar_semente(semente)
    primeira = (random.random(), np.random.rand())
    rastreabilidade.fixar_semente(semente)

    assert (random.random(), np.random.rand()) == primeira


def test_cronometro_mede_o_bloco() -> None:
    """O cronometro guarda a duracao do bloco em segundos."""
    with rastreabilidade.Cronometro() as cronometro:
        sum(range(1000))

    assert cronometro.segundos > 0


def test_recursos_computacionais_informam_cpus_e_memoria() -> None:
    """Os recursos trazem o numero de CPUs e o limite de memoria."""
    recursos = rastreabilidade.recursos_computacionais()

    assert float(recursos["cpus"]) > 0
    assert "memoria_limite_mb" in recursos


def test_serializar_modelo_mede_tamanho_e_hash() -> None:
    """O modelo serializado traz hash SHA-256 e tamanho positivo."""
    serializado = rastreabilidade.serializar_modelo({"a": 1})

    assert len(serializado.sha256) == 64
    assert serializado.tamanho_mb > 0
