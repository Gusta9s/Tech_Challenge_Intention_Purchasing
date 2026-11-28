"""Testes da Config."""

from dataclasses import replace

import pytest

from tech_challenge_intention_purchasing.config import Config


def test_tags_customizadas_viram_dicionario(config: Config) -> None:
    """Cada item chave=valor de MLFLOW_TAGS vira uma tag."""
    assert config.tags_customizadas == {"projeto": "teste", "fase": "2"}


def test_tag_sem_valor_e_invalida(config: Config) -> None:
    """Um item fora do formato chave=valor falha com mensagem clara."""
    with pytest.raises(ValueError, match="chave=valor"):
        _ = replace(config, mlflow_tags=("sem_igual",)).tags_customizadas
