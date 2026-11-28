"""Testes das estrategias de algoritmo."""

from dataclasses import replace

import pytest
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.model.algoritmos import (
    criar_estrategia,
)


@pytest.mark.parametrize(
    ("algoritmo", "classe"),
    [
        ("random_forest", RandomForestClassifier),
        ("gradient_boosting", GradientBoostingClassifier),
        ("ada_boost", AdaBoostClassifier),
    ],
)
def test_estrategia_cria_o_algoritmo_escolhido(
    config: Config, algoritmo: str, classe: type
) -> None:
    """Cada nome do ambiente gera o estimador correspondente."""
    estimador = criar_estrategia(replace(config, algoritmo=algoritmo)).criar()

    assert isinstance(estimador, classe)
    assert estimador.random_state == config.random_seed


def test_random_forest_usa_hiperparametros_da_config(config: Config) -> None:
    """A Random Forest continua configurada pelas variaveis de ambiente."""
    estimador = criar_estrategia(config).criar()

    assert estimador.n_estimators == 5
    assert estimador.max_depth == 3
    assert estimador.class_weight == "balanced"


def test_algoritmo_invalido_levanta_erro(config: Config) -> None:
    """Nome desconhecido levanta ValueError listando as opcoes."""
    with pytest.raises(ValueError, match="random_forest"):
        criar_estrategia(replace(config, algoritmo="xgboost"))


def test_boosting_usa_hiperparametros_da_config(config: Config) -> None:
    """Gradient Boosting e AdaBoost leem seus hiperparametros da Config."""
    gb = criar_estrategia(replace(config, algoritmo="gradient_boosting"))
    ada = criar_estrategia(replace(config, algoritmo="ada_boost")).criar()

    assert gb.criar().n_estimators == 7
    assert gb.criar().subsample == 0.8
    assert ada.n_estimators == 9
    assert ada.estimator.max_depth == 2


@pytest.mark.parametrize(
    ("algoritmo", "nome"),
    [
        ("random_forest", "rf_n5_d3"),
        ("gradient_boosting", "gb_n7_d2"),
        ("ada_boost", "ada_n9_d2"),
    ],
)
def test_nome_descritivo_identifica_algoritmo_e_hiperparametros(
    config: Config, algoritmo: str, nome: str
) -> None:
    """O nome curto da run traz a sigla, os estimadores e a profundidade."""
    estrategia = criar_estrategia(replace(config, algoritmo=algoritmo))

    assert estrategia.nome_descritivo() == nome
