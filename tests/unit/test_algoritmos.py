"""Testes das estrategias de algoritmo."""

from dataclasses import replace

import pytest
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.extract_data.divisao import Amostra
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
)
from tech_challenge_intention_purchasing.model.algoritmos import (
    criar_estrategia,
)
from tech_challenge_intention_purchasing.model.trainer import Treinador
from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)


@pytest.mark.parametrize(
    ("algoritmo", "classe"),
    [
        ("random_forest", RandomForestClassifier),
        ("gradient_boosting", GradientBoostingClassifier),
        ("ada_boost", AdaBoostClassifier),
        ("logistic_regression", LogisticRegression),
        ("mlp", MLPClassifier),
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


def test_regressao_logistica_e_mlp_usam_hiperparametros_da_config(
    config: Config,
) -> None:
    """LR e MLP leem seus hiperparametros da Config."""
    lr = criar_estrategia(replace(config, algoritmo="logistic_regression"))
    mlp = criar_estrategia(replace(config, algoritmo="mlp"))

    assert lr.criar().C == 0.5
    assert lr.criar().class_weight == "balanced"
    assert lr.nome_descritivo() == "lr_c0.5_balanced"
    assert mlp.criar().hidden_layer_sizes == (8, 4)
    assert mlp.criar().activation == "tanh"
    assert mlp.nome_descritivo() == "mlp_h8-4_a0.01_w3.0"


def test_class_weight_none_vira_sem_balanceamento(config: Config) -> None:
    """O texto 'none' da env vira None no estimador."""
    sem_peso = replace(
        config, algoritmo="logistic_regression", lr_class_weight="none"
    )

    assert criar_estrategia(sem_peso).criar().class_weight is None


def _amostra() -> Amostra:
    """Amostra pequena e separavel para treinar os pipelines."""
    features = pd.DataFrame(
        {
            "Month": ["Feb", "Mar"] * 20,
            "Weekend": [True, False] * 20,
            "PageValues": [float(i) for i in range(40)],
            "Duration": [float(i % 7) for i in range(40)],
        }
    )
    return Amostra(features, pd.Series([0] * 20 + [1] * 20))


@pytest.mark.parametrize(
    ("algoritmo", "padroniza"),
    [("random_forest", False), ("logistic_regression", True), ("mlp", True)],
)
def test_pipeline_padroniza_so_quando_o_algoritmo_precisa(
    config: Config, algoritmo: str, padroniza: bool
) -> None:
    """Arvores nao usam escala; LR e MLP ganham uma etapa de padronizacao."""
    estrategia = criar_estrategia(replace(config, algoritmo=algoritmo))
    preprocessador = Preprocessador("Revenue", ("Month",), ("Weekend",))
    amostra = _amostra()

    pipeline = Treinador(preprocessador, estrategia).treinar(amostra)

    assert isinstance(pipeline, Pipeline)
    assert ("padronizacao" in pipeline.named_steps) is padroniza
    importancia = AvaliadorModelo.importancia_features(pipeline)
    assert len(importancia) == len(pipeline[0].get_feature_names_out())
    assert (importancia >= 0).all()


@pytest.mark.parametrize(
    ("peso", "esperado"),
    [("none", None), ("3.0", [1.0, 3.0, 1.0, 3.0])],
)
def test_mlp_converte_class_weight_em_peso_por_amostra(
    config: Config, peso: str, esperado: list | None
) -> None:
    """A MLP nao tem class_weight: o peso vira sample_weight no fit."""
    estrategia = criar_estrategia(
        replace(config, algoritmo="mlp", mlp_class_weight=peso)
    )
    alvo = pd.Series([0, 1, 0, 1])

    pesos = estrategia.pesos_amostra(alvo)

    assert (pesos is None) if esperado is None else list(pesos) == esperado
    assert not hasattr(estrategia.criar(), "class_weight")


def test_mlp_balanced_da_mais_peso_a_classe_minoritaria(
    config: Config,
) -> None:
    """O modo balanced pesa mais a classe rara."""
    estrategia = criar_estrategia(
        replace(config, algoritmo="mlp", mlp_class_weight="balanced")
    )

    pesos = estrategia.pesos_amostra(pd.Series([0, 0, 0, 1]))

    assert pesos[3] > pesos[0]
