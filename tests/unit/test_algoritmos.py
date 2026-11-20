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


@pytest.fixture
def config() -> Config:
    """Cria uma Config minima para escolher o algoritmo."""
    return Config(
        random_seed=42,
        models_dir="models",
        model_file_extension="joblib",
        algoritmo="random_forest",
        rf_n_estimators=5,
        rf_max_depth=3,
        rf_class_weight="balanced",
        gb_n_estimators=7,
        gb_learning_rate=0.1,
        gb_max_depth=2,
        gb_subsample=0.8,
        ada_n_estimators=9,
        ada_learning_rate=0.5,
        ada_max_depth=2,
        test_size=0.2,
        limiar=0.4,
        target="Revenue",
        colunas_categoricas=("Month",),
        colunas_booleanas=("Weekend",),
        data_raw_dir="data/raw",
        raw_file_name="dados.csv",
        log_level="INFO",
        mlflow_tracking_uri="http://localhost:5000",
        mlflow_experiment_name="teste",
        mlflow_registered_model_name="teste",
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
