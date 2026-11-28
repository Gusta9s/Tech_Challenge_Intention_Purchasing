import pytest

from tech_challenge_intention_purchasing.config import Config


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
        data_processed_dir="data/processed",
        processed_file_name="processado.csv",
        metrics_file="reports/metrics.json",
        mlflow_tracking_uri="http://localhost:5000",
        mlflow_experiment_name="teste",
        mlflow_registered_model_name="teste",
        project_version="0.0.1",
        environment="teste",
        team=("Ana", "Bia"),
        model_stage="staging",
        mlflow_tags=("projeto=teste", "fase=2"),
    )
