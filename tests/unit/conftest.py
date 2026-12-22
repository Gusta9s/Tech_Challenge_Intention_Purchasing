"""Fixtures compartilhadas dos testes."""

import pytest

from tech_challenge_intention_purchasing.config import Config


def _campos_rf() -> dict:
    """Campos de semente, algoritmo e Random Forest."""
    return {
        "random_seed": 42,
        "algoritmo": "random_forest",
        "rf_n_estimators": 5,
        "rf_max_depth": 3,
        "rf_class_weight": "balanced",
    }


def _campos_boosting() -> dict:
    """Campos de Gradient Boosting e AdaBoost."""
    return {
        "gb_n_estimators": 7,
        "gb_learning_rate": 0.1,
        "gb_max_depth": 2,
        "gb_subsample": 0.8,
        "ada_n_estimators": 9,
        "ada_learning_rate": 0.5,
        "ada_max_depth": 2,
    }


def _campos_lr_mlp() -> dict:
    """Campos de Regressao Logistica e MLP."""
    return {
        "lr_c": 0.5,
        "lr_class_weight": "balanced",
        "lr_solver": "liblinear",
        "lr_max_iter": 200,
        "mlp_hidden_layers": "8,4",
        "mlp_activation": "tanh",
        "mlp_class_weight": "3.0",
        "mlp_alpha": 0.01,
        "mlp_learning_rate_init": 0.01,
        "mlp_max_iter": 50,
        "api_port": 8000,
    }


def _campos_treino() -> dict:
    """Campos de divisao, limiar e colunas."""
    return {
        "test_size": 0.2,
        "limiar": 0.4,
        "target": "Revenue",
        "colunas_categoricas": ("Month",),
        "colunas_booleanas": ("Weekend",),
    }


def _campos_arquivos() -> dict:
    """Campos de diretorios, arquivos e log."""
    return {
        "data_raw_dir": "data/raw",
        "raw_file_name": "dados.csv",
        "log_level": "INFO",
        "data_processed_dir": "data/processed",
        "processed_file_name": "processado.csv",
        "models_dir": "models",
        "metrics_file": "reports/metrics.json",
    }


def _campos_mlflow() -> dict:
    """Campos de MLflow, projeto e equipe."""
    return {
        "mlflow_hostname": "localhost",
        "mlflow_port": 5000,
        "mlflow_tracking_uri": "http://localhost:5000",
        "mlflow_experiment_name": "teste",
        "mlflow_registered_model_name": "teste",
        "project_version": "0.0.1",
        "environment": "teste",
        "team": ("Ana", "Bia"),
        "mlflow_tags": ("projeto=teste", "fase=2"),
    }


def _campos_registro() -> dict:
    """Campos do Model Registry e dos metadados."""
    return {
        "registry_author": "10001",
        "min_accuracy_staging": 0.6,
        "min_accuracy_production": 0.7,
        "model_description": "modelo de teste",
        "model_use_cases": "casos de uso",
        "model_limitations": "limitacoes",
        "model_infra_requirements": "infra",
    }


@pytest.fixture
def config() -> Config:
    """Cria uma Config minima para os testes."""
    campos = {}
    for grupo in (
        _campos_rf,
        _campos_boosting,
        _campos_lr_mlp,
        _campos_treino,
        _campos_arquivos,
        _campos_mlflow,
        _campos_registro,
    ):
        campos |= grupo()
    return Config(**campos)
