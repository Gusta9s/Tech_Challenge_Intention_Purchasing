"""Configuracoes do projeto, lidas das variaveis de ambiente."""

import os
from dataclasses import dataclass, fields
from typing import Self, get_origin

from dotenv import load_dotenv

ValorConfig = int | float | str | tuple[str, ...]


def _converter(valor: str, tipo: type) -> ValorConfig:
    """
    Transforma o texto da variavel de ambiente para o tipo do campo.

    Parameters
    ----------
    valor : str
        Texto lido da variavel de ambiente.
    tipo : type
        Tipo do campo na Config (tuplas usam virgula como separador).

    Returns
    -------
    int or float or str or tuple of str
        Valor convertido para o tipo informado.
    """
    if get_origin(tipo) is tuple:
        return tuple(item.strip() for item in valor.split(",") if item.strip())
    return tipo(valor)


def _ler_variavel(nome: str, tipo: type) -> ValorConfig:
    """
    Le uma variavel obrigatoria do ambiente (OSError se nao definida).

    Parameters
    ----------
    nome : str
        Nome do campo; a variavel lida e o nome em maiusculas.
    tipo : type
        Tipo para o qual o valor sera convertido.

    Returns
    -------
    int or float or str or tuple of str
        Valor da variavel convertido para o tipo informado.
    """
    valor = os.getenv(nome.upper())
    if valor is None:
        raise OSError(f"Variavel de ambiente '{nome.upper()}' nao definida.")
    return _converter(valor, tipo)


@dataclass(frozen=True)
class Config:
    """
    Configuracoes do projeto, lidas do ambiente.

    Nenhum valor e fixo no codigo: cada campo e lido da variavel de ambiente
    de mesmo nome (em maiusculas), definida no .env (veja o .env.example).
    Listas usam virgula como separador.

    Attributes
    ----------
    random_seed : int
        Semente de aleatoriedade.
    algoritmo : str
        Algoritmo: random_forest, gradient_boosting, ada_boost,
        logistic_regression ou mlp.
    rf_n_estimators : int
        Numero de arvores da Random Forest.
    rf_max_depth : int
        Profundidade maxima das arvores da Random Forest.
    rf_class_weight : str
        Estrategia de balanceamento de classes da Random Forest.
    gb_n_estimators : int
        Numero de estagios do Gradient Boosting.
    gb_learning_rate : float
        Taxa de aprendizado do Gradient Boosting.
    gb_max_depth : int
        Profundidade maxima das arvores do Gradient Boosting.
    gb_subsample : float
        Fracao de amostras usada em cada estagio do Gradient Boosting.
    ada_n_estimators : int
        Numero de estimadores do AdaBoost.
    ada_learning_rate : float
        Taxa de aprendizado do AdaBoost.
    ada_max_depth : int
        Profundidade da arvore base do AdaBoost.
    lr_c : float
        Inverso da regularizacao da Regressao Logistica.
    lr_class_weight : str
        Balanceamento de classes da Regressao Logistica ("none" = sem).
    lr_solver : str
        Solver da Regressao Logistica.
    lr_max_iter : int
        Maximo de iteracoes da Regressao Logistica.
    mlp_hidden_layers : str
        Neuronios de cada camada oculta da MLP, separados por virgula.
    mlp_activation : str
        Funcao de ativacao da MLP.
    mlp_class_weight : str
        Peso da classe compradora na MLP: none, balanced ou um numero.
    mlp_alpha : float
        Regularizacao L2 da MLP.
    mlp_learning_rate_init : float
        Taxa de aprendizado inicial da MLP.
    mlp_max_iter : int
        Maximo de epocas da MLP.
    api_port : int
        Porta da API.
    test_size : float
        Proporcao do conjunto de teste.
    limiar : float
        Limiar de decisao para classificar como comprador.
    target : str
        Nome da coluna alvo.
    colunas_categoricas : tuple of str
        Colunas categoricas.
    colunas_booleanas : tuple of str
        Colunas booleanas.
    data_raw_dir : str
        Diretorio dos dados brutos.
    raw_file_name : str
        Nome do CSV de dados brutos.
    log_level : str
        Nivel de log.
    data_processed_dir : str
        Diretorio dos datasets processados (versionados).
    processed_file_name : str
        Nome base do dataset processado (recebe o sufixo _v<N>).
    models_dir : str
        Pasta local dos modelos treinados (<modelo>-v<N>.joblib).
    metrics_file : str
        Arquivo JSON com as metricas do ultimo treino (metrica do DVC).
    mlflow_hostname : str
        Nome do servidor MLflow (localhost ou o nome do servico no compose).
    mlflow_port : int
        Porta do servidor MLflow.
    mlflow_tracking_uri : str
        Endereco do MLflow, montado em runtime (http://<hostname>:<porta>).
    mlflow_experiment_name : str
        Nome do experimento no MLflow.
    mlflow_registered_model_name : str
        Nome do modelo no Model Registry do MLflow.
    project_version : str
        Versao do projeto, registrada em cada run.
    environment : str
        Ambiente de execucao (development, production...).
    team : tuple of str
        Integrantes da equipe, registrados como autores de cada run.
    registry_author : str
        Autor das transicoes de estagio (usuario da aplicacao, UID).
    min_accuracy_staging : float
        Acuracia que o modelo precisa superar para ir a staging.
    min_accuracy_production : float
        Acuracia que o modelo precisa superar para ir a production.
    model_description : str
        Descricao do modelo registrado no Model Registry.
    model_use_cases : str
        Casos de uso do modelo, gravados em cada versao.
    model_limitations : str
        Limitacoes conhecidas do modelo, gravadas em cada versao.
    model_infra_requirements : str
        Requisitos de infraestrutura do modelo, gravados em cada versao.
    mlflow_tags : tuple of str
        Tags customizadas de cada run, no formato chave=valor.
    """

    random_seed: int
    algoritmo: str
    rf_n_estimators: int
    rf_max_depth: int
    rf_class_weight: str
    gb_n_estimators: int
    gb_learning_rate: float
    gb_max_depth: int
    gb_subsample: float
    ada_n_estimators: int
    ada_learning_rate: float
    ada_max_depth: int
    lr_c: float
    lr_class_weight: str
    lr_solver: str
    lr_max_iter: int
    mlp_hidden_layers: str
    mlp_activation: str
    mlp_class_weight: str
    mlp_alpha: float
    mlp_learning_rate_init: float
    mlp_max_iter: int
    api_port: int
    test_size: float
    limiar: float
    target: str
    colunas_categoricas: tuple[str, ...]
    colunas_booleanas: tuple[str, ...]
    data_raw_dir: str
    raw_file_name: str
    log_level: str
    data_processed_dir: str
    processed_file_name: str
    models_dir: str
    metrics_file: str
    mlflow_hostname: str
    mlflow_port: int
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    mlflow_registered_model_name: str
    project_version: str
    environment: str
    team: tuple[str, ...]
    registry_author: str
    min_accuracy_staging: float
    min_accuracy_production: float
    model_description: str
    model_use_cases: str
    model_limitations: str
    model_infra_requirements: str
    mlflow_tags: tuple[str, ...]

    @classmethod
    def from_env(cls: type[Self]) -> Config:
        """
        Cria a Config lendo o .env.

        Returns
        -------
        Config
            Configuracao com todos os campos preenchidos.

        Raises
        ------
        OSError
            Se alguma variavel de ambiente estiver faltando.
        """
        load_dotenv()
        lidos = {
            c.name: _ler_variavel(c.name, c.type)
            for c in fields(cls)
            if c.name != "mlflow_tracking_uri"
        }
        servidor = f"{lidos['mlflow_hostname']}:{lidos['mlflow_port']}"
        return cls(**lidos, mlflow_tracking_uri=f"http://{servidor}")

    @property
    def mlflow_experiment(self: Self) -> str:
        """
        Experimento do MLflow do algoritmo escolhido.

        Returns
        -------
        str
            Nome do experimento do MLflow.
        """
        return f"{self.mlflow_experiment_name}-{self.algoritmo}"

    @property
    def raw_file_path(self: Self) -> str:
        """
        Caminho completo do CSV com os dados brutos.

        Returns
        -------
        str
            Caminho do CSV com os dados brutos.
        """
        return os.path.join(self.data_raw_dir, self.raw_file_name)

    @property
    def tags_customizadas(self: Self) -> dict[str, str]:
        """
        Tags customizadas das runs, lidas de MLFLOW_TAGS (chave=valor).

        Returns
        -------
        dict[str, str]
            Tags no formato chave -> valor.

        Raises
        ------
        ValueError
            Se algum item nao estiver no formato chave=valor.
        """
        tags = {}
        for item in self.mlflow_tags:
            chave, separador, valor = item.partition("=")
            if not separador or not chave.strip():
                raise ValueError(
                    f"Tag '{item}' invalida em MLFLOW_TAGS: use chave=valor."
                )
            tags[chave.strip()] = valor.strip()
        return tags
