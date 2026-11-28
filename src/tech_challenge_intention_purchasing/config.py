import os
from dataclasses import dataclass, fields
from typing import get_origin

from dotenv import load_dotenv

ValorConfig = int | float | str | tuple[str, ...]


def _converter(valor: str, tipo: type) -> ValorConfig:
    """
    Converte o texto da variavel de ambiente para o tipo do campo.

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
    Le uma variavel obrigatoria do ambiente e converte para o tipo.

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

    Raises
    ------
    OSError
        Se a variavel de ambiente nao estiver definida.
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
    models_dir : str
        Diretorio onde o modelo e salvo.
    model_file_extension : str
        Extensao dos arquivos de modelo (sem o ponto).
    algoritmo : str
        Algoritmo do modelo: random_forest, gradient_boosting ou ada_boost.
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
    metrics_file : str
        Arquivo JSON com as metricas do ultimo treino (metrica do DVC).
    mlflow_tracking_uri : str
        Endereco do servidor de tracking do MLflow.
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
    model_stage : str
        Estagio atual do modelo (ex.: staging), registrado em cada run.
    mlflow_tags : tuple of str
        Tags customizadas de cada run, no formato chave=valor.
    """

    random_seed: int
    models_dir: str
    model_file_extension: str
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
    metrics_file: str
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    mlflow_registered_model_name: str
    project_version: str
    environment: str
    team: tuple[str, ...]
    model_stage: str
    mlflow_tags: tuple[str, ...]

    @classmethod
    def from_env(cls) -> Config:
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
        return cls(
            **{c.name: _ler_variavel(c.name, c.type) for c in fields(cls)}
        )

    @property
    def model_dir(self) -> str:
        """Subdiretorio do volume com as versoes do algoritmo escolhido."""
        return os.path.join(self.models_dir, self.algoritmo)

    @property
    def model_file_name(self) -> str:
        """Nome base dos arquivos de modelo do algoritmo escolhido."""
        return f"{self.algoritmo}.{self.model_file_extension}"

    @property
    def mlflow_experiment(self) -> str:
        """Experimento do MLflow do algoritmo escolhido."""
        return f"{self.mlflow_experiment_name}-{self.algoritmo}"

    @property
    def mlflow_registered_model(self) -> str:
        """Modelo registrado no MLflow para o algoritmo escolhido."""
        return f"{self.mlflow_registered_model_name}-{self.algoritmo}"

    @property
    def raw_file_path(self) -> str:
        """Caminho completo do CSV com os dados brutos."""
        return os.path.join(self.data_raw_dir, self.raw_file_name)

    @property
    def tags_customizadas(self) -> dict[str, str]:
        """
        Tags customizadas das runs, lidas de MLFLOW_TAGS (chave=valor).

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
