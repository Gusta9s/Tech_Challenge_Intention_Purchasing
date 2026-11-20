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
    model_file_name : str
        Nome do arquivo do modelo.
    n_estimators : int
        Numero de arvores da Random Forest.
    max_depth : int
        Profundidade maxima das arvores.
    class_weight : str
        Estrategia de balanceamento de classes.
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
    mlflow_tracking_uri : str
        Endereco do servidor de tracking do MLflow.
    mlflow_experiment_name : str
        Nome do experimento no MLflow.
    mlflow_registered_model_name : str
        Nome do modelo no Model Registry do MLflow.
    """

    random_seed: int
    models_dir: str
    model_file_name: str
    n_estimators: int
    max_depth: int
    class_weight: str
    test_size: float
    limiar: float
    target: str
    colunas_categoricas: tuple[str, ...]
    colunas_booleanas: tuple[str, ...]
    data_raw_dir: str
    raw_file_name: str
    log_level: str
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    mlflow_registered_model_name: str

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
    def model_path(self) -> str:
        """Caminho completo do arquivo do modelo treinado."""
        return os.path.join(self.models_dir, self.model_file_name)

    @property
    def raw_file_path(self) -> str:
        """Caminho completo do CSV com os dados brutos."""
        return os.path.join(self.data_raw_dir, self.raw_file_name)
