"""Commit, hashes, ambiente, recursos e tempo da execucao."""

import hashlib
import importlib.metadata
import io
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from types import TracebackType
from typing import NamedTuple, Self

import joblib
import numpy as np
from numpy.typing import ArrayLike

try:
    import resource
except ImportError:
    resource = None

LIMITE_MEMORIA_CGROUP = "/sys/fs/cgroup/memory.max"
LIMITE_CPU_CGROUP = "/sys/fs/cgroup/cpu.max"
BYTES_POR_MB = 1024 * 1024
COMMIT_DESCONHECIDO = "desconhecido"
NAO_DEFINIDO = "nao_definido"
OPCOES_SUBPROCESSO = {
    "capture_output": True,
    "text": True,
    "check": True,
    "timeout": 5,
}
BIBLIOTECAS = (
    "scikit-learn",
    "pandas",
    "numpy",
    "mlflow",
    "joblib",
    "cloudpickle",
)
VARIAVEIS_REPRODUTIBILIDADE = (
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def calcular_sha256(caminho: str) -> str:
    """
    Calcula o SHA-256 de um arquivo.

    Parameters
    ----------
    caminho : str
        Caminho do arquivo.

    Returns
    -------
    str
        Hash hexadecimal do conteudo do arquivo.
    """
    with open(caminho, "rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def calcular_sha256_bytes(conteudo: bytes) -> str:
    """
    Calcula o SHA-256 de um conteudo em memoria.

    Parameters
    ----------
    conteudo : bytes
        Conteudo a identificar.

    Returns
    -------
    str
        Hash hexadecimal do conteudo.
    """
    return hashlib.sha256(conteudo).hexdigest()


def hash_valores(valores: ArrayLike, casas_decimais: int = 12) -> str:
    """
    Calcula o SHA-256 de valores numericos, ignorando ruido de float.

    Parameters
    ----------
    valores : ArrayLike
        Valores numericos (ex.: probabilidades previstas).
    casas_decimais : int
        Casas decimais mantidas antes de calcular o hash.

    Returns
    -------
    str
        Hash hexadecimal dos valores arredondados.
    """
    arredondados = np.round(np.asarray(valores, dtype=float), casas_decimais)
    return calcular_sha256_bytes(arredondados.tobytes())


def hash_commit_git() -> str:
    """
    Descobre o hash do commit Git do codigo em execucao.

    Dentro do Docker o hash vem de GIT_COMMIT (gravado no build); fora, do git.

    Returns
    -------
    str
        Hash do commit, ou "desconhecido" se nao for possivel obte-lo.
    """
    return os.getenv("GIT_COMMIT") or _commit_do_git()


def _commit_do_git() -> str:
    """
    Pergunta ao git qual e o commit atual.

    Returns
    -------
    str
        Hash do commit, ou "desconhecido" se o git nao responder.
    """
    comando = ["git", "rev-parse", "HEAD"]
    try:
        resultado = subprocess.run(comando, **OPCOES_SUBPROCESSO)
    except OSError, subprocess.SubprocessError:
        return COMMIT_DESCONHECIDO
    return resultado.stdout.strip() or COMMIT_DESCONHECIDO


def momento_execucao() -> str:
    """
    Retorna o instante atual em UTC no formato ISO 8601.

    Returns
    -------
    str
        Timestamp da execucao, sem fracao de segundos.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def versoes_ambiente() -> dict[str, str]:
    """
    Reune o que influencia a reproducibilidade do ambiente de execucao.

    Returns
    -------
    dict of str to str
        Versoes do Python e das bibliotecas, plataforma e variaveis de
        ambiente que controlam hash e threads.
    """
    ambiente = {
        "python": platform.python_version(),
        "plataforma": platform.platform(),
    }
    ambiente.update(recursos_computacionais())
    for biblioteca in BIBLIOTECAS:
        ambiente[biblioteca] = importlib.metadata.version(biblioteca)
    for variavel in VARIAVEIS_REPRODUTIBILIDADE:
        ambiente[variavel] = os.environ.get(variavel, NAO_DEFINIDO)
    return ambiente


def fixar_semente(semente: int) -> None:
    """
    Fixa as sementes globais do Python e do NumPy.

    Os estimadores e a divisao treino/teste ja recebem a semente de forma
    explicita; isto cobre qualquer uso global de aleatoriedade.

    Parameters
    ----------
    semente : int
        Semente de aleatoriedade.
    """
    random.seed(semente)
    np.random.seed(semente)


def _ler_cgroup(caminho: str) -> list[str]:
    """
    Le um arquivo de limite do cgroup (controle de recursos do container).

    Parameters
    ----------
    caminho : str
        Arquivo do cgroup v2.

    Returns
    -------
    list of str
        Campos do arquivo, ou lista vazia se ele nao existir.
    """
    if not os.path.exists(caminho):
        return []
    with open(caminho, encoding="utf-8") as arquivo:
        return arquivo.read().split()


def recursos_computacionais() -> dict[str, str]:
    """
    Descreve os recursos que a execucao pode realmente usar.

    Returns
    -------
    dict of str to str
        CPUs e limite de memoria em MB ("nao_definido" quando nao ha).
    """
    return {"cpus": _cpus(), "memoria_limite_mb": _limite_memoria_mb()}


def _cpus() -> str:
    """
    Le o limite de CPU do container (cgroup) ou as CPUs visiveis.

    Returns
    -------
    str
        Numero de CPUs que a execucao pode usar.
    """
    cota = _ler_cgroup(LIMITE_CPU_CGROUP)
    if len(cota) == 2 and cota[0].isdigit():
        return f"{int(cota[0]) / int(cota[1]):g}"
    afinidade = getattr(os, "sched_getaffinity", None)
    return str(len(afinidade(0)) if afinidade else os.cpu_count())


def _limite_memoria_mb() -> str:
    """
    Le o limite de memoria do container (cgroup).

    Returns
    -------
    str
        Limite em MB, ou "nao_definido" quando nao ha limite.
    """
    memoria = _ler_cgroup(LIMITE_MEMORIA_CGROUP)
    if memoria and memoria[0].isdigit():
        return f"{int(memoria[0]) / BYTES_POR_MB:.0f}"
    return NAO_DEFINIDO


def pico_memoria_mb() -> float | None:
    """
    Informa o pico de memoria (RSS) do processo ate agora.

    No Linux o ru_maxrss e dado em KB; no Windows nao ha o modulo resource.

    Returns
    -------
    float or None
        Pico em MB, ou None onde o sistema nao oferece essa medida.
    """
    if resource is None:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class ModeloSerializado(NamedTuple):
    """Hash SHA-256 e tamanho (MB) de um modelo serializado."""

    sha256: str
    tamanho_mb: float


class Cronometro:
    """Mede o tempo de um bloco `with`; o resultado fica em `segundos`."""

    segundos: float = 0.0

    def __enter__(self: Self) -> "Cronometro":
        """
        Inicia a contagem.

        Returns
        -------
        Cronometro
            O proprio cronometro, ja iniciado.
        """
        self._inicio = time.perf_counter()
        return self

    def __exit__(
        self: Self,
        tipo: type[BaseException] | None,
        erro: BaseException | None,
        pilha: TracebackType | None,
    ) -> None:
        """
        Encerra a contagem.

        Parameters
        ----------
        tipo : type[BaseException] or None
            Tipo da excecao levantada, se houver.
        erro : BaseException or None
            Excecao levantada, se houver.
        pilha : TracebackType or None
            Traceback da excecao, se houver.
        """
        self.segundos = time.perf_counter() - self._inicio


def requisitos_modelo() -> list[str]:
    """
    Lista as dependencias, com versao, necessarias para usar o modelo.

    Returns
    -------
    list of str
        Requisitos no formato pip (ex.: scikit-learn==1.9.1).
    """
    return [
        f"{biblioteca}=={importlib.metadata.version(biblioteca)}"
        for biblioteca in BIBLIOTECAS
    ]


def serializar_modelo(modelo: object) -> ModeloSerializado:
    """
    Serializa o modelo em memoria (sem gravar arquivo) e o mede.

    Parameters
    ----------
    modelo : object
        Pipeline treinado.

    Returns
    -------
    ModeloSerializado
        Hash SHA-256 e tamanho, em MB, do modelo serializado.
    """
    destino = io.BytesIO()
    joblib.dump(modelo, destino)
    conteudo = destino.getvalue()
    return ModeloSerializado(
        calcular_sha256_bytes(conteudo), len(conteudo) / BYTES_POR_MB
    )
