import hashlib
import importlib.metadata
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from types import TracebackType

import numpy as np
from numpy.typing import ArrayLike

try:
    import resource
except ImportError:  # Windows nao tem o modulo resource
    resource = None

LIMITE_MEMORIA_CGROUP = "/sys/fs/cgroup/memory.max"
LIMITE_CPU_CGROUP = "/sys/fs/cgroup/cpu.max"
BYTES_POR_MB = 1024 * 1024
COMMIT_DESCONHECIDO = "desconhecido"
NAO_DEFINIDO = "nao_definido"
BIBLIOTECAS = ("scikit-learn", "pandas", "numpy", "mlflow", "joblib")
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


def hash_valores(valores: ArrayLike, casas_decimais: int = 12) -> str:
    """
    Calcula o SHA-256 de um vetor numerico, ignorando ruido de ponto flutuante.

    Serve para provar que duas execucoes geraram exatamente as mesmas
    previsoes.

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
    return hashlib.sha256(arredondados.tobytes()).hexdigest()


def hash_commit_git() -> str:
    """
    Descobre o hash do commit Git do codigo em execucao.

    Dentro do Docker nao ha repositorio Git: o hash vem da variavel de
    ambiente GIT_COMMIT, gravada na imagem no build. Fora dele, usa o git.

    Returns
    -------
    str
        Hash do commit, ou "desconhecido" se nao for possivel obte-lo.
    """
    commit = os.getenv("GIT_COMMIT")
    if commit:
        return commit
    try:
        resultado = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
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

    Dentro de um container, vale o limite do cgroup (ex.: 0.5 CPU e 512 MB),
    nao o total que o sistema enxerga; sem limite, usa as CPUs visiveis.

    Returns
    -------
    dict of str to str
        CPUs e limite de memoria em MB ("nao_definido" quando nao ha).
    """
    cpus = str(os.cpu_count())
    if hasattr(os, "sched_getaffinity"):
        cpus = str(len(os.sched_getaffinity(0)))
    cota = _ler_cgroup(LIMITE_CPU_CGROUP)
    if len(cota) == 2 and cota[0].isdigit():
        cpus = f"{int(cota[0]) / int(cota[1]):g}"

    memoria = _ler_cgroup(LIMITE_MEMORIA_CGROUP)
    limite = NAO_DEFINIDO
    if memoria and memoria[0].isdigit():
        limite = f"{int(memoria[0]) / BYTES_POR_MB:.0f}"
    return {"cpus": cpus, "memoria_limite_mb": limite}


def pico_memoria_mb() -> float | None:
    """
    Informa o pico de memoria (RSS) do processo ate agora.

    Returns
    -------
    float or None
        Pico em MB, ou None onde o sistema nao oferece essa medida.
    """
    if resource is None:
        return None
    # No Linux ru_maxrss e dado em KB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Cronometro:
    """Mede o tempo de um bloco `with`; o resultado fica em `segundos`."""

    segundos: float = 0.0

    def __enter__(self) -> "Cronometro":
        """Inicia a contagem."""
        self._inicio = time.perf_counter()
        return self

    def __exit__(
        self,
        tipo: type[BaseException] | None,
        erro: BaseException | None,
        pilha: TracebackType | None,
    ) -> None:
        """Encerra a contagem."""
        self.segundos = time.perf_counter() - self._inicio
