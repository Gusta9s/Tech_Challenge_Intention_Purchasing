"""Registro de runs, artefatos e modelos no MLflow."""

import logging
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple, Self

import mlflow
import mlflow.data
import mlflow.models
import mlflow.sklearn
import pandas as pd
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.models import ModelSignature
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.model.registro import RegistroModelos

logger = logging.getLogger(__name__)

FORMATO_LOG = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
ARQUIVO_LOG = "treino.log"
PASTA_LOGS = "logs"
PASTA_GRAFICOS = "graficos"
FORMATO_SERIALIZACAO = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
LOTE_METRICAS = 1000
"""Limite de metricas por chamada de log_batch do MLflow."""


class Dataset(NamedTuple):
    """Dataset ligado a run: dados (com alvo), nome, origem e coluna alvo."""

    dados: pd.DataFrame
    nome: str
    origem: str
    alvo: str


class ModeloParaRegistro(NamedTuple):
    """Pipeline treinado, linhas de exemplo e requisitos pip."""

    pipeline: Pipeline
    exemplo: pd.DataFrame
    requisitos: list[str]


class MetadadosVersao(NamedTuple):
    """Descricao e tags de uma versao no Model Registry."""

    descricao: str
    tags: dict[str, str]


class RegistradorMlflow:
    """
    Registra uma execucao de treino no MLflow (run e Model Registry).

    Cada execucao gera uma run com parametros, metricas, datasets, graficos,
    log de treino, tags e uma nova versao do modelo registrado, que o MLflow
    incrementa sozinho (1, 2, 3...). Todos os registros acontecem dentro de
    iniciar_run().

    Parameters
    ----------
    tracking_uri : str
        Endereco do servidor de tracking do MLflow.
    nome_experimento : str
        Nome do experimento onde as runs sao criadas.
    nome_modelo : str
        Nome do modelo no Model Registry.
    descricao_modelo : str
        Descricao do modelo registrado (vale para todas as versoes).
    """

    def __init__(
        self: Self,
        tracking_uri: str,
        nome_experimento: str,
        nome_modelo: str,
        descricao_modelo: str,
    ) -> None:
        """
        Aponta o MLflow para o servidor e guarda os nomes.

        Parameters
        ----------
        tracking_uri : str
            URI do servidor MLflow.
        nome_experimento : str
            Nome do experimento no MLflow.
        nome_modelo : str
            Nome do modelo no Model Registry.
        descricao_modelo : str
            Descricao do modelo registrado.
        """
        self._nome_experimento = nome_experimento
        self._nome_modelo = nome_modelo
        self._descricao_modelo = descricao_modelo
        mlflow.set_tracking_uri(tracking_uri)
        self._registro = RegistroModelos(tracking_uri, nome_modelo)

    @contextmanager
    def iniciar_run(self: Self, tags: dict[str, str]) -> Iterator[None]:
        """
        Abre uma run e anexa a ela o log de treino ao terminar.

        Parameters
        ----------
        tags : dict of str to str
            Tags da run (autor, commit, timestamp e customizadas).

        Yields
        ------
        None
        """
        mlflow.set_experiment(self._nome_experimento)
        with mlflow.start_run(tags=tags), self._capturar_log():
            yield

    @contextmanager
    def _capturar_log(self: Self) -> Iterator[None]:
        """
        Grava o logging em arquivo e o anexa a run, mesmo se falhar.

        Yields
        ------
        None
            Cede o controle enquanto o log e capturado.
        """
        with tempfile.TemporaryDirectory() as pasta:
            caminho = os.path.join(pasta, ARQUIVO_LOG)
            manipulador = self._anexar_log(caminho)
            try:
                yield
            finally:
                logging.getLogger().removeHandler(manipulador)
                manipulador.close()
                mlflow.log_artifact(caminho, PASTA_LOGS)

    @staticmethod
    def _anexar_log(caminho: str) -> logging.Handler:
        """
        Faz o logging raiz tambem escrever no arquivo informado.

        Parameters
        ----------
        caminho : str
            Arquivo onde o log da run e gravado.

        Returns
        -------
        logging.Handler
            Manipulador anexado, para ser removido ao fim da run.
        """
        manipulador = logging.FileHandler(caminho, encoding="utf-8")
        manipulador.setFormatter(logging.Formatter(FORMATO_LOG))
        logging.getLogger().addHandler(manipulador)
        return manipulador

    @staticmethod
    def definir_tags(tags: dict[str, str]) -> None:
        """
        Acrescenta tags a run aberta.

        Parameters
        ----------
        tags : dict of str to str
            Nome e valor de cada tag.
        """
        mlflow.set_tags(tags)

    @staticmethod
    def registrar_parametros(parametros: dict[str, str | int | float]) -> None:
        """
        Registra parametros (hiperparametros, configuracao, dataset).

        Parameters
        ----------
        parametros : dict of str to str or int or float
            Nome e valor de cada parametro.
        """
        mlflow.log_params(parametros)

    @staticmethod
    def registrar_metricas(metricas: dict[str, float]) -> None:
        """
        Registra metricas.

        Parameters
        ----------
        metricas : dict of str to float
            Nome e valor de cada metrica.
        """
        mlflow.log_metrics(metricas)

    def registrar_serie(self: Self, nome: str, valores: list[float]) -> None:
        """
        Registra uma metrica que varia por passo (ex.: loss por iteracao).

        Parameters
        ----------
        nome : str
            Nome da metrica.
        valores : list of float
            Valor em cada passo, do primeiro ao ultimo.
        """
        pontos = self._pontos(nome, valores)
        run_id = mlflow.active_run().info.run_id
        for inicio in range(0, len(pontos), LOTE_METRICAS):
            fim = inicio + LOTE_METRICAS
            MlflowClient().log_batch(run_id, metrics=pontos[inicio:fim])

    @staticmethod
    def _pontos(nome: str, valores: list[float]) -> list[Metric]:
        """
        Transforma uma serie de valores em metricas com passo (a partir de 1).

        Parameters
        ----------
        nome : str
        valores : list of float

        Returns
        -------
        list of Metric
        """
        momento = int(time.time() * 1000)
        return [
            Metric(nome, valor, momento, passo)
            for passo, valor in enumerate(valores, start=1)
        ]

    @staticmethod
    def registrar_dataset(dataset: Dataset, contexto: str) -> None:
        """
        Liga um dataset a run (com digest) para rastrear a entrada do treino.

        Parameters
        ----------
        dataset : Dataset
            Dados, nome, origem e coluna alvo.
        contexto : str
            Papel do dataset na run (ex.: treino, teste).
        """
        entrada = mlflow.data.from_pandas(
            dataset.dados,
            source=dataset.origem,
            name=dataset.nome,
            targets=dataset.alvo,
        )
        mlflow.log_input(entrada, context=contexto)

    @staticmethod
    def registrar_figura(figura: Figure, nome: str) -> None:
        """
        Salva um grafico como imagem PNG nos artefatos da run.

        Parameters
        ----------
        figura : Figure
            Grafico a salvar.
        nome : str
            Nome do arquivo, sem extensao.
        """
        mlflow.log_figure(figura, f"{PASTA_GRAFICOS}/{nome}.png")

    @staticmethod
    def registrar_texto(texto: str, caminho: str) -> None:
        """
        Salva um texto como artefato da run.

        Parameters
        ----------
        texto : str
            Conteudo do arquivo.
        caminho : str
            Caminho do arquivo dentro dos artefatos.
        """
        mlflow.log_text(texto, caminho)

    @staticmethod
    def registrar_json(dados: dict, caminho: str) -> None:
        """
        Salva um dicionario como artefato JSON da run.

        Parameters
        ----------
        dados : dict
            Conteudo serializavel em JSON.
        caminho : str
            Caminho do arquivo dentro dos artefatos.
        """
        mlflow.log_dict(dados, caminho)

    @staticmethod
    def run_id() -> str:
        """
        Retorna o identificador da run aberta.

        Returns
        -------
        str
            Id da run no MLflow.
        """
        return mlflow.active_run().info.run_id

    @staticmethod
    def nomear_run(nome: str) -> None:
        """
        Define o nome da run aberta.

        Parameters
        ----------
        nome : str
            Nome unico e descritivo (ex.: rf_n75_d12_v3).
        """
        mlflow.set_tag("mlflow.runName", nome)

    def registrar_modelo(
        self: Self, modelo: ModeloParaRegistro, metadados: MetadadosVersao
    ) -> str:
        """
        Registra o Pipeline no Model Registry com todos os seus metadados.

        Parameters
        ----------
        modelo : ModeloParaRegistro
        metadados : MetadadosVersao

        Returns
        -------
        str
            Numero da versao criada no Model Registry.
        """
        versao = self._criar_versao(modelo)
        self._anotar_versao(versao, metadados)
        return versao

    def _criar_versao(self: Self, modelo: ModeloParaRegistro) -> str:
        """
        Loga o Pipeline e cria uma versao no Model Registry.

        Parameters
        ----------
        modelo : ModeloParaRegistro

        Returns
        -------
        str
            Numero da versao criada.
        """
        opcoes = self._opcoes_log(modelo)
        informacoes = mlflow.sklearn.log_model(modelo.pipeline, **opcoes)
        return str(informacoes.registered_model_version)

    def _opcoes_log(self: Self, modelo: ModeloParaRegistro) -> dict:
        """
        Monta as opcoes do log do modelo (assinatura, exemplo, requisitos).

        Parameters
        ----------
        modelo : ModeloParaRegistro

        Returns
        -------
        dict
        """
        return {
            "name": "modelo",
            "registered_model_name": self._nome_modelo,
            "signature": self._assinatura(modelo),
            "input_example": modelo.exemplo,
            "pip_requirements": modelo.requisitos,
            "serialization_format": FORMATO_SERIALIZACAO,
        }

    @staticmethod
    def _assinatura(modelo: ModeloParaRegistro) -> ModelSignature:
        """
        Infere a assinatura (entrada e saida) do modelo.

        Parameters
        ----------
        modelo : ModeloParaRegistro

        Returns
        -------
        ModelSignature
        """
        saida = modelo.pipeline.predict(modelo.exemplo)
        return mlflow.models.infer_signature(modelo.exemplo, saida)

    def _anotar_versao(
        self: Self, versao: str, metadados: MetadadosVersao
    ) -> None:
        """
        Grava a descricao do modelo e a descricao e tags da versao.

        Parameters
        ----------
        versao : str
            Versao criada no Model Registry.
        metadados : MetadadosVersao
            Descricao e tags da versao.
        """
        self._registro.descrever_modelo(self._descricao_modelo)
        self._registro.descrever_versao(versao, metadados.descricao)
        self._registro.gravar_tags(versao, metadados.tags)

    @staticmethod
    def carregar_modelo(nome_modelo: str, versao: str) -> Pipeline:
        """
        Baixa uma versao do modelo do Model Registry.

        Parameters
        ----------
        nome_modelo : str
            Nome do modelo no Model Registry.
        versao : str
            Numero da versao.

        Returns
        -------
        Pipeline
            Pipeline da versao pedida.
        """
        return mlflow.sklearn.load_model(f"models:/{nome_modelo}/{versao}")
