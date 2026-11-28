import logging
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager

import mlflow
import mlflow.data
import mlflow.models
import mlflow.sklearn
import pandas as pd
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.entities import Metric
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

FORMATO_LOG = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
ARQUIVO_LOG = "treino.log"
PASTA_LOGS = "logs"
PASTA_GRAFICOS = "graficos"
# Limite de metricas por chamada de log_batch do MLflow
LOTE_METRICAS = 1000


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
    """

    def __init__(
        self, tracking_uri: str, nome_experimento: str, nome_modelo: str
    ) -> None:
        self._nome_experimento = nome_experimento
        self._nome_modelo = nome_modelo
        mlflow.set_tracking_uri(tracking_uri)

    @contextmanager
    def iniciar_run(self, tags: dict[str, str]) -> Iterator[None]:
        """
        Abre uma run e anexa a ela o log de treino ao terminar.

        Tudo o que for logado (logging) enquanto a run estiver aberta vai
        para o artefato logs/treino.log, mesmo se o treino falhar.

        Parameters
        ----------
        tags : dict of str to str
            Tags da run (autor, commit, timestamp e customizadas).

        Yields
        ------
        None
            Controle para o treino rodar com a run aberta.
        """
        mlflow.set_experiment(self._nome_experimento)
        with mlflow.start_run(tags=tags):
            with tempfile.TemporaryDirectory() as pasta:
                caminho_log = os.path.join(pasta, ARQUIVO_LOG)
                manipulador = self._anexar_log(caminho_log)
                try:
                    yield
                finally:
                    logging.getLogger().removeHandler(manipulador)
                    manipulador.close()
                    mlflow.log_artifact(caminho_log, PASTA_LOGS)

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

    def registrar_serie(self, nome: str, valores: list[float]) -> None:
        """
        Registra uma metrica que varia por passo (ex.: loss por iteracao).

        Parameters
        ----------
        nome : str
            Nome da metrica.
        valores : list of float
            Valor em cada passo, do primeiro ao ultimo.
        """
        momento = int(time.time() * 1000)
        pontos = [
            Metric(nome, valor, momento, passo)
            for passo, valor in enumerate(valores, start=1)
        ]
        cliente = MlflowClient()
        run_id = mlflow.active_run().info.run_id
        for inicio in range(0, len(pontos), LOTE_METRICAS):
            cliente.log_batch(
                run_id, metrics=pontos[inicio : inicio + LOTE_METRICAS]
            )

    @staticmethod
    def registrar_dataset(
        dados: pd.DataFrame, nome: str, origem: str, contexto: str, alvo: str
    ) -> None:
        """
        Liga um dataset a run (com digest) para rastrear a entrada do treino.

        Parameters
        ----------
        dados : pd.DataFrame
            Dados, incluindo a coluna alvo.
        nome : str
            Nome do dataset.
        origem : str
            Arquivo de onde os dados foram lidos.
        contexto : str
            Papel do dataset na run (ex.: treino, teste).
        alvo : str
            Nome da coluna alvo.
        """
        dataset = mlflow.data.from_pandas(
            dados, source=origem, name=nome, targets=alvo
        )
        mlflow.log_input(dataset, context=contexto)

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
        self,
        pipeline: Pipeline,
        exemplo: pd.DataFrame,
        versao_volume: int,
        estagio: str,
    ) -> str:
        """
        Registra o Pipeline no Model Registry e marca o seu estagio.

        O estagio vira uma tag e um alias da versao criada; o alias passa
        a apontar sempre para a versao mais recente nesse estagio.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline treinado.
        exemplo : pd.DataFrame
            Linhas de entrada usadas para inferir a assinatura do modelo.
        versao_volume : int
            Numero da versao do arquivo no volume.
        estagio : str
            Estagio atual do modelo (ex.: staging).

        Returns
        -------
        str
            Numero da versao criada no Model Registry.
        """
        assinatura = mlflow.models.infer_signature(
            exemplo, pipeline.predict(exemplo)
        )
        informacoes = mlflow.sklearn.log_model(
            pipeline,
            name="modelo",
            registered_model_name=self._nome_modelo,
            signature=assinatura,
            input_example=exemplo,
            serialization_format=(
                mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
            ),
        )

        versao_mlflow = str(informacoes.registered_model_version)
        cliente = MlflowClient()
        cliente.set_model_version_tag(
            self._nome_modelo, versao_mlflow, "estagio", estagio
        )
        cliente.set_registered_model_alias(
            self._nome_modelo, estagio, versao_mlflow
        )
        if versao_mlflow != str(versao_volume):
            logger.warning(
                "Versao do MLflow (%s) difere da versao do volume (%d)",
                versao_mlflow,
                versao_volume,
            )
        return versao_mlflow
