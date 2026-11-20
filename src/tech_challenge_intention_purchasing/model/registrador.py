import hashlib
import logging
import os

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class RegistradorMlflow:
    """
    Registra o modelo treinado no MLflow (runs e Model Registry).

    Cada execucao gera uma run com parametros e metricas e uma nova versao
    do modelo registrado, que o MLflow incrementa sozinho (1, 2, 3...).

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

    @staticmethod
    def _calcular_sha256(caminho: str) -> str:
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

    def registrar(
        self,
        pipeline: Pipeline,
        parametros: dict[str, str | int | float],
        metricas: dict[str, float],
        caminho_volume: str,
        versao_volume: int,
    ) -> str:
        """
        Registra o Pipeline no MLflow ligando-o ao arquivo do volume.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline treinado.
        parametros : dict of str to str or int or float
            Hiperparametros usados no treino.
        metricas : dict of str to float
            Metricas calculadas no conjunto de teste.
        caminho_volume : str
            Arquivo do modelo versionado salvo no volume.
        versao_volume : int
            Numero da versao do arquivo no volume.

        Returns
        -------
        str
            Numero da versao criada no Model Registry.
        """
        mlflow.set_experiment(self._nome_experimento)
        nome_run = f"{self._nome_modelo}_v{versao_volume}"
        with mlflow.start_run(run_name=nome_run):
            mlflow.log_params(parametros)
            mlflow.log_metrics(metricas)
            mlflow.set_tags(
                {
                    "versao_volume": str(versao_volume),
                    "arquivo_volume": os.path.basename(caminho_volume),
                    "sha256_volume": self._calcular_sha256(caminho_volume),
                }
            )
            informacoes = mlflow.sklearn.log_model(
                pipeline,
                name="modelo",
                registered_model_name=self._nome_modelo,
                serialization_format=(
                    mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
                ),
            )

        versao_mlflow = str(informacoes.registered_model_version)
        if versao_mlflow != str(versao_volume):
            logger.warning(
                "Versao do MLflow (%s) difere da versao do volume (%d)",
                versao_mlflow,
                versao_volume,
            )
        return versao_mlflow
