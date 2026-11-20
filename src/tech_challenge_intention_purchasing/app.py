import logging

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.extract_data.data_loader import (
    CarregadorDados,
)
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
)
from tech_challenge_intention_purchasing.model.algoritmos import (
    criar_estrategia,
)
from tech_challenge_intention_purchasing.model.registrador import (
    RegistradorMlflow,
)
from tech_challenge_intention_purchasing.model.trainer import Treinador
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorModelo,
)
from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)

logger = logging.getLogger(__name__)


class PipelineTreinamento:
    """
    Orquestra o fluxo completo de treino.

    Carrega os dados, separa treino/teste, treina, avalia e salva o modelo.

    Parameters
    ----------
    config : Config
        Configuracoes do projeto.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

        # Criados uma vez e reutilizados em todas as etapas
        self._preprocessador = Preprocessador(
            config.target,
            config.colunas_categoricas,
            config.colunas_booleanas,
        )
        self._estrategia = criar_estrategia(config)
        self._treinador = Treinador(self._preprocessador, self._estrategia)
        self._avaliador = AvaliadorModelo(config.limiar)
        self._versionador = VersionadorModelo(
            config.model_dir, config.model_file_name
        )
        self._registrador = RegistradorMlflow(
            config.mlflow_tracking_uri,
            config.mlflow_experiment,
            config.mlflow_registered_model,
        )

    def executar(self) -> dict[str, float]:
        """
        Roda o fluxo completo de treino, avaliacao e salvamento.

        Returns
        -------
        dict of str to float
            Metricas calculadas no conjunto de teste.
        """
        logger.info(
            "Algoritmo selecionado: %s | hiperparametros: %s",
            self._config.algoritmo,
            self._estrategia.hiperparametros(),
        )
        logger.info(
            "Volume: %s | MLflow: experimento '%s', modelo '%s'",
            self._config.model_dir,
            self._config.mlflow_experiment,
            self._config.mlflow_registered_model,
        )
        dados = self._carregar_dados()
        features, alvo = self._preprocessador.separar_features_target(dados)
        features_treino, features_teste, alvo_treino, alvo_teste = (
            self._dividir_dados(features, alvo)
        )

        pipeline = self._treinar(features_treino, alvo_treino)
        metricas = self._avaliar(features_teste, alvo_teste)
        self._registrar_importancia(pipeline)

        self._salvar(pipeline, metricas)
        return metricas

    def _carregar_dados(self) -> pd.DataFrame:
        """
        Le o CSV bruto.

        Returns
        -------
        pd.DataFrame
            Dados brutos do dataset.
        """
        logger.info("Carregando dados de %s", self._config.raw_file_path)
        dados = CarregadorDados(self._config.raw_file_path).carregar()
        logger.debug("Formato do dataset: %s", dados.shape)
        return dados

    def _dividir_dados(
        self, features: pd.DataFrame, alvo: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Separa treino e teste mantendo a proporcao de compradores.

        Parameters
        ----------
        features : pd.DataFrame
            Features completas.
        alvo : pd.Series
            Target completo.

        Returns
        -------
        tuple
            Features de treino, features de teste, alvo de treino e alvo
            de teste, nessa ordem.
        """
        logger.info(
            "Dividindo treino/teste (%.0f%% para teste)",
            self._config.test_size * 100,
        )
        return train_test_split(
            features,
            alvo,
            test_size=self._config.test_size,
            stratify=alvo,
            random_state=self._config.random_seed,
        )

    def _treinar(
        self, features_treino: pd.DataFrame, alvo_treino: pd.Series
    ) -> Pipeline:
        """
        Treina o modelo.

        Parameters
        ----------
        features_treino : pd.DataFrame
            Features do conjunto de treino.
        alvo_treino : pd.Series
            Target do conjunto de treino.

        Returns
        -------
        Pipeline
            Pipeline treinado.
        """
        logger.info("Treinando o modelo com %d linhas", len(features_treino))
        return self._treinador.treinar(features_treino, alvo_treino)

    def _avaliar(
        self, features_teste: pd.DataFrame, alvo_teste: pd.Series
    ) -> dict[str, float]:
        """
        Avalia no teste, mostra o relatorio e retorna as metricas.

        Parameters
        ----------
        features_teste : pd.DataFrame
            Features do conjunto de teste.
        alvo_teste : pd.Series
            Target do conjunto de teste.

        Returns
        -------
        dict of str to float
            Metricas calculadas no conjunto de teste.
        """
        logger.info("Avaliando com limiar %.2f", self._config.limiar)
        probabilidades = self._treinador.prever_proba(features_teste)

        self._avaliador.imprimir_relatorio(alvo_teste, probabilidades)
        metricas = self._avaliador.calcular_metricas(
            alvo_teste, probabilidades
        )

        for nome, valor in metricas.items():
            logger.info("%s: %.4f", nome, valor)
        return metricas

    def _registrar_importancia(self, pipeline: Pipeline) -> None:
        """
        Registra no log as 10 features que mais influenciaram o modelo.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        """
        importancia = AvaliadorModelo.importancia_features(pipeline)
        logger.info("Top 10 features:\n%s", importancia.head(10).to_string())

    def _salvar(self, pipeline: Pipeline, metricas: dict[str, float]) -> None:
        """
        Salva uma nova versao no volume e a registra no MLflow.

        A versao do arquivo e a maior ja existente no volume mais um; o
        arquivo nunca sobrescreve uma versao anterior.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        metricas : dict of str to float
            Metricas calculadas no conjunto de teste.
        """
        caminho = self._versionador.reservar_proxima_versao()
        self._treinador.salvar(caminho)
        versao_volume = self._versionador.versao_de(caminho)
        logger.info(
            "Modelo '%s' v%d salvo no volume em %s",
            self._config.algoritmo,
            versao_volume,
            caminho,
        )

        versao_mlflow = self._registrador.registrar(
            pipeline,
            self._parametros_treino(),
            metricas,
            caminho,
            versao_volume,
        )
        logger.info(
            "Modelo registrado no MLflow '%s' (experimento '%s') versao %s",
            self._config.mlflow_registered_model,
            self._config.mlflow_experiment,
            versao_mlflow,
        )

    def _parametros_treino(self) -> dict[str, str | int | float]:
        """
        Reune os parametros do treino para registrar no MLflow.

        Returns
        -------
        dict of str to str or int or float
            Algoritmo, hiperparametros e configuracoes usados no treino.
        """
        return {
            "algoritmo": self._config.algoritmo,
            **self._estrategia.hiperparametros(),
            "random_seed": self._config.random_seed,
            "test_size": self._config.test_size,
            "limiar": self._config.limiar,
        }


def main() -> None:
    """Ponto de entrada: le a Config, configura o logging e treina."""
    config = Config.from_env()
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    PipelineTreinamento(config).executar()


if __name__ == "__main__":
    main()
