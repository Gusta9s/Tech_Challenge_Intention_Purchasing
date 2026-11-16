import logging

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import Config
from src.extract_data.data_loader import CarregadorDados
from src.metrics.evaluator import AvaliadorModelo
from src.model.trainer import Treinador
from src.preprocessing.preprocessor import PreProcessador

logger = logging.getLogger(__name__)


class PipelineTreinamento:
    """
    Orquestra o fluxo completo de treino: carrega os dados, separa
    treino/teste, treina, avalia e salva o modelo.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

        # Criados uma vez e reutilizados em todas as etapas
        self._preprocessador = PreProcessador(
            config.target,
            config.colunas_categoricas,
            config.colunas_booleanas,
        )
        self._treinador = Treinador(
            self._preprocessador,
            config.n_estimators,
            config.max_depth,
            config.class_weight,
            config.random_seed,
        )
        self._avaliador = AvaliadorModelo(config.limiar)

    def executar(self) -> dict[str, float]:
        """Roda o fluxo completo e retorna as metricas no conjunto de teste."""
        df = self._carregar_dados()
        X, y = self._preprocessador.separar_x_y(df)
        X_train, X_test, y_train, y_test = self._dividir_dados(X, y)

        pipeline = self._treinar(X_train, y_train)
        metricas = self._avaliar(X_test, y_test)
        self._registrar_importancia(pipeline)

        self._salvar()
        return metricas

    def _carregar_dados(self) -> pd.DataFrame:
        """Le o CSV bruto."""
        logger.info("Carregando dados de %s", self._config.raw_file_path)
        df = CarregadorDados(self._config.raw_file_path).carregar()
        logger.debug("Formato do dataset: %s", df.shape)
        return df

    def _dividir_dados(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Separa treino e teste mantendo a proporcao de compradores."""
        logger.info(
            "Dividindo treino/teste (%.0f%% para teste)",
            self._config.test_size * 100,
        )
        return train_test_split(
            X,
            y,
            test_size=self._config.test_size,
            stratify=y,
            random_state=self._config.random_seed,
        )

    def _treinar(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Treina o modelo e retorna o Pipeline treinado."""
        logger.info("Treinando o modelo com %d linhas", len(X_train))
        return self._treinador.treinar(X_train, y_train)

    def _avaliar(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        """Avalia no teste, mostra o relatorio e retorna as metricas."""
        logger.info("Avaliando com limiar %.2f", self._config.limiar)
        y_proba = self._treinador.prever_proba(X_test)

        self._avaliador.imprimir_relatorio(y_test, y_proba)
        metricas = self._avaliador.calcular_metricas(y_test, y_proba)

        for nome, valor in metricas.items():
            logger.info("%s: %.4f", nome, valor)
        return metricas

    def _registrar_importancia(self, pipeline: Pipeline) -> None:
        """Mostra as 10 features que mais influenciaram o modelo."""
        importancia = AvaliadorModelo.importancia_features(pipeline)
        logger.info("Top 10 features:\n%s", importancia.head(10).to_string())

    def _salvar(self) -> None:
        """Salva o Pipeline treinado no caminho definido na Config."""
        self._treinador.salvar(self._config.model_path)
        logger.info("Modelo salvo em %s", self._config.model_path)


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
