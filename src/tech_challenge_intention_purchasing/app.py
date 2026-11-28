import argparse
import json
import logging
import os
from dataclasses import asdict
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.extract_data.data_loader import (
    CarregadorDados,
)
from tech_challenge_intention_purchasing.metrics import graficos
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
)
from tech_challenge_intention_purchasing.model.algoritmos import (
    criar_estrategia,
)
from tech_challenge_intention_purchasing.model.rastreabilidade import (
    BYTES_POR_MB,
    Cronometro,
    calcular_sha256,
    fixar_semente,
    hash_commit_git,
    hash_valores,
    momento_execucao,
    pico_memoria_mb,
    versoes_ambiente,
)
from tech_challenge_intention_purchasing.model.registrador import (
    FORMATO_LOG,
    RegistradorMlflow,
)
from tech_challenge_intention_purchasing.model.trainer import Treinador
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)
from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)

logger = logging.getLogger(__name__)

# Linhas de entrada usadas como exemplo para a assinatura do modelo no MLflow
LINHAS_EXEMPLO = 5


class DivisaoDados(NamedTuple):
    """Dados separados em treino e teste."""

    features_treino: pd.DataFrame
    features_teste: pd.DataFrame
    alvo_treino: pd.Series
    alvo_teste: pd.Series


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
        self._versionador = VersionadorArquivo(
            config.model_dir, config.model_file_name
        )
        self._versionador_dados = VersionadorArquivo(
            config.data_processed_dir, config.processed_file_name
        )
        self._registrador = RegistradorMlflow(
            config.mlflow_tracking_uri,
            config.mlflow_experiment,
            config.mlflow_registered_model,
        )

    def executar(self) -> dict[str, float]:
        """
        Roda o fluxo completo: prepara os dados e treina o modelo.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste (prefixos treino_ e teste_).
        """
        self.preparar_dados()
        return self.treinar()

    def preparar_dados(self) -> None:
        """Etapa de dados: carrega o CSV bruto e salva o dataset processado."""
        features, alvo = self._carregar_features_alvo()
        self._salvar_dados_processados(features, alvo)

    def treinar(self) -> dict[str, float]:
        """
        Etapa de modelo: treina, avalia, salva e registra no MLflow.

        Tudo acontece dentro de uma run do MLflow, que guarda parametros,
        metricas, graficos, log de treino, tags e o modelo.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste (prefixos treino_ e teste_).
        """
        features, alvo = self._carregar_features_alvo()
        divisao = self._dividir_dados(features, alvo)

        with self._registrador.iniciar_run(self._tags_run()):
            with Cronometro() as total:
                self._logar_configuracao()
                self._registrar_entradas(divisao)
                with Cronometro() as tempo_treino:
                    pipeline = self._treinar(divisao)
                metricas = self._avaliar(pipeline, divisao)
                tamanho_modelo = self._salvar(pipeline, divisao)
            self._registrar_recursos(
                tempo_treino.segundos, total.segundos, tamanho_modelo
            )

        self._salvar_metricas(metricas)
        return metricas

    def _logar_configuracao(self) -> None:
        """Registra no log o algoritmo escolhido e onde o modelo sera salvo."""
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

    def _carregar_features_alvo(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Carrega o CSV bruto e separa features e target.

        Returns
        -------
        tuple of (pd.DataFrame, pd.Series)
            Features e target do dataset completo.
        """
        dados = self._carregar_dados()
        return self._preprocessador.separar_features_target(dados)

    def _salvar_metricas(self, metricas: dict[str, float]) -> None:
        """
        Grava as metricas do treino em JSON (metrica rastreada pelo DVC).

        Parameters
        ----------
        metricas : dict of str to float
            Metricas de treino e de teste (prefixos treino_ e teste_).
        """
        caminho = self._config.metrics_file
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        with open(caminho, "w", encoding="utf-8") as arquivo:
            json.dump(metricas, arquivo, indent=2)
        logger.info("Metricas salvas em %s", caminho)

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

    def _salvar_dados_processados(
        self, features: pd.DataFrame, alvo: pd.Series
    ) -> None:
        """
        Salva o dataset final como uma nova versao em data/processed.

        A versao e a maior ja existente em data/processed mais um; roda
        antes do treino, com os dados exatamente como o modelo os recebe.

        Parameters
        ----------
        features : pd.DataFrame
            Features completas.
        alvo : pd.Series
            Target completo.
        """
        processado = self._preprocessador.gerar_dataset_processado(
            features, alvo
        )
        caminho = self._versionador_dados.reservar_proxima_versao()
        processado.to_csv(caminho, index=False)
        logger.info(
            "Dataset processado v%d salvo em %s (formato %s)",
            self._versionador_dados.versao_de(caminho),
            caminho,
            processado.shape,
        )

    def _dividir_dados(
        self, features: pd.DataFrame, alvo: pd.Series
    ) -> DivisaoDados:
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
        DivisaoDados
            Features e target de treino e de teste.
        """
        logger.info(
            "Dividindo treino/teste (%.0f%% para teste)",
            self._config.test_size * 100,
        )
        return DivisaoDados(
            *train_test_split(
                features,
                alvo,
                test_size=self._config.test_size,
                stratify=alvo,
                random_state=self._config.random_seed,
            )
        )

    def _treinar(self, divisao: DivisaoDados) -> Pipeline:
        """
        Treina o modelo.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados separados; so o conjunto de treino e usado.

        Returns
        -------
        Pipeline
            Pipeline treinado.
        """
        logger.info(
            "Treinando o modelo com %d linhas", len(divisao.features_treino)
        )
        return self._treinador.treinar(
            divisao.features_treino, divisao.alvo_treino
        )

    def _avaliar(
        self, pipeline: Pipeline, divisao: DivisaoDados
    ) -> dict[str, float]:
        """
        Avalia treino e teste, registra no MLflow e retorna as metricas.

        As metricas de treino e de teste sao as mesmas, calculadas em cada
        conjunto, o que permite comparar a loss e detectar overfitting.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        divisao : DivisaoDados
            Dados de treino e de teste.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste, com os prefixos "treino_" e
            "teste_" (as mesmas do MLflow e do metrics.json).
        """
        logger.info("Avaliando com limiar %.2f", self._config.limiar)
        prob_treino = self._treinador.prever_proba(divisao.features_treino)
        prob_teste = self._treinador.prever_proba(divisao.features_teste)

        metricas = {
            **self._metricas_com_prefixo(
                "treino_", divisao.alvo_treino, prob_treino
            ),
            **self._metricas_com_prefixo(
                "teste_", divisao.alvo_teste, prob_teste
            ),
        }
        for nome, valor in metricas.items():
            logger.info("%s: %.4f", nome, valor)
        self._registrador.registrar_metricas(metricas)

        self._registrar_artefatos_avaliacao(pipeline, divisao, prob_teste)
        return metricas

    def _metricas_com_prefixo(
        self,
        prefixo: str,
        valores_reais: pd.Series,
        probabilidades: np.ndarray,
    ) -> dict[str, float]:
        """
        Calcula as metricas de um conjunto, com o nome prefixado.

        Parameters
        ----------
        prefixo : str
            Texto colocado antes do nome (ex.: "treino_").
        valores_reais : pd.Series
            Classes verdadeiras do conjunto.
        probabilidades : np.ndarray
            Probabilidades previstas para o conjunto.

        Returns
        -------
        dict of str to float
            Nome prefixado e valor de cada metrica.
        """
        metricas = self._avaliador.calcular_metricas(
            valores_reais, probabilidades
        )
        return {f"{prefixo}{nome}": valor for nome, valor in metricas.items()}

    def _registrar_artefatos_avaliacao(
        self,
        pipeline: Pipeline,
        divisao: DivisaoDados,
        prob_teste: np.ndarray,
    ) -> None:
        """
        Registra relatorio, graficos de performance e o hash das previsoes.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        divisao : DivisaoDados
            Dados de treino e de teste.
        prob_teste : np.ndarray
            Probabilidades previstas para o conjunto de teste.
        """
        alvo = divisao.alvo_teste
        relatorio = self._avaliador.gerar_relatorio(alvo, prob_teste)
        logger.info("Relatorio de avaliacao:\n%s", relatorio)
        self._registrador.registrar_texto(
            relatorio, "relatorio_classificacao.txt"
        )

        previsoes = self._avaliador.classes_previstas(prob_teste)
        figuras = {
            "matriz_confusao": graficos.figura_matriz_confusao(
                alvo, previsoes
            ),
            "curva_roc": graficos.figura_curva_roc(alvo, prob_teste),
            "curva_precisao_recall": graficos.figura_curva_precisao_recall(
                alvo, prob_teste
            ),
        }
        for nome, figura in figuras.items():
            self._registrador.registrar_figura(figura, nome)

        self._registrar_importancia(pipeline)
        self._registrar_curva_loss(pipeline, divisao)
        # Igual entre execucoes = mesmas previsoes (reproducibilidade)
        self._registrador.definir_tags(
            {"sha256_predicoes": hash_valores(prob_teste)}
        )

    def _registrar_importancia(self, pipeline: Pipeline) -> None:
        """
        Registra no log e em grafico as features que mais influenciaram.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        """
        importancia = AvaliadorModelo.importancia_features(pipeline)
        logger.info("Top 10 features:\n%s", importancia.head(10).to_string())
        self._registrador.registrar_texto(
            importancia.to_csv(header=["importancia"]),
            "importancia_features.csv",
        )
        self._registrador.registrar_figura(
            graficos.figura_importancia_features(importancia),
            "importancia_features",
        )

    def _registrar_curva_loss(
        self, pipeline: Pipeline, divisao: DivisaoDados
    ) -> None:
        """
        Registra a loss de treino e de teste a cada iteracao.

        So existe para algoritmos de boosting; os demais nao treinam por
        iteracoes e ficam apenas com a loss final.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        divisao : DivisaoDados
            Dados de treino e de teste.
        """
        loss_treino = self._avaliador.curva_loss(
            pipeline, divisao.features_treino, divisao.alvo_treino
        )
        if loss_treino is None:
            logger.info("Algoritmo sem loss por iteracao; curva nao gerada.")
            return
        loss_teste = self._avaliador.curva_loss(
            pipeline, divisao.features_teste, divisao.alvo_teste
        )
        self._registrador.registrar_serie("treino_loss_iteracao", loss_treino)
        self._registrador.registrar_serie("teste_loss_iteracao", loss_teste)
        self._registrador.registrar_figura(
            graficos.figura_curva_loss(loss_treino, loss_teste),
            "curva_loss",
        )

    def _registrar_recursos(
        self, tempo_treino: float, tempo_total: float, tamanho_modelo: float
    ) -> None:
        """
        Registra tempo, memoria e tamanho do modelo como metricas.

        Parameters
        ----------
        tempo_treino : float
            Segundos gastos so no treino do modelo.
        tempo_total : float
            Segundos gastos no fluxo todo da run.
        tamanho_modelo : float
            Tamanho do arquivo do modelo, em MB.
        """
        metricas = {
            "tempo_treino_s": tempo_treino,
            "tempo_total_s": tempo_total,
            "tamanho_modelo_mb": tamanho_modelo,
        }
        pico = pico_memoria_mb()
        if pico is not None:
            metricas["pico_memoria_mb"] = pico
        for nome, valor in metricas.items():
            logger.info("%s: %.2f", nome, valor)
        self._registrador.registrar_metricas(metricas)

    def _salvar(self, pipeline: Pipeline, divisao: DivisaoDados) -> float:
        """
        Salva uma nova versao no volume e a registra no MLflow.

        A versao do arquivo e a maior ja existente no volume mais um; o
        arquivo nunca sobrescreve uma versao anterior.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline ja treinado.
        divisao : DivisaoDados
            Dados separados; amostra do treino vira o exemplo do modelo.

        Returns
        -------
        float
            Tamanho do arquivo do modelo salvo, em MB.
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

        nome_run = f"{self._estrategia.nome_descritivo()}_v{versao_volume}"
        self._registrador.nomear_run(nome_run)
        self._registrador.definir_tags(
            {
                "versao_volume": str(versao_volume),
                "arquivo_volume": os.path.basename(caminho),
                "sha256_volume": calcular_sha256(caminho),
            }
        )
        versao_mlflow = self._registrador.registrar_modelo(
            pipeline,
            divisao.features_treino.head(LINHAS_EXEMPLO),
            versao_volume,
            self._config.model_stage,
        )
        logger.info(
            "Modelo registrado no MLflow '%s' (experimento '%s') versao %s",
            self._config.mlflow_registered_model,
            self._config.mlflow_experiment,
            versao_mlflow,
        )
        return os.path.getsize(caminho) / BYTES_POR_MB

    def _tags_run(self) -> dict[str, str]:
        """
        Reune os metadados da run: equipe, commit, timestamp, estagio e tags.

        As tags customizadas vem primeiro, para nunca sobrescreverem as
        tags do sistema. "mlflow.user" e "mlflow.source.git.commit" sao as
        tags que a interface do MLflow exibe como usuario e commit.

        Returns
        -------
        dict of str to str
            Nome e valor de cada tag.
        """
        config = self._config
        ambiente = {
            f"env.{nome}": valor for nome, valor in versoes_ambiente().items()
        }
        equipe = ", ".join(config.team)
        return {
            **config.tags_customizadas,
            "mlflow.user": equipe,
            "equipe": equipe,
            "autor": equipe,
            "estagio": config.model_stage,
            "mlflow.source.git.commit": hash_commit_git(),
            "executado_em": momento_execucao(),
            "versao_projeto": config.project_version,
            "ambiente": config.environment,
            "algoritmo": config.algoritmo,
            **ambiente,
        }

    def _registrar_entradas(self, divisao: DivisaoDados) -> None:
        """
        Registra parametros, versao do dataset e configuracao da run.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, ligados a run como datasets.
        """
        self._registrador.registrar_parametros(
            self._parametros_treino(divisao)
        )
        self._registrador.registrar_json(
            asdict(self._config), "configuracao.json"
        )
        self._registrador.registrar_json(versoes_ambiente(), "ambiente.json")
        self._registrador.definir_tags(self._tags_dataset(divisao))
        for contexto, features, alvo in (
            ("treino", divisao.features_treino, divisao.alvo_treino),
            ("teste", divisao.features_teste, divisao.alvo_teste),
        ):
            self._registrador.registrar_dataset(
                features.assign(**{self._config.target: alvo}),
                os.path.splitext(self._config.raw_file_name)[0],
                self._config.raw_file_path,
                contexto,
                self._config.target,
            )

    def _tags_dataset(self, divisao: DivisaoDados) -> dict[str, str]:
        """
        Marca a run com o tamanho e a versao do dataset usado.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, para o tamanho do dataset.

        Returns
        -------
        dict of str to str
            Total de linhas e, se existir, versao do dataset processado.
        """
        total = len(divisao.features_treino) + len(divisao.features_teste)
        tags = {"dataset_linhas": str(total)}
        caminho = self._versionador_dados.caminho_mais_recente()
        if caminho is not None:
            versao = self._versionador_dados.versao_de(caminho)
            tags["dataset_versao"] = str(versao)
        return tags

    def _parametros_treino(
        self, divisao: DivisaoDados
    ) -> dict[str, str | int | float]:
        """
        Reune os parametros do treino para registrar no MLflow.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, para os tamanhos.

        Returns
        -------
        dict of str to str or int or float
            Algoritmo, hiperparametros, configuracoes e dataset do treino.
        """
        config = self._config
        return {
            "algoritmo": config.algoritmo,
            **self._estrategia.hiperparametros(),
            "random_seed": config.random_seed,
            "test_size": config.test_size,
            "limiar": config.limiar,
            "target": config.target,
            "colunas_categoricas": ",".join(config.colunas_categoricas),
            "colunas_booleanas": ",".join(config.colunas_booleanas),
            "linhas_treino": len(divisao.features_treino),
            "linhas_teste": len(divisao.features_teste),
            "colunas_entrada": divisao.features_treino.shape[1],
            **self._parametros_dataset(),
        }

    def _parametros_dataset(self) -> dict[str, str | int]:
        """
        Identifica a versao do dataset usado: bruto e processado.

        O hash SHA-256 identifica o conteudo exato de cada arquivo, entao
        duas runs com o mesmo hash treinaram com os mesmos dados.

        Returns
        -------
        dict of str to str or int
            Hash do CSV bruto e, se existir, versao e hash do processado.
        """
        parametros: dict[str, str | int] = {
            "dataset_bruto": self._config.raw_file_name,
            "dataset_bruto_sha256": calcular_sha256(
                self._config.raw_file_path
            ),
        }
        caminho = self._versionador_dados.caminho_mais_recente()
        if caminho is not None:
            parametros["dataset_versao"] = self._versionador_dados.versao_de(
                caminho
            )
            parametros["dataset_processado"] = os.path.basename(caminho)
            parametros["dataset_processado_sha256"] = calcular_sha256(caminho)
        return parametros


ETAPAS = ("completo", "preparar_dados", "treinar")


def _ler_etapa() -> str:
    """
    Le a etapa pedida na linha de comando.

    Returns
    -------
    str
        Nome da etapa: completo (padrao), preparar_dados ou treinar.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etapa", nargs="?", choices=ETAPAS, default="completo")
    return parser.parse_args().etapa


def main() -> None:
    """Ponto de entrada: le a Config, configura o logging e roda a etapa."""
    etapa = _ler_etapa()
    config = Config.from_env()
    logging.basicConfig(level=config.log_level, format=FORMATO_LOG)
    fixar_semente(config.random_seed)
    pipeline = PipelineTreinamento(config)
    if etapa == "preparar_dados":
        pipeline.preparar_dados()
    elif etapa == "treinar":
        pipeline.treinar()
    else:
        pipeline.executar()


if __name__ == "__main__":
    main()
