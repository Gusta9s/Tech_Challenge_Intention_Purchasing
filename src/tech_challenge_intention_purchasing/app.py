"""Ponto de entrada: preparo de dados, treino, registro e promocao."""

from typing import Self
import argparse
import json
import logging
import os
from dataclasses import asdict

import joblib
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.extract_data.data_loader import (
    CarregadorDados,
)
from tech_challenge_intention_purchasing.extract_data.divisao import (
    Amostra,
    DivisaoDados,
    Divisor,
)
from tech_challenge_intention_purchasing.metrics.evaluator import (
    AvaliadorModelo,
    prefixar,
)
from tech_challenge_intention_purchasing.metrics.relatorio import (
    RegistroAvaliacao,
    ResultadoTreino,
)
from tech_challenge_intention_purchasing.model.algoritmos import (
    criar_estrategia,
)
from tech_challenge_intention_purchasing.model.metadados import (
    MontadorMetadados,
    ResumoModelo,
)
from tech_challenge_intention_purchasing.model.promotor import PromotorModelo
from tech_challenge_intention_purchasing.model.rastreabilidade import (
    Cronometro,
    fixar_semente,
    pico_memoria_mb,
    requisitos_modelo,
    serializar_modelo,
    versoes_ambiente,
)
from tech_challenge_intention_purchasing.model.registrador import (
    FORMATO_LOG,
    Dataset,
    ModeloParaRegistro,
    RegistradorMlflow,
)
from tech_challenge_intention_purchasing.model.registro import (
    RegistroModelos,
)
from tech_challenge_intention_purchasing.model.trainer import Treinador
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)
from tech_challenge_intention_purchasing.preprocessing.preprocessor import (
    Preprocessador,
)

logger = logging.getLogger(__name__)

LINHAS_EXEMPLO = 5
ETAPAS = ("completo", "preparar_dados", "treinar")


class PipelineTreinamento:
    """
    Orquestra o fluxo completo de treino.

    Carrega os dados, separa treino/teste, treina, avalia, registra o modelo
    no Model Registry e valida a sua promocao entre os estagios.

    Parameters
    ----------
    config : Config
        Configuracoes do projeto.
    """

    def __init__(self: Self, config: Config) -> None:
        """
        Cria os componentes de dados, de modelo e de MLflow.

        Parameters
        ----------
        config : Config
            Configuracao da aplicacao.
        """
        self._config = config
        self._criar_componentes_de_dados(config)
        self._criar_componentes_de_modelo(config)
        self._criar_componentes_de_mlflow(config)

    def _criar_componentes_de_dados(self: Self, config: Config) -> None:
        """Cria o preprocessador, o divisor e os versionadores.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.
        """
        self._preprocessador = Preprocessador(
            config.target, config.colunas_categoricas, config.colunas_booleanas
        )
        self._divisor = Divisor(config.test_size, config.random_seed)
        self._versionador_dados = VersionadorArquivo(
            config.data_processed_dir, config.processed_file_name
        )
        self._versionador_modelo = VersionadorArquivo(
            config.models_dir,
            f"{config.mlflow_registered_model_name}.joblib",
            separador="-v",
        )

    def _criar_componentes_de_modelo(self: Self, config: Config) -> None:
        """
        Cria a estrategia do algoritmo, o treinador e o avaliador.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.
        """
        self._estrategia = criar_estrategia(config)
        self._treinador = Treinador(self._preprocessador, self._estrategia)
        self._avaliador = AvaliadorModelo(config.limiar)

    def _criar_componentes_de_mlflow(self: Self, config: Config) -> None:
        """
        Cria o registrador, o registro de modelos e os metadados.

        Parameters
        ----------
        config : Config
        """
        nome = config.mlflow_registered_model_name
        self._registrador = RegistradorMlflow(
            config.mlflow_tracking_uri,
            config.mlflow_experiment,
            nome,
            config.model_description,
        )
        self._registro = RegistroModelos(config.mlflow_tracking_uri, nome)
        self._avaliacao = RegistroAvaliacao(self._registrador, self._avaliador)
        self._metadados = MontadorMetadados(
            config, self._estrategia, self._versionador_dados
        )

    def executar(self: Self) -> dict[str, float]:
        """
        Roda o fluxo completo: prepara os dados e treina o modelo.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste (prefixos treino_ e teste_).
        """
        self.preparar_dados()
        return self.treinar()

    def preparar_dados(self: Self) -> None:
        """Etapa de dados: carrega o CSV bruto e salva o dataset processado."""
        amostra = self._carregar_amostra()
        processado = self._preprocessador.gerar_dataset_processado(amostra)
        caminho = self._versionador_dados.reservar_proxima_versao()
        processado.to_csv(caminho, index=False)
        logger.info("Dataset processado salvo em %s", caminho)

    def treinar(self: Self) -> dict[str, float]:
        """
        Etapa de modelo: treina, avalia, registra e promove no MLflow.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste (prefixos treino_ e teste_).
        """
        divisao = self._divisor.dividir(self._carregar_amostra())
        with self._registrador.iniciar_run(self._metadados.tags_run()):
            metricas = self._executar_run(divisao)
        self._salvar_metricas(metricas)
        return metricas

    def _executar_run(self: Self, divisao: DivisaoDados) -> dict[str, float]:
        """
        Roda as etapas do treino dentro da run aberta e mede o tempo.

        Parameters
        ----------
        divisao : DivisaoDados

        Returns
        -------
        dict of str to float
        """
        with Cronometro() as total:
            self._logar_configuracao()
            self._registrar_entradas(divisao)
            resultado = self._treinar(divisao)
            metricas = self._avaliar(resultado)
            self._registrar_modelo(resultado, metricas)
        self._registrar_recursos(resultado, total.segundos)
        return metricas

    def _logar_configuracao(self: Self) -> None:
        """Registra no log o algoritmo e o modelo do Model Registry."""
        logger.info(
            "Algoritmo selecionado: %s | hiperparametros: %s",
            self._config.algoritmo,
            self._estrategia.hiperparametros(),
        )
        logger.info(
            "MLflow: experimento '%s', modelo '%s'",
            self._config.mlflow_experiment,
            self._registro.nome_modelo,
        )

    def _carregar_amostra(self: Self) -> Amostra:
        """
        Carrega o CSV bruto e separa features e target.

        Returns
        -------
        Amostra
            Features e target do dataset completo.
        """
        logger.info("Carregando dados de %s", self._config.raw_file_path)
        dados = CarregadorDados(self._config.raw_file_path).carregar()
        return self._preprocessador.separar_features_target(dados)

    def _salvar_metricas(self: Self, metricas: dict[str, float]) -> None:
        """
        Grava as metricas do treino em JSON (metrica rastreada pelo DVC).

        Parameters
        ----------
        metricas : dict of str to float
            Metricas de treino e de teste.
        """
        caminho = self._config.metrics_file
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        with open(caminho, "w", encoding="utf-8") as arquivo:
            json.dump(metricas, arquivo, indent=2)
        logger.info("Metricas salvas em %s", caminho)

    def _registrar_entradas(self: Self, divisao: DivisaoDados) -> None:
        """
        Registra parametros, versao do dataset, configuracao e ambiente.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, ligados a run como datasets.
        """
        meta = self._metadados
        self._registrador.registrar_parametros(meta.parametros_treino(divisao))
        self._registrador.registrar_json(
            asdict(self._config), "configuracao.json"
        )
        self._registrador.registrar_json(versoes_ambiente(), "ambiente.json")
        self._registrador.definir_tags(meta.tags_dataset(divisao))
        self._registrar_datasets(divisao)

    def _registrar_datasets(self: Self, divisao: DivisaoDados) -> None:
        """
        Liga os conjuntos de treino e de teste a run como datasets.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste.
        """
        for contexto, amostra in (
            ("treino", divisao.treino),
            ("teste", divisao.teste),
        ):
            self._registrador.registrar_dataset(
                self._dataset(amostra), contexto
            )

    def _dataset(self: Self, amostra: Amostra) -> Dataset:
        """
        Monta o dataset (com a coluna alvo) a ser ligado a run.

        Parameters
        ----------
        amostra : Amostra
            Features e target de um conjunto.

        Returns
        -------
        Dataset
            Dados, nome, origem e coluna alvo.
        """
        config = self._config
        dados = amostra.features.assign(**{config.target: amostra.alvo})
        nome = os.path.splitext(config.raw_file_name)[0]
        return Dataset(dados, nome, config.raw_file_path, config.target)

    def _treinar(self: Self, divisao: DivisaoDados) -> ResultadoTreino:
        """
        Treina o modelo, mede o tempo e serializa o resultado.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste.

        Returns
        -------
        ResultadoTreino
        """
        logger.info("Treinando com %d linhas", len(divisao.treino.features))
        with Cronometro() as relogio:
            pipeline = self._treinador.treinar(divisao.treino)
        serializado = serializar_modelo(pipeline)
        return ResultadoTreino(
            pipeline, divisao, relogio.segundos, serializado
        )

    def _avaliar(self: Self, resultado: ResultadoTreino) -> dict[str, float]:
        """
        Avalia treino e teste e registra metricas e artefatos no MLflow.

        Parameters
        ----------
        resultado : ResultadoTreino
            Pipeline treinado e dados de treino e de teste.

        Returns
        -------
        dict of str to float
            Metricas de treino e de teste, com prefixo.
        """
        divisao = resultado.divisao
        treino = self._metricas_de("treino_", divisao.treino)
        teste = self._metricas_de("teste_", divisao.teste)
        self._registrador.registrar_metricas({**treino, **teste})
        self._avaliacao.registrar(resultado)
        return {**treino, **teste}

    def _metricas_de(
        self: Self, prefixo: str, amostra: Amostra
    ) -> dict[str, float]:
        """
        Calcula as metricas de um conjunto, prefixadas, e as registra no log.

        Parameters
        ----------
        prefixo : str
        amostra : Amostra

        Returns
        -------
        dict of str to float
        """
        probs = self._treinador.prever_proba(amostra.features)
        metricas = self._avaliador.calcular_metricas(amostra.alvo, probs)
        prefixadas = prefixar(prefixo, metricas)
        for nome, valor in prefixadas.items():
            logger.info("%s: %.4f", nome, valor)
        return prefixadas

    def _registrar_modelo(
        self: Self, resultado: ResultadoTreino, metricas: dict[str, float]
    ) -> None:
        """
        Registra o modelo no Model Registry e valida sua promocao.

        Parameters
        ----------
        resultado : ResultadoTreino
        metricas : dict of str to float
        """
        resumo = self._resumir(resultado, metricas)
        modelo = self._para_registro(resultado)
        meta = self._metadados.versao(resumo)
        versao = self._registrador.registrar_modelo(modelo, meta)
        self._salvar_modelo_local(resultado.pipeline)
        self._promover(versao, resultado)

    def _salvar_modelo_local(self: Self, pipeline: Pipeline) -> str:
        """
        Salva a copia local do modelo em <modelo>-v<N>.joblib.

        A versao e a maior da pasta mais um (nunca sobrescreve); a fonte
        oficial do modelo continua sendo o Model Registry.

        Parameters
        ----------
        pipeline : Pipeline
            Pipeline treinado (preprocessador e modelo).

        Returns
        -------
        str
            Caminho do arquivo salvo.
        """
        caminho = self._versionador_modelo.reservar_proxima_versao()
        joblib.dump(pipeline, caminho)
        logger.info("Modelo salvo localmente em %s", caminho)
        return caminho

    def _resumir(
        self: Self, resultado: ResultadoTreino, metricas: dict[str, float]
    ) -> ResumoModelo:
        """
        Reune metricas, modelo serializado, tempo de treino e run.

        Parameters
        ----------
        resultado : ResultadoTreino
        metricas : dict of str to float

        Returns
        -------
        ResumoModelo
        """
        run_id = self._registrador.run_id()
        return ResumoModelo(
            metricas, resultado.serializado, resultado.segundos, run_id
        )

    def _para_registro(
        self: Self, resultado: ResultadoTreino
    ) -> ModeloParaRegistro:
        """
        Prepara o pipeline, o exemplo de entrada e os requisitos pip.

        Parameters
        ----------
        resultado : ResultadoTreino
            Pipeline treinado e dados de treino e de teste.

        Returns
        -------
        ModeloParaRegistro
        """
        exemplo = resultado.divisao.treino.features.head(LINHAS_EXEMPLO)
        return ModeloParaRegistro(
            resultado.pipeline, exemplo, requisitos_modelo()
        )

    def _promover(self: Self, versao: str, resultado: ResultadoTreino) -> None:
        """
        Nomeia a run, valida a promocao do modelo e marca o estagio.

        Parameters
        ----------
        versao : str
            Versao recem-registrada no Model Registry.
        resultado : ResultadoTreino
            Pipeline treinado e dados de treino e de teste.
        """
        nome = f"{self._estrategia.nome_descritivo()}_v{versao}"
        self._registrador.nomear_run(nome)
        promotor = self._criar_promotor(resultado.divisao)
        promotor.executar(versao, promotor.registro.acuracia(versao))
        tags = {"versao_modelo": versao, **self._tags_estagio(versao)}
        self._registrador.definir_tags(tags)

    def _tags_estagio(self: Self, versao: str) -> dict[str, str]:
        """
        Le o estagio da versao e a sua anotacao para marcar a run.

        Parameters
        ----------
        versao : str
            Versao do modelo no Model Registry.

        Returns
        -------
        dict of str to str
        """
        return {
            "estagio": self._registro.estagio(versao),
            "anotacao_estagio": self._registro.anotacao(versao),
        }

    def _criar_promotor(self: Self, divisao: DivisaoDados) -> PromotorModelo:
        """
        Cria o promotor que revalida versoes nos dados de teste atuais.

        Parameters
        ----------
        divisao : DivisaoDados

        Returns
        -------
        PromotorModelo
        """
        config = self._config
        return PromotorModelo(
            self._registro,
            config.registry_author,
            config.min_accuracy_staging,
            config.min_accuracy_production,
            lambda versao: self._reavaliar(versao, divisao),
        )

    def _reavaliar(self: Self, versao: str, divisao: DivisaoDados) -> float:
        """
        Calcula de novo a acuracia de uma versao ja registrada.

        Parameters
        ----------
        versao : str
            Versao do modelo no Model Registry.
        divisao : DivisaoDados
            Dados separados; so o conjunto de teste e usado.

        Returns
        -------
        float
        """
        nome = self._registro.nome_modelo
        modelo = self._registrador.carregar_modelo(nome, versao)
        probs = modelo.predict_proba(divisao.teste.features)[:, 1]
        previstas = self._avaliador.classes_previstas(probs)
        return accuracy_score(divisao.teste.alvo, previstas)

    def _registrar_recursos(
        self: Self, resultado: ResultadoTreino, total: float
    ) -> None:
        """
        Registra tempos, tamanho do modelo e pico de memoria.

        Parameters
        ----------
        resultado : ResultadoTreino
        total : float
        """
        metricas = {
            "tempo_treino_s": resultado.segundos,
            "tempo_total_s": total,
            "tamanho_modelo_mb": resultado.serializado.tamanho_mb,
        }
        if (pico := pico_memoria_mb()) is not None:
            metricas["pico_memoria_mb"] = pico
        logger.info("Tempo, tamanho e memoria: %s", metricas)
        self._registrador.registrar_metricas(metricas)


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
    acoes = {
        "preparar_dados": pipeline.preparar_dados,
        "treinar": pipeline.treinar,
        "completo": pipeline.executar,
    }
    acoes[etapa]()


if __name__ == "__main__":
    main()
