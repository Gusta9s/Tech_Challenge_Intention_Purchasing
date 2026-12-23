"""Tags, parametros e descricoes registrados no MLflow."""

import os
from typing import NamedTuple, Self

from tech_challenge_intention_purchasing.config import Config
from tech_challenge_intention_purchasing.extract_data.divisao import (
    DivisaoDados,
)
from tech_challenge_intention_purchasing.model.algoritmos import (
    EstrategiaAlgoritmo,
)
from tech_challenge_intention_purchasing.model.rastreabilidade import (
    ModeloSerializado,
    calcular_sha256,
    hash_commit_git,
    momento_execucao,
    pico_memoria_mb,
    recursos_computacionais,
    requisitos_modelo,
    versoes_ambiente,
)
from tech_challenge_intention_purchasing.model.registrador import (
    MetadadosVersao,
)
from tech_challenge_intention_purchasing.model.versionamento import (
    VersionadorArquivo,
)

Parametros = dict[str, str | int | float]
MODELO_INFRA = (
    "{base} | Medido no treino: {cpus} CPU(s), limite de memoria "
    "{memoria_limite_mb} MB, pico de memoria {pico:.0f} MB, treino em "
    "{tempo:.1f} s, modelo com {tamanho:.2f} MB."
)


class ResumoModelo(NamedTuple):
    """Dados de um modelo treinado usados nos metadados da sua versao."""

    metricas: dict[str, float]
    modelo: ModeloSerializado
    segundos: float
    run_id: str


class MontadorMetadados:
    """
    Monta tags, parametros e descricoes registrados no MLflow.

    Parameters
    ----------
    config : Config
        Configuracoes do projeto.
    estrategia : EstrategiaAlgoritmo
        Estrategia do algoritmo treinado.
    versionador_dados : VersionadorArquivo
        Versionador dos datasets processados.
    """

    def __init__(
        self: Self,
        config: Config,
        estrategia: EstrategiaAlgoritmo,
        versionador_dados: VersionadorArquivo,
    ) -> None:
        """
        Guarda a Config, a estrategia e o versionador de dados.

        Parameters
        ----------
        config : Config
            Configuracao da aplicacao.
        estrategia : EstrategiaAlgoritmo
            Estrategia do algoritmo escolhido.
        versionador_dados : VersionadorArquivo
            Versionador do arquivo de dados.
        """
        self._config = config
        self._estrategia = estrategia
        self._versionador_dados = versionador_dados

    def tags_run(self: Self) -> dict[str, str]:
        """
        Reune os metadados da run: equipe, commit, timestamp e tags.

        As tags customizadas vem primeiro, para nunca sobrescreverem as
        tags do sistema.

        Returns
        -------
        dict of str to str
            Nome e valor de cada tag.
        """
        return {
            **self._config.tags_customizadas,
            **self._tags_equipe(),
            **self._tags_execucao(),
            **self._tags_ambiente(),
        }

    def _tags_equipe(self: Self) -> dict[str, str]:
        """
        Monta as tags de autoria (a UI do MLflow exibe mlflow.user).

        Returns
        -------
        dict of str to str
        """
        equipe = ", ".join(self._config.team)
        return {"mlflow.user": equipe, "equipe": equipe, "autor": equipe}

    def _tags_execucao(self: Self) -> dict[str, str]:
        """
        Monta as tags de commit (exibida pela UI), data, versao e ambiente.

        Returns
        -------
        dict of str to str
        """
        config = self._config
        return {
            "mlflow.source.git.commit": hash_commit_git(),
            "executado_em": momento_execucao(),
            "versao_projeto": config.project_version,
            "ambiente": config.environment,
            "algoritmo": config.algoritmo,
        }

    @staticmethod
    def _tags_ambiente() -> dict[str, str]:
        """
        Monta as tags com versoes das bibliotecas e recursos (env.*).

        Returns
        -------
        dict of str to str
        """
        return {f"env.{k}": v for k, v in versoes_ambiente().items()}

    def tags_dataset(self: Self, divisao: DivisaoDados) -> dict[str, str]:
        """
        Marca a run com o tamanho e a versao do dataset usado.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, para o tamanho do dataset.

        Returns
        -------
        dict of str to str
        """
        total = len(divisao.treino.features) + len(divisao.teste.features)
        tags = {"dataset_linhas": str(total)}
        processado = self._dataset_processado()
        if processado is not None:
            tags["dataset_versao"] = str(processado[1])
        return tags

    def _dataset_processado(self: Self) -> tuple[str, int] | None:
        """
        Localiza a versao mais recente do dataset processado.

        Returns
        -------
        tuple of (str, int) or None
            Caminho e numero da versao, ou None se nao houver nenhuma.
        """
        caminho = self._versionador_dados.caminho_mais_recente()
        if caminho is None:
            return None
        return caminho, self._versionador_dados.versao_de(caminho)

    def parametros_treino(self: Self, divisao: DivisaoDados) -> Parametros:
        """
        Reune os parametros do treino para registrar no MLflow.

        Parameters
        ----------
        divisao : DivisaoDados
            Dados de treino e de teste, para os tamanhos.

        Returns
        -------
        dict of str to str or int or float
        """
        return {
            "algoritmo": self._config.algoritmo,
            **self._estrategia.hiperparametros(),
            **self._parametros_config(),
            **self._parametros_tamanho(divisao),
            **self.parametros_dataset(),
        }

    def _parametros_config(self: Self) -> Parametros:
        """
        Le da Config os parametros gerais do treino.

        Returns
        -------
        dict of str to str or int or float
        """
        config = self._config
        return {
            "random_seed": config.random_seed,
            "test_size": config.test_size,
            "limiar": config.limiar,
            "target": config.target,
            "colunas_categoricas": ",".join(config.colunas_categoricas),
            "colunas_booleanas": ",".join(config.colunas_booleanas),
        }

    @staticmethod
    def _parametros_tamanho(divisao: DivisaoDados) -> Parametros:
        """
        Mede o tamanho dos conjuntos de treino e de teste.

        Parameters
        ----------
        divisao : DivisaoDados

        Returns
        -------
        dict of str to str or int or float
        """
        return {
            "linhas_treino": len(divisao.treino.features),
            "linhas_teste": len(divisao.teste.features),
            "colunas_entrada": divisao.treino.features.shape[1],
        }

    def parametros_dataset(self: Self) -> Parametros:
        """
        Identifica a versao do dataset usado: bruto e processado.

        O SHA-256 identifica o conteudo exato de cada arquivo.

        Returns
        -------
        dict of str to str or int or float
        """
        config = self._config
        parametros: Parametros = {
            "dataset_bruto": config.raw_file_name,
            "dataset_bruto_sha256": calcular_sha256(config.raw_file_path),
        }
        processado = self._dataset_processado()
        if processado is not None:
            parametros |= self._parametros_processado(*processado)
        return parametros

    @staticmethod
    def _parametros_processado(caminho: str, versao: int) -> Parametros:
        """
        Identifica o dataset processado: versao, arquivo e hash.

        Parameters
        ----------
        caminho : str
        versao : int

        Returns
        -------
        dict of str to str or int or float
        """
        return {
            "dataset_versao": versao,
            "dataset_processado": os.path.basename(caminho),
            "dataset_processado_sha256": calcular_sha256(caminho),
        }

    def infraestrutura(
        self: Self, tamanho_mb: float, tempo_treino: float
    ) -> str:
        """
        Descreve a infraestrutura necessaria, com o que foi medido.

        Parameters
        ----------
        tamanho_mb : float
        tempo_treino : float

        Returns
        -------
        str
        """
        return MODELO_INFRA.format(
            base=self._config.model_infra_requirements,
            pico=pico_memoria_mb() or 0,
            tempo=tempo_treino,
            tamanho=tamanho_mb,
            **recursos_computacionais(),
        )

    def versao(self: Self, resumo: ResumoModelo) -> MetadadosVersao:
        """
        Monta a descricao e as tags de uma versao do modelo.

        Parameters
        ----------
        resumo : ResumoModelo
            Metricas, modelo serializado, tempo de treino e run.

        Returns
        -------
        MetadadosVersao
        """
        infra = self.infraestrutura(resumo.modelo.tamanho_mb, resumo.segundos)
        return MetadadosVersao(
            self._descricao(resumo, infra), self._tags_modelo(resumo, infra)
        )

    def _descricao(self: Self, resumo: ResumoModelo, infra: str) -> str:
        """
        Descreve a versao: treino, casos de uso, limitacoes e infra.

        Parameters
        ----------
        resumo : ResumoModelo
        infra : str

        Returns
        -------
        str
        """
        config = self._config
        return (
            f"{self._descricao_treino(resumo.metricas)}"
            f"\n\nCasos de uso: {config.model_use_cases}"
            f"\n\nLimitacoes conhecidas: {config.model_limitations}"
            f"\n\nRequisitos de infraestrutura: {infra}"
        )

    def _descricao_treino(self: Self, metricas: dict[str, float]) -> str:
        """
        Resume o treino: algoritmo, dataset, hiperparametros e acuracia.

        Parameters
        ----------
        metricas : dict of str to float

        Returns
        -------
        str
        """
        dataset = self.parametros_dataset()
        return (
            f"{self._config.algoritmo} ({self._estrategia.nome_descritivo()})"
            f" treinado com o dataset '{dataset['dataset_bruto']}' (sha256 "
            f"{str(dataset['dataset_bruto_sha256'])[:12]}); hiperparametros: "
            f"{self._estrategia.hiperparametros()}; acuracia no teste: "
            f"{metricas['teste_accuracy']:.4f}."
        )

    def _tags_modelo(
        self: Self, resumo: ResumoModelo, infra: str
    ) -> dict[str, str]:
        """
        Reune as tags da versao (as customizadas vem primeiro).

        Parameters
        ----------
        resumo : ResumoModelo
        infra : str

        Returns
        -------
        dict of str to str
        """
        return {
            **self._config.tags_customizadas,
            **self._tags_metricas(resumo.metricas),
            **self._tags_documentacao(infra),
            **self._tags_origem(resumo),
            **self._tags_registro(),
        }

    @staticmethod
    def _tags_metricas(metricas: dict[str, float]) -> dict[str, str]:
        """
        Transforma as metricas em tags metrica.<nome>.

        Parameters
        ----------
        metricas : dict of str to float

        Returns
        -------
        dict of str to str
        """
        return {f"metrica.{n}": f"{v:.4f}" for n, v in metricas.items()}

    def _tags_documentacao(self: Self, infra: str) -> dict[str, str]:
        """
        Monta as tags de dependencias, casos de uso e limitacoes.

        Parameters
        ----------
        infra : str
            Requisitos de infraestrutura da versao.

        Returns
        -------
        dict of str to str
        """
        config = self._config
        return {
            "dependencias": ", ".join(requisitos_modelo()),
            "casos_de_uso": config.model_use_cases,
            "limitacoes_conhecidas": config.model_limitations,
            "requisitos_infraestrutura": infra,
        }

    def _tags_origem(self: Self, resumo: ResumoModelo) -> dict[str, str]:
        """
        Monta as tags de origem: algoritmo, run, equipe e hash do modelo.

        Parameters
        ----------
        resumo : ResumoModelo

        Returns
        -------
        dict of str to str
        """
        return {
            "algoritmo": self._config.algoritmo,
            "run_id": resumo.run_id,
            "equipe": ", ".join(self._config.team),
            "sha256_modelo": resumo.modelo.sha256,
        }

    def _tags_registro(self: Self) -> dict[str, str]:
        """
        Monta as tags do registro: commit, autor do registro e data.

        Returns
        -------
        dict of str to str
        """
        return {
            "git_commit": hash_commit_git(),
            "registrado_por": self._config.registry_author,
            "executado_em": momento_execucao(),
        }
