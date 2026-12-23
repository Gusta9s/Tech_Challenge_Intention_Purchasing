"""Acesso a versoes, aliases e tags do Model Registry."""

from typing import Self
from mlflow import MlflowClient
from mlflow.entities.model_registry import RegisteredModel
from mlflow.exceptions import MlflowException

STAGING = "staging"
PRODUCTION = "production"
ARCHIVED = "archived"
REJEITADO = "rejeitado"
SEM_ESTAGIO = "sem_estagio"
ESTAGIOS_COM_ALIAS = (STAGING, PRODUCTION)
MODELO_INEXISTENTE = "RESOURCE_DOES_NOT_EXIST"

TAG_ESTAGIO = "estagio"
TAG_HISTORICO = "historico_transicoes"
TAG_AUTOR = "autor_transicao"
TAG_ACURACIA = "metrica.teste_accuracy"
TAG_ANOTACAO = "anotacao_"
TAG_APROVADO_POR = "aprovado_por"
TAG_APROVADO_EM = "aprovado_em"


class RegistroModelos:
    """
    Acessa versoes, aliases e tags de um modelo no Model Registry.

    Um alias aponta para uma unica versao, o que garante no maximo um
    modelo em staging e um em production.

    Parameters
    ----------
    tracking_uri : str
        Endereco do servidor MLflow (tracking e Model Registry).
    nome_modelo : str
        Nome do modelo no Model Registry.
    """

    def __init__(self: Self, tracking_uri: str, nome_modelo: str) -> None:
        """
        Conecta ao Model Registry do MLflow.

        Parameters
        ----------
        tracking_uri : str
            URI do servidor MLflow.
        nome_modelo : str
            Nome do modelo no Model Registry.
        """
        self._cliente = MlflowClient(tracking_uri, tracking_uri)
        self.nome_modelo = nome_modelo

    def versao_do_alias(self: Self, alias: str) -> str | None:
        """
        Busca a versao que ocupa um alias (staging ou production).

        Parameters
        ----------
        alias : str
            Alias do Model Registry.

        Returns
        -------
        str or None
            Versao, ou None se o alias (ou o modelo) nao existir.
        """
        modelo = self._modelo_registrado()
        versao = modelo.aliases.get(alias) if modelo else None
        return None if versao is None else str(versao)

    def _modelo_registrado(self: Self) -> RegisteredModel | None:
        """
        Busca o modelo registrado.

        Returns
        -------
        RegisteredModel or None
            O modelo, ou None se ainda nao existir no Model Registry.
        """
        try:
            return self._cliente.get_registered_model(self.nome_modelo)
        except MlflowException as erro:
            if erro.error_code != MODELO_INEXISTENTE:
                raise
            return None

    def tags(self: Self, versao: str) -> dict[str, str]:
        """
        Le as tags de uma versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.

        Returns
        -------
        dict of str to str
            Nome e valor de cada tag.
        """
        return self._cliente.get_model_version(self.nome_modelo, versao).tags

    def estagio(self: Self, versao: str) -> str:
        """
        Le o estagio atual de uma versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.

        Returns
        -------
        str
            Estagio gravado na tag, ou sem_estagio.
        """
        return self.tags(versao).get(TAG_ESTAGIO, SEM_ESTAGIO)

    def acuracia(self: Self, versao: str) -> float:
        """
        Le a acuracia no teste gravada na versao durante o treino.

        Parameters
        ----------
        versao : str
            Versao do modelo.

        Returns
        -------
        float
            Acuracia registrada.
        """
        return float(self.tags(versao)[TAG_ACURACIA])

    def anotacao(self: Self, versao: str) -> str:
        """
        Le a anotacao da ultima transicao de uma versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.

        Returns
        -------
        str
            Anotacao de aprovacao ou rejeicao do estagio atual.
        """
        chave = f"{TAG_ANOTACAO}{self.estagio(versao)}"
        return self.tags(versao).get(chave, "")

    def soltar_alias(self: Self, versao: str, estagio: str) -> None:
        """
        Libera o alias do estagio se ele ainda apontar para a versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.
        estagio : str
            Estagio de origem da versao.
        """
        if self.versao_do_alias(estagio) == versao:
            self._cliente.delete_registered_model_alias(
                self.nome_modelo, estagio
            )

    def definir_alias(self: Self, versao: str, estagio: str) -> None:
        """
        Faz o alias do estagio apontar para a versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.
        estagio : str
            Estagio de destino (so staging e production tem alias).
        """
        if estagio in ESTAGIOS_COM_ALIAS:
            self._cliente.set_registered_model_alias(
                self.nome_modelo, estagio, versao
            )

    def gravar_tags(self: Self, versao: str, tags: dict[str, str]) -> None:
        """
        Grava tags em uma versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.
        tags : dict of str to str
            Nome e valor de cada tag.
        """
        for chave, valor in tags.items():
            self._cliente.set_model_version_tag(
                self.nome_modelo, versao, chave, valor
            )

    def descrever_modelo(self: Self, descricao: str) -> None:
        """
        Grava a descricao do modelo registrado.

        Parameters
        ----------
        descricao : str
            Descricao valida para todas as versoes.
        """
        self._cliente.update_registered_model(
            self.nome_modelo, description=descricao
        )

    def descrever_versao(self: Self, versao: str, descricao: str) -> None:
        """
        Grava a descricao de uma versao.

        Parameters
        ----------
        versao : str
            Versao do modelo.
        descricao : str
            Descricao da versao.
        """
        self._cliente.update_model_version(
            self.nome_modelo, versao, description=descricao
        )
