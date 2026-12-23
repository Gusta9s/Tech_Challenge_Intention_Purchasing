"""Versionamento de arquivos gerados."""

from typing import Self
import os
import re


class VersionadorArquivo:
    """
    Gera caminhos versionados para arquivos, sem sobrescrever os anteriores.

    Serve para modelos e datasets processados. Os arquivos seguem o padrao
    "<nome>_v<N>.<extensao>" (ex.: random_forest_v1.joblib). A proxima
    versao e a maior encontrada no diretorio mais um.

    Parameters
    ----------
    diretorio : str
        Diretorio onde as versoes sao guardadas.
    nome_arquivo : str
        Nome base do arquivo (ex.: random_forest.joblib).
    separador : str, default "_v"
        Texto entre o nome e o numero da versao (ex.: "-v" gera
        random_forest-v1.joblib).
    """

    def __init__(
        self: Self, diretorio: str, nome_arquivo: str, separador: str = "_v"
    ) -> None:
        """
        Monta o padrao de nome das versoes do arquivo.

        Parameters
        ----------
        diretorio : str
            Pasta onde as versoes do arquivo ficam.
        nome_arquivo : str
            Nome base do arquivo versionado.
        separador : str
            Separador entre o nome e o numero da versao.
        """
        self._diretorio = diretorio
        self._separador = separador
        self._nome, self._extensao = os.path.splitext(nome_arquivo)
        self._padrao = re.compile(
            rf"^{re.escape(self._nome)}{re.escape(separador)}(\d+)"
            rf"{re.escape(self._extensao)}$"
        )

    def _versoes_existentes(self: Self) -> list[int]:
        """
        Lista as versoes ja salvas no diretorio.

        Returns
        -------
        list of int
            Numeros de versao encontrados (vazio se nao houver nenhuma).
        """
        if not os.path.isdir(self._diretorio):
            return []
        correspondencias = (
            self._padrao.match(arquivo)
            for arquivo in os.listdir(self._diretorio)
        )
        return [int(m.group(1)) for m in correspondencias if m]

    def _caminho(self: Self, versao: int) -> str:
        """
        Monta o caminho do arquivo de uma versao.

        Parameters
        ----------
        versao : int
            Numero da versao.

        Returns
        -------
        str
            Caminho completo do arquivo dessa versao.
        """
        return os.path.join(
            self._diretorio,
            f"{self._nome}{self._separador}{versao}{self._extensao}",
        )

    def versao_de(self: Self, caminho: str) -> int:
        """
        Extrai o numero da versao do nome de um arquivo versionado.

        Parameters
        ----------
        caminho : str
            Caminho de um arquivo no padrao "<nome><separador><N>.<extensao>".

        Returns
        -------
        int
            Numero da versao do arquivo.
        """
        return int(self._casar(caminho).group(1))

    def _casar(self: Self, caminho: str) -> re.Match:
        """
        Aplica o padrao de versao ao nome (ValueError se nao seguir).

        Parameters
        ----------
        caminho : str
            Caminho de um arquivo versionado.

        Returns
        -------
        re.Match
            Correspondencia com o numero da versao no grupo 1.
        """
        correspondencia = self._padrao.match(os.path.basename(caminho))
        if correspondencia is None:
            raise ValueError(f"'{caminho}' nao e um modelo versionado.")
        return correspondencia

    def caminho_mais_recente(self: Self) -> str | None:
        """
        Retorna o caminho da versao mais recente.

        Returns
        -------
        str or None
            Caminho da maior versao, ou None se nao houver modelo salvo.
        """
        versoes = self._versoes_existentes()
        return self._caminho(max(versoes)) if versoes else None

    def reservar_proxima_versao(self: Self) -> str:
        """
        Reserva o arquivo da proxima versao e retorna o seu caminho.

        O arquivo e criado de forma exclusiva: execucoes simultaneas nao
        disputam a mesma versao.

        Returns
        -------
        str
            Caminho do arquivo reservado para a nova versao.
        """
        os.makedirs(self._diretorio, exist_ok=True)
        versao = max(self._versoes_existentes(), default=0) + 1
        while not self._criar_exclusivo(self._caminho(versao)):
            versao += 1
        return self._caminho(versao)

    @staticmethod
    def _criar_exclusivo(caminho: str) -> bool:
        """
        Cria o arquivo vazio, sem nunca sobrescrever um existente.

        Parameters
        ----------
        caminho : str
            Caminho do arquivo a criar.

        Returns
        -------
        bool
            True se criou; False se o arquivo ja existia.
        """
        try:
            os.close(os.open(caminho, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return False
        return True
