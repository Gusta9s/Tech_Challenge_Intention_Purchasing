"""Promocao de modelos entre os estagios do Model Registry."""

import logging
from collections.abc import Callable
from typing import NamedTuple, Self

from tech_challenge_intention_purchasing.model.rastreabilidade import (
    momento_execucao,
)
from tech_challenge_intention_purchasing.model.registro import (
    ARCHIVED,
    ESTAGIOS_COM_ALIAS,
    PRODUCTION,
    REJEITADO,
    SEM_ESTAGIO,
    STAGING,
    TAG_ANOTACAO,
    TAG_APROVADO_EM,
    TAG_APROVADO_POR,
    TAG_AUTOR,
    TAG_ESTAGIO,
    TAG_HISTORICO,
    RegistroModelos,
)

logger = logging.getLogger(__name__)

AcuraciaDe = Callable[[str], float]


class Candidato(NamedTuple):
    """Versao do modelo e a acuracia usada para valida-la."""

    versao: str
    acuracia: float


class Decisao(NamedTuple):
    """Transicao decidida: estagio de origem, de destino e o motivo."""

    origem: str
    destino: str
    anotacao: str


class PassoPromocao(NamedTuple):
    """
    Regra de um passo de promocao (estrategia de decisao por estagio).

    Attributes
    ----------
    origem : str
        Estagio em que a versao precisa estar.
    destino : str
        Estagio para onde ela vai se for aprovada.
    minimo : float
        Acuracia que ela precisa superar.
    perdedor : str
        Estagio de quem perde para a versao que ja ocupa o destino.
    """

    origem: str
    destino: str
    minimo: float
    perdedor: str

    def decidir(
        self: Self, candidato: Candidato, ocupante: Candidato | None
    ) -> Decisao:
        """
        Decide o estagio do candidato frente ao minimo e ao ocupante.

        Parameters
        ----------
        candidato : Candidato
        ocupante : Candidato or None

        Returns
        -------
        Decisao
        """
        if candidato.acuracia <= self.minimo:
            return Decisao(self.origem, REJEITADO, self._criterio(candidato))
        if ocupante and ocupante.acuracia >= candidato.acuracia:
            return self._perdeu(candidato, ocupante)
        return Decisao(self.origem, self.destino, self._criterio(candidato))

    def _criterio(self: Self, candidato: Candidato) -> str:
        """
        Escreve a anotacao do criterio de acuracia minima.

        Parameters
        ----------
        candidato : Candidato

        Returns
        -------
        str
        """
        aprovada = candidato.acuracia > self.minimo
        resultado = "Aprovada" if aprovada else "Reprovada"
        return (
            f"{resultado} para {self.destino}: acuracia "
            f"{candidato.acuracia:.4f} (criterio > {self.minimo:.2f})."
        )

    def _perdeu(
        self: Self, candidato: Candidato, ocupante: Candidato
    ) -> Decisao:
        """
        Monta a decisao de quem nao supera a versao do destino.

        Parameters
        ----------
        candidato : Candidato
        ocupante : Candidato

        Returns
        -------
        Decisao
        """
        motivo = (
            f"Nao promovida a {self.destino}: a versao {ocupante.versao} da "
            f"ultima execucao tem acuracia {ocupante.acuracia:.4f}, maior ou "
            f"igual a {candidato.acuracia:.4f}; ela foi mantida."
        )
        return Decisao(self.origem, self.perdedor, motivo)


class PromotorModelo:
    """
    Promove os modelos do Model Registry entre os estagios, por acuracia.

    A cada novo modelo registrado, o mesmo passo (avancar_estagio) roda
    duas vezes, nesta ordem:

    1. O novo modelo: sem estagio -> staging.
    2. O modelo que ja estava em staging: staging -> production, com o
       production anterior indo para archived.

    Em cada passo a versao precisa superar a acuracia minima do destino e
    ser melhor que a versao da ultima execucao que ja o ocupa; se nao
    superar o minimo e rejeitada, e se nao superar a ocupante fica so
    registrada (rejeitada ao tentar staging, archived ao tentar production).
    Sem versao no destino a comparacao e pulada. Se nao ha nenhum modelo em
    staging nem em production, o modelo atual e a propria referencia do
    passo 2. Cada transicao grava estagio, autor, anotacao e historico.

    Parameters
    ----------
    registro : RegistroModelos
        Acesso ao Model Registry.
    autor : str
        Autor das transicoes (usuario da aplicacao).
    acuracia_staging : float
        Acuracia que o modelo precisa superar para ir a staging.
    acuracia_producao : float
        Acuracia que o modelo precisa superar para ir a production.
    acuracia_de : AcuraciaDe
        Obtem a acuracia de uma versao ja registrada.
    """

    def __init__(
        self: Self,
        registro: RegistroModelos,
        autor: str,
        acuracia_staging: float,
        acuracia_producao: float,
        acuracia_de: AcuraciaDe,
    ) -> None:
        """
        Define o registro, o autor, os criterios e a fonte de acuracia.

        Parameters
        ----------
        registro : RegistroModelos
            Registro de modelos do MLflow.
        autor : str
            Autor registrado nas anotacoes de promocao.
        acuracia_staging : float
            Acuracia do modelo em staging.
        acuracia_producao : float
            Acuracia do modelo em production.
        acuracia_de : AcuraciaDe
            Funcao que devolve a acuracia de uma versao.
        """
        self.registro = registro
        self._autor = autor
        self._acuracia_de = acuracia_de
        self._passos = {
            SEM_ESTAGIO: PassoPromocao(
                SEM_ESTAGIO, STAGING, acuracia_staging, REJEITADO
            ),
            STAGING: PassoPromocao(
                STAGING, PRODUCTION, acuracia_producao, ARCHIVED
            ),
        }

    def executar(self: Self, versao_nova: str, acuracia_nova: float) -> str:
        """
        Valida o novo modelo e o que ja estava em staging, nesta ordem.

        Parameters
        ----------
        versao_nova : str
        acuracia_nova : float

        Returns
        -------
        str
            Estagio final da versao nova.
        """
        novo = Candidato(versao_nova, acuracia_nova)
        referencia = self._referencia_staging(versao_nova)
        self.avancar_estagio(novo)
        if referencia is not None:
            self.avancar_estagio(self._candidato(referencia, novo))
        return self.registro.estagio(versao_nova)

    def avancar_estagio(self: Self, candidato: Candidato) -> str:
        """
        Leva o candidato ao proximo estagio se ele merecer a promocao.

        Parameters
        ----------
        candidato : Candidato

        Returns
        -------
        str
        """
        estagio = self.registro.estagio(candidato.versao)
        passo = self._passos.get(estagio)
        if passo is None:
            return estagio
        ocupante = self._ocupante(candidato, passo.destino)
        decisao = passo.decidir(candidato, ocupante)
        self._transicionar(candidato.versao, decisao)
        return decisao.destino

    def _referencia_staging(self: Self, versao_nova: str) -> str | None:
        """
        Escolhe o modelo que passara por staging -> production.

        Parameters
        ----------
        versao_nova : str
            Versao recem-registrada.

        Returns
        -------
        str or None
            O de staging; a nova se nao ha staging nem production.
        """
        em_staging = self.registro.versao_do_alias(STAGING)
        if em_staging is None and not self.registro.versao_do_alias(
            PRODUCTION
        ):
            return versao_nova
        return em_staging

    def _candidato(self: Self, versao: str, novo: Candidato) -> Candidato:
        """
        Monta o candidato de uma versao, reavaliando-a se nao for a nova.

        Parameters
        ----------
        versao : str
        novo : Candidato

        Returns
        -------
        Candidato
        """
        if versao == novo.versao:
            return novo
        return Candidato(versao, self._acuracia_de(versao))

    def _ocupante(
        self: Self, candidato: Candidato, destino: str
    ) -> Candidato | None:
        """
        Busca a versao que ja ocupa o estagio de destino.

        Parameters
        ----------
        candidato : Candidato
        destino : str

        Returns
        -------
        Candidato or None
        """
        versao = self.registro.versao_do_alias(destino)
        if versao is None or versao == candidato.versao:
            return None
        return Candidato(versao, self._acuracia_de(versao))

    def _transicionar(self: Self, versao: str, decisao: Decisao) -> None:
        """
        Move uma versao para o estagio decidido e registra a transicao.

        Parameters
        ----------
        versao : str
        decisao : Decisao
        """
        if decisao.destino == PRODUCTION:
            self._arquivar_producao_atual(versao)
        self.registro.soltar_alias(versao, decisao.origem)
        self.registro.definir_alias(versao, decisao.destino)
        self.registro.gravar_tags(versao, self._tags(versao, decisao))
        logger.info("v%s: %s", versao, self._linha(decisao))

    def _arquivar_producao_atual(self: Self, substituta: str) -> None:
        """
        Manda o modelo em production para archived, mantendo o historico.

        Parameters
        ----------
        substituta : str
            Versao que vai ocupar o lugar de production.
        """
        atual = self.registro.versao_do_alias(PRODUCTION)
        if atual is not None and atual != substituta:
            motivo = f"Substituida pela versao {substituta} em production."
            self._transicionar(atual, Decisao(PRODUCTION, ARCHIVED, motivo))

    def _linha(self: Self, decisao: Decisao) -> str:
        """
        Escreve a linha de historico de uma transicao.

        Parameters
        ----------
        decisao : Decisao

        Returns
        -------
        str
        """
        return (
            f"{momento_execucao()} | {decisao.origem} -> {decisao.destino} | "
            f"autor={self._autor} | {decisao.anotacao}"
        )

    def _tags(self: Self, versao: str, decisao: Decisao) -> dict[str, str]:
        """
        Monta as tags de uma transicao: estagio, autor, nota e historico.

        Parameters
        ----------
        versao : str
        decisao : Decisao

        Returns
        -------
        dict of str to str
        """
        historico = self._historico(versao, decisao)
        return {**self._tags_estagio(decisao), TAG_HISTORICO: historico}

    def _tags_estagio(self: Self, decisao: Decisao) -> dict[str, str]:
        """
        Monta as tags de estagio, autor, anotacao e (se aprovada) aprovacao.

        Parameters
        ----------
        decisao : Decisao

        Returns
        -------
        dict of str to str
        """
        tags = {
            TAG_ESTAGIO: decisao.destino,
            TAG_AUTOR: self._autor,
            f"{TAG_ANOTACAO}{decisao.destino}": decisao.anotacao,
        }
        if decisao.destino in ESTAGIOS_COM_ALIAS:
            tags |= self._aprovacao()
        return tags

    def _aprovacao(self: Self) -> dict[str, str]:
        """
        Monta as tags de aprovacao: quem aprovou e quando.

        Returns
        -------
        dict of str to str
        """
        return {
            TAG_APROVADO_POR: self._autor,
            TAG_APROVADO_EM: momento_execucao(),
        }

    def _historico(self: Self, versao: str, decisao: Decisao) -> str:
        """
        Acrescenta a transicao ao historico ja gravado na versao.

        Parameters
        ----------
        versao : str
        decisao : Decisao

        Returns
        -------
        str
        """
        anterior = self.registro.tags(versao).get(TAG_HISTORICO)
        return "\n".join(filter(None, (anterior, self._linha(decisao))))
