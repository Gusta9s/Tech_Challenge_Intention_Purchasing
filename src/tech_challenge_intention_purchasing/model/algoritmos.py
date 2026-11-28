"""Estrategias dos algoritmos de classificacao."""

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from tech_challenge_intention_purchasing.config import Config

HiperparametrosAlgoritmo = dict[str, str | int | float]


class EstrategiaAlgoritmo:
    """
    Estrategia que cria o algoritmo de classificacao do Pipeline.

    Cada algoritmo concreto define a classe do estimador, a sigla e como
    ler seus hiperparametros da Config; a semente de reproducibilidade
    vem de fora.

    Parameters
    ----------
    random_state : int
        Semente para reproducibilidade.
    hiperparametros : dict of str to str or int or float
        Hiperparametros do estimador.
    """

    _classe: type[ClassifierMixin]
    _sigla: str

    def __init__(
        self, random_state: int, hiperparametros: HiperparametrosAlgoritmo
    ) -> None:
        """Guarda a semente e os hiperparametros."""
        self._random_state = random_state
        self._hiperparametros = hiperparametros

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros do algoritmo.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.

        Returns
        -------
        dict of str to str or int or float
            Hiperparametros do estimador.
        """
        raise NotImplementedError

    def hiperparametros(self) -> HiperparametrosAlgoritmo:
        """
        Retorna os hiperparametros do algoritmo.

        Returns
        -------
        dict of str to str or int or float
            Copia dos hiperparametros usados para criar o estimador.
        """
        return dict(self._hiperparametros)

    def nome_descritivo(self) -> str:
        """
        Monta um nome curto que identifica o algoritmo e seus parametros.

        Returns
        -------
        str
            Sigla, numero de estimadores e profundidade (ex.: rf_n75_d12).
        """
        parametros = self._hiperparametros
        estimadores = parametros["n_estimators"]
        return f"{self._sigla}_n{estimadores}_d{parametros['max_depth']}"

    def criar(self) -> ClassifierMixin:
        """
        Cria um estimador novo, ainda nao treinado.

        Returns
        -------
        ClassifierMixin
            Estimador com os hiperparametros e a semente da estrategia.
        """
        return self._classe(
            **self.hiperparametros(), random_state=self._random_state
        )


class RandomForestEstrategia(EstrategiaAlgoritmo):
    """Estrategia da Random Forest."""

    _classe = RandomForestClassifier
    _sigla = "rf"

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros da Random Forest.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.

        Returns
        -------
        dict of str to str or int or float
            n_estimators, max_depth e class_weight.
        """
        return {
            "n_estimators": config.rf_n_estimators,
            "max_depth": config.rf_max_depth,
            "class_weight": config.rf_class_weight,
        }


class GradientBoostingEstrategia(EstrategiaAlgoritmo):
    """Estrategia do Gradient Boosting."""

    _classe = GradientBoostingClassifier
    _sigla = "gb"

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros do Gradient Boosting.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.

        Returns
        -------
        dict of str to str or int or float
            n_estimators, learning_rate, max_depth e subsample.
        """
        return {
            "n_estimators": config.gb_n_estimators,
            "learning_rate": config.gb_learning_rate,
            "max_depth": config.gb_max_depth,
            "subsample": config.gb_subsample,
        }


class AdaBoostEstrategia(EstrategiaAlgoritmo):
    """
    Estrategia do AdaBoost sobre arvores rasas.

    O hiperparametro max_depth define a profundidade da arvore base.
    """

    _classe = AdaBoostClassifier
    _sigla = "ada"

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros do AdaBoost.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.

        Returns
        -------
        dict of str to str or int or float
            n_estimators, learning_rate e max_depth da arvore base.
        """
        return {
            "n_estimators": config.ada_n_estimators,
            "learning_rate": config.ada_learning_rate,
            "max_depth": config.ada_max_depth,
        }

    def criar(self) -> AdaBoostClassifier:
        """
        Cria um AdaBoost novo, ainda nao treinado.

        Returns
        -------
        AdaBoostClassifier
            AdaBoost com a arvore rasa como estimador base.
        """
        parametros = self.hiperparametros()
        arvore = DecisionTreeClassifier(
            max_depth=parametros.pop("max_depth"),
            random_state=self._random_state,
        )
        return AdaBoostClassifier(
            estimator=arvore, random_state=self._random_state, **parametros
        )


ESTRATEGIAS: dict[str, type[EstrategiaAlgoritmo]] = {
    "random_forest": RandomForestEstrategia,
    "gradient_boosting": GradientBoostingEstrategia,
    "ada_boost": AdaBoostEstrategia,
}


def criar_estrategia(config: Config) -> EstrategiaAlgoritmo:
    """
    Cria a estrategia do algoritmo escolhido (ValueError se invalido).

    Parameters
    ----------
    config : Config
        Configuracoes do projeto (algoritmo, semente e hiperparametros).

    Returns
    -------
    EstrategiaAlgoritmo
        Estrategia correspondente a config.algoritmo.
    """
    classe = ESTRATEGIAS.get(config.algoritmo)
    if classe is None:
        validos = ", ".join(ESTRATEGIAS)
        raise ValueError(f"Algoritmo invalido. Use um de: {validos}.")
    hiperparametros = classe.ler_hiperparametros(config)
    return classe(config.random_seed, hiperparametros)
