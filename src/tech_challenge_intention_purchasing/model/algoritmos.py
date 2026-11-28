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

    Cada algoritmo concreto define apenas a classe do estimador; os
    hiperparametros e a semente de reproducibilidade vem de fora (Config).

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
        self._random_state = random_state
        self._hiperparametros = hiperparametros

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
        Monta um nome curto que identifica o algoritmo e seus hiperparametros.

        Returns
        -------
        str
            Sigla, numero de estimadores e profundidade (ex.: rf_n75_d12).
        """
        parametros = self._hiperparametros
        return (
            f"{self._sigla}_n{parametros['n_estimators']}"
            f"_d{parametros['max_depth']}"
        )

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


class GradientBoostingEstrategia(EstrategiaAlgoritmo):
    """Estrategia do Gradient Boosting."""

    _classe = GradientBoostingClassifier
    _sigla = "gb"


class AdaBoostEstrategia(EstrategiaAlgoritmo):
    """
    Estrategia do AdaBoost sobre arvores rasas.

    O hiperparametro max_depth define a profundidade da arvore base.
    """

    _classe = AdaBoostClassifier
    _sigla = "ada"

    def criar(self) -> AdaBoostClassifier:
        """
        Cria um AdaBoost novo, ainda nao treinado.

        Returns
        -------
        AdaBoostClassifier
            AdaBoost com a arvore rasa como estimador base.
        """
        parametros = self.hiperparametros()
        arvore_base = DecisionTreeClassifier(
            max_depth=parametros.pop("max_depth"),
            random_state=self._random_state,
        )
        return AdaBoostClassifier(
            estimator=arvore_base,
            random_state=self._random_state,
            **parametros,
        )


def criar_estrategia(config: Config) -> EstrategiaAlgoritmo:
    """
    Cria a estrategia do algoritmo escolhido na Config.

    Parameters
    ----------
    config : Config
        Configuracoes do projeto (algoritmo, semente e hiperparametros).

    Returns
    -------
    EstrategiaAlgoritmo
        Estrategia correspondente a config.algoritmo.

    Raises
    ------
    ValueError
        Se o algoritmo nao for um dos suportados.
    """
    estrategias = {
        "random_forest": (
            RandomForestEstrategia,
            {
                "n_estimators": config.rf_n_estimators,
                "max_depth": config.rf_max_depth,
                "class_weight": config.rf_class_weight,
            },
        ),
        "gradient_boosting": (
            GradientBoostingEstrategia,
            {
                "n_estimators": config.gb_n_estimators,
                "learning_rate": config.gb_learning_rate,
                "max_depth": config.gb_max_depth,
                "subsample": config.gb_subsample,
            },
        ),
        "ada_boost": (
            AdaBoostEstrategia,
            {
                "n_estimators": config.ada_n_estimators,
                "learning_rate": config.ada_learning_rate,
                "max_depth": config.ada_max_depth,
            },
        ),
    }
    if config.algoritmo not in estrategias:
        raise ValueError(
            f"Algoritmo '{config.algoritmo}' invalido. "
            f"Use um de: {', '.join(estrategias)}."
        )
    classe, hiperparametros = estrategias[config.algoritmo]
    return classe(config.random_seed, hiperparametros)
