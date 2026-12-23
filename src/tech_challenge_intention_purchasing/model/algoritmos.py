"""Estrategias dos algoritmos de classificacao."""

from typing import Self
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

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
    # Modelos sensiveis a escala (regressao logistica, rede neural) pedem
    # features padronizadas; os baseados em arvores nao.
    precisa_padronizar: bool = False

    def __init__(
        self: Self,
        random_state: int,
        hiperparametros: HiperparametrosAlgoritmo,
    ) -> None:
        """
        Guarda a semente e os hiperparametros.

        Parameters
        ----------
        random_state : int
            Semente aleatoria do algoritmo.
        hiperparametros : HiperparametrosAlgoritmo
            Hiperparametros lidos da configuracao.
        """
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

    def hiperparametros(self: Self) -> HiperparametrosAlgoritmo:
        """
        Retorna os hiperparametros do algoritmo.

        Returns
        -------
        dict of str to str or int or float
            Copia dos hiperparametros usados para criar o estimador.
        """
        return dict(self._hiperparametros)

    def nome_descritivo(self: Self) -> str:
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

    def pesos_amostra(self: Self, alvo: pd.Series) -> np.ndarray | None:
        """
        Pesos por amostra usados no treino (None = todas valem o mesmo).

        Parameters
        ----------
        alvo : pd.Series
            Classes (0/1) do conjunto de treino.

        Returns
        -------
        np.ndarray or None
            Um peso por linha, ou None se o algoritmo nao usa pesos.
        """
        return None

    def criar(self: Self) -> ClassifierMixin:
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

    def criar(self: Self) -> AdaBoostClassifier:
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


class LogisticRegressionEstrategia(EstrategiaAlgoritmo):
    """Estrategia da Regressao Logistica (features padronizadas)."""

    _classe = LogisticRegression
    _sigla = "lr"
    precisa_padronizar = True

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros da Regressao Logistica.

        Parameters
        ----------
        config : Config
            Configuracoes do projeto.

        Returns
        -------
        dict of str to str or int or float
            C, class_weight ("none" = sem balanceamento), solver e max_iter.
        """
        return {
            "C": config.lr_c,
            "class_weight": config.lr_class_weight,
            "solver": config.lr_solver,
            "max_iter": config.lr_max_iter,
        }

    def nome_descritivo(self: Self) -> str:
        """
        Monta um nome curto que identifica o algoritmo e seus parametros.

        Returns
        -------
        str
            Sigla, C e balanceamento (ex.: lr_c1.0_balanced).
        """
        parametros = self._hiperparametros
        return f"{self._sigla}_c{parametros['C']}_{parametros['class_weight']}"

    def criar(self: Self) -> LogisticRegression:
        """
        Cria uma Regressao Logistica nova, ainda nao treinada.

        Returns
        -------
        LogisticRegression
            Estimador com class_weight "none" convertido para None.
        """
        parametros = self.hiperparametros()
        if parametros["class_weight"] == "none":
            parametros["class_weight"] = None
        return LogisticRegression(
            **parametros, random_state=self._random_state
        )


class MLPEstrategia(EstrategiaAlgoritmo):
    """Estrategia da rede neural MLP (features padronizadas)."""

    _classe = MLPClassifier
    _sigla = "mlp"
    precisa_padronizar = True

    @staticmethod
    def ler_hiperparametros(config: Config) -> HiperparametrosAlgoritmo:
        """
        Le da Config os hiperparametros da MLP.

        Parameters
        ----------
        config : Config
            Configuracao da aplicacao.

        Returns
        -------
        dict of str to str or int or float
            Camadas ("64,32"), ativacao, alpha, taxa, max_iter e o peso
            da classe (aplicado como sample_weight).
        """
        return {
            "class_weight": config.mlp_class_weight,
            "hidden_layer_sizes": config.mlp_hidden_layers,
            "activation": config.mlp_activation,
            "alpha": config.mlp_alpha,
            "learning_rate_init": config.mlp_learning_rate_init,
            "max_iter": config.mlp_max_iter,
        }

    def nome_descritivo(self: Self) -> str:
        """
        Monta um nome curto que identifica o algoritmo e seus parametros.

        Returns
        -------
        str
            Sigla, camadas e alpha (ex.: mlp_h64-32_a0.01).
        """
        parametros = self._hiperparametros
        camadas = str(parametros["hidden_layer_sizes"]).replace(",", "-")
        return (
            f"{self._sigla}_h{camadas}_a{parametros['alpha']}"
            f"_w{parametros['class_weight']}"
        )

    def pesos_amostra(self: Self, alvo: pd.Series) -> np.ndarray | None:
        """
        Calcula o peso de cada amostra a partir de class_weight.

        Parameters
        ----------
        alvo : pd.Series
            Valores reais da classe alvo.

        Returns
        -------
        np.ndarray or None
            None ("none"), balanceado ("balanced") ou o numero dado para
            a classe 1 e 1 para a classe 0.
        """
        peso = str(self._hiperparametros["class_weight"])
        if peso == "none":
            return None
        if peso == "balanced":
            return compute_sample_weight("balanced", alvo)
        return np.where(alvo.to_numpy() == 1, float(peso), 1.0)

    def criar(self: Self) -> MLPClassifier:
        """
        Cria uma MLP nova, ainda nao treinada.

        Returns
        -------
        MLPClassifier
            Estimador com as camadas convertidas de "64,32" para (64, 32).
        """
        parametros = self.hiperparametros()
        parametros.pop("class_weight")
        camadas = str(parametros["hidden_layer_sizes"])
        parametros["hidden_layer_sizes"] = tuple(
            int(n) for n in camadas.split(",")
        )
        return MLPClassifier(**parametros, random_state=self._random_state)


ESTRATEGIAS: dict[str, type[EstrategiaAlgoritmo]] = {
    "random_forest": RandomForestEstrategia,
    "gradient_boosting": GradientBoostingEstrategia,
    "ada_boost": AdaBoostEstrategia,
    "logistic_regression": LogisticRegressionEstrategia,
    "mlp": MLPEstrategia,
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
