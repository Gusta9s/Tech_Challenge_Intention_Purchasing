import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def aplicar_limiar(probabilidades: ArrayLike, limiar: float) -> np.ndarray:
    """
    Converte probabilidades em classes 0/1.

    Parameters
    ----------
    probabilidades : ArrayLike
        Probabilidades previstas da classe positiva.
    limiar : float
        Valor a partir do qual a classe prevista e 1.

    Returns
    -------
    np.ndarray
        Classes 0/1: 1 quando a probabilidade e maior ou igual ao limiar.
    """
    probabilidades = np.asarray(probabilidades)
    return (probabilidades >= limiar).astype(int)


class AvaliadorModelo:
    """
    Calcula e reporta as metricas de avaliacao do modelo a partir de um limiar.

    Parameters
    ----------
    limiar : float
        Limiar de decisao usado para converter probabilidades em classes.
    """

    def __init__(self, limiar: float) -> None:
        self._limiar = limiar

    def calcular_metricas(
        self, valores_reais: ArrayLike, probabilidades: ArrayLike
    ) -> dict[str, float]:
        """
        Calcula as metricas padrao e as customizadas do projeto.

        Padrao: accuracy, precision, recall, F1 e ROC-AUC. Customizadas:
        specificity, balanced_accuracy, pr_auc, mcc (Matthews) e loss
        (log loss, a entropia cruzada usada como loss de treino/teste).

        Parameters
        ----------
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.

        Returns
        -------
        dict of str to float
            Nome da metrica e seu valor.
        """
        previsoes = aplicar_limiar(probabilidades, self._limiar)

        return {
            "accuracy": accuracy_score(valores_reais, previsoes),
            "precision": precision_score(valores_reais, previsoes),
            "recall": recall_score(valores_reais, previsoes),
            "f1_score": f1_score(valores_reais, previsoes),
            "roc_auc": roc_auc_score(valores_reais, probabilidades),
            "specificity": self._especificidade(valores_reais, previsoes),
            "balanced_accuracy": balanced_accuracy_score(
                valores_reais, previsoes
            ),
            "pr_auc": average_precision_score(valores_reais, probabilidades),
            "mcc": matthews_corrcoef(valores_reais, previsoes),
            "loss": log_loss(valores_reais, probabilidades, labels=[0, 1]),
        }

    @staticmethod
    def _especificidade(
        valores_reais: ArrayLike, previsoes: ArrayLike
    ) -> float:
        """
        Calcula a especificidade: verdadeiros negativos / todos os negativos.

        Parameters
        ----------
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).
        previsoes : ArrayLike
            Classes previstas (0/1).

        Returns
        -------
        float
            Proporcao de nao compradores identificados corretamente.
        """
        negativos_corretos, falsos_positivos, _, _ = confusion_matrix(
            valores_reais, previsoes, labels=[0, 1]
        ).ravel()
        return negativos_corretos / (negativos_corretos + falsos_positivos)

    def gerar_relatorio(
        self, valores_reais: ArrayLike, probabilidades: ArrayLike
    ) -> str:
        """
        Monta o texto com a matriz de confusao e o relatorio de classificacao.

        Parameters
        ----------
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.

        Returns
        -------
        str
            Relatorio pronto para imprimir ou salvar como artefato.
        """
        previsoes = self.classes_previstas(probabilidades)
        return (
            "Matriz de confusão:\n"
            f"{confusion_matrix(valores_reais, previsoes)}\n\n"
            "Relatório de Classificação:\n"
            f"{classification_report(valores_reais, previsoes)}"
        )

    def classes_previstas(self, probabilidades: ArrayLike) -> np.ndarray:
        """
        Converte probabilidades em classes 0/1 usando o limiar do avaliador.

        Parameters
        ----------
        probabilidades : ArrayLike
            Probabilidades previstas da classe positiva.

        Returns
        -------
        np.ndarray
            Classes 0/1.
        """
        return aplicar_limiar(probabilidades, self._limiar)

    @staticmethod
    def curva_loss(
        modelo: Pipeline, features: pd.DataFrame, valores_reais: ArrayLike
    ) -> list[float] | None:
        """
        Calcula a loss apos cada iteracao de um modelo de boosting.

        Parameters
        ----------
        modelo : Pipeline
            Pipeline treinado com as etapas "preprocessador" e "modelo".
        features : pd.DataFrame
            Features no mesmo formato usado no treino.
        valores_reais : ArrayLike
            Classes verdadeiras (0/1).

        Returns
        -------
        list of float or None
            Loss por iteracao, ou None se o algoritmo nao treina por
            iteracoes (ex.: Random Forest).
        """
        estimador = modelo.named_steps["modelo"]
        if not hasattr(estimador, "staged_predict_proba"):
            return None
        transformadas = modelo.named_steps["preprocessador"].transform(
            features
        )
        return [
            log_loss(valores_reais, probabilidades, labels=[0, 1])
            for probabilidades in estimador.staged_predict_proba(transformadas)
        ]

    @staticmethod
    def importancia_features(modelo: Pipeline) -> pd.Series:
        """
        Retorna as features ordenadas da mais para a menos importante.

        Parameters
        ----------
        modelo : Pipeline
            Pipeline treinado com as etapas "preprocessador" e "modelo".

        Returns
        -------
        pd.Series
            Importancia de cada feature, em ordem decrescente.
        """
        floresta = modelo.named_steps["modelo"]
        nomes = modelo.named_steps["preprocessador"].get_feature_names_out()

        importancia = pd.Series(floresta.feature_importances_, index=nomes)
        importancia = importancia.sort_values(ascending=False)

        return importancia
