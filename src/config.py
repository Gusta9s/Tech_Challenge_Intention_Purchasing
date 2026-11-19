import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """
    Configuracoes do projeto. Os padroes ficam aqui; from_env() permite
    sobrescrever alguns deles pelo arquivo .env.
    """

    random_seed: int = 42
    models_dir: str = "models/"
    n_estimators: int = 75
    max_depth: int = 12
    class_weight: str = "balanced"
    test_size: float = 0.2
    limiar: float = 0.4
    target: str = "Revenue"
    colunas_categoricas: tuple[str, ...] = ("Month", "VisitorType")
    colunas_booleanas: tuple[str, ...] = ("Weekend",)
    data_raw_dir: str = "data/raw"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Config:
        """Cria a Config lendo o .env; o que nao estiver la usa o padrao."""
        load_dotenv()
        return cls(
            random_seed=int(os.getenv("RANDOM_SEED", cls.random_seed)),
            models_dir=os.getenv("MODELS_DIR", cls.models_dir),
            limiar=float(os.getenv("LIMIAR", cls.limiar)),
            data_raw_dir=os.getenv("DATA_RAW_DIR", cls.data_raw_dir),
            log_level=os.getenv("LOG_LEVEL", cls.log_level),
        )

    @property
    def model_path(self) -> str:
        """Caminho completo do arquivo do modelo treinado."""
        return os.path.join(self.models_dir, "random_forest.joblib")

    @property
    def raw_file_path(self) -> str:
        """Caminho completo do CSV com os dados brutos."""
        return os.path.join(self.data_raw_dir, "online_shoppers_intention.csv")
