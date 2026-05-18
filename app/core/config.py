import os

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


class Settings(BaseSettings):

    PROJECT_NAME: str = "Project Oracle"

    VERSION: str = "1.0.0"

    DEBUG: bool = True

    # =====================================================
    # DATASET PATH
    # =====================================================

    DATA_PATH: str = os.path.join(
        BASE_DIR,
        "datasets",
        "data.csv"
    )

    TARGET_COLUMN: str = "target"

    # =====================================================
    # TRAINING
    # =====================================================

    TRAIN_SPLIT: float = 0.8

    RANDOM_STATE: int = 42

    # =====================================================
    # EVOLUTION
    # =====================================================

    POPULATION_SIZE: int = 50

    GENERATIONS: int = 20

    MUTATION_RATE: float = 0.3

    CROSSOVER_RATE: float = 0.5

    MAX_TREE_DEPTH: int = 5

    ELITE_TOP_K: int = 10

    # =====================================================
    # MODEL
    # =====================================================

    MODEL_TYPE: str = "lightgbm"

    N_ESTIMATORS: int = 300

    LEARNING_RATE: float = 0.05

    MAX_DEPTH: int = 8

    # =====================================================
    # SHAP
    # =====================================================

    ENABLE_SHAP: bool = True

    SHAP_SAMPLE_SIZE: int = 500

    # =====================================================
    # OUTPUTS
    # =====================================================

    OUTPUT_DIR: str = os.path.join(
        BASE_DIR,
        "outputs"
    )

    MODEL_DIR: str = os.path.join(
        OUTPUT_DIR,
        "models"
    )

    SHAP_DIR: str = os.path.join(
        OUTPUT_DIR,
        "shap"
    )

    PDP_DIR: str = os.path.join(
        OUTPUT_DIR,
        "pdp"
    )

    EVOLUTION_DIR: str = os.path.join(
        OUTPUT_DIR,
        "evolution_frames"
    )

    # =====================================================
    # DATABASE
    # =====================================================

    DATABASE_URL: str = Field(
        default="sqlite:///oracle.db"
    )

    # =====================================================
    # API
    # =====================================================

    HOST: str = "0.0.0.0"

    PORT: int = 8000

    # =====================================================
    # LOGGING
    # =====================================================

    LOG_LEVEL: str = "INFO"

    class Config:

        env_file = ".env"

        case_sensitive = True


@lru_cache
def get_settings():

    return Settings()


settings = get_settings()