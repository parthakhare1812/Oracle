import os
import joblib
import pandas as pd

from datetime import datetime

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class FeatureStore:

    BASE_DIR = "outputs/feature_store"

    def __init__(self):

        os.makedirs(
            self.BASE_DIR,
            exist_ok=True
        )

    def save_features(
        self,
        df: pd.DataFrame,
        name: str
    ):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        path = (
            f"{self.BASE_DIR}/"
            f"{name}_{timestamp}.pkl"
        )

        joblib.dump(df, path)

        logger.info(
            f"Feature store saved -> {path}"
        )

        return path

    def load_features(
        self,
        path: str
    ):

        logger.info(
            f"Loading feature store -> {path}"
        )

        return joblib.load(path)