import pandas as pd

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class DataLoader:

    @staticmethod
    def load_csv(path: str) -> pd.DataFrame:

        try:

            logger.info(f"Loading dataset from {path}")

            df = pd.read_csv(path)

            logger.info(
                f"Dataset Loaded | Shape: {df.shape}"
            )

            return df

        except Exception as e:

            logger.exception(
                f"Failed loading dataset: {e}"
            )

            raise

    @staticmethod
    def save_dataframe(
        df: pd.DataFrame,
        path: str
    ):

        try:

            df.to_csv(path, index=False)

            logger.info(f"Saved dataframe -> {path}")

        except Exception as e:

            logger.exception(
                f"Failed saving dataframe: {e}"
            )

            raise