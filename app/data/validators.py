import pandas as pd

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class DataValidator:

    @staticmethod
    def validate_dataframe(
        df: pd.DataFrame
    ):

        if df.empty:

            raise ValueError(
                "Dataset is empty"
            )

        logger.info(
            f"Validation Passed | Rows={len(df)}"
        )

    @staticmethod
    def validate_target(
        df: pd.DataFrame,
        target_column: str
    ):

        if target_column not in df.columns:

            raise ValueError(
                f"Target column '{target_column}' not found"
            )

        logger.info(
            f"Target column validated -> {target_column}"
        )