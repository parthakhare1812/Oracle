import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class Preprocessor:

    def __init__(self):

        self.imputer = SimpleImputer(
            strategy="median"
        )

        self.scaler = StandardScaler()

    def clean_dataframe(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        logger.info("Cleaning dataframe")

        df = df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return df.dropna()

    def fit_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        logger.info("Running preprocessing")

        values = self.imputer.fit_transform(df)

        values = self.scaler.fit_transform(values)

        processed = pd.DataFrame(
            values,
            columns=df.columns
        )

        logger.info(
            f"Preprocessing Complete | Shape: {processed.shape}"
        )

        return processed

    def transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        values = self.imputer.transform(df)

        values = self.scaler.transform(values)

        return pd.DataFrame(
            values,
            columns=df.columns
        )