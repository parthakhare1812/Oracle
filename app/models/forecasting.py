import pandas as pd
import numpy as np

from sympy import lambdify

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class ForecastEngine:

    """
    Converts symbolic expressions
    into numerical engineered features.
    """

    def __init__(self):

        pass

    def generate_feature(
        self,
        expression,
        dataframe
    ):

        try:

            variables = sorted(
                expression.free_symbols,
                key=lambda x: str(x)
            )

            func = lambdify(
                variables,
                expression,
                modules=["numpy"]
            )

            inputs = [
                dataframe[str(v)].values
                for v in variables
            ]

            values = func(*inputs)

            values = np.nan_to_num(
                values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            return values

        except Exception as e:

            logger.exception(
                (
                    f"Feature generation failed "
                    f"for {expression}: {e}"
                )
            )

            return np.zeros(len(dataframe))

    def build_feature_matrix(
        self,
        expressions,
        dataframe
    ):

        logger.info(
            "Building feature matrix"
        )

        feature_data = {}

        for idx, expr in enumerate(
            expressions
        ):

            feature_name = (
                f"feature_{idx}"
            )

            feature_data[
                feature_name
            ] = self.generate_feature(
                expr,
                dataframe
            )

        engineered_df = pd.DataFrame(
            feature_data
        )

        logger.info(
            (
                f"Feature matrix built | "
                f"Shape={engineered_df.shape}"
            )
        )

        return engineered_df