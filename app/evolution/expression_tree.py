import random
import numpy as np
import pandas as pd

from sympy import symbols
from sympy import sin
from sympy import cos
from sympy import tan
from sympy import log
from sympy import sqrt
from sympy import exp

from app.core.constants import (
    OPERATIONS,
    UNARY_OPERATIONS
)

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class ExpressionTreeGenerator:

    def __init__(
        self,
        feature_columns
    ):

        self.feature_columns = feature_columns

        self.symbols = symbols(
            feature_columns
        )

    def generate_random_expression(self):

        try:

            left = random.choice(self.symbols)

            right = random.choice(self.symbols)

            op = random.choice(OPERATIONS)

            expr = eval(
                f"left {op} right"
            )

            if random.random() > 0.5:

                unary = random.choice(
                    UNARY_OPERATIONS
                )

                expr = eval(
                    f"{unary}(expr)"
                )

            return expr

        except Exception as e:

            logger.exception(
                f"Expression generation failed: {e}"
            )

            raise

    def generate_population(
        self,
        size: int
    ):

        return [
            self.generate_random_expression()
            for _ in range(size)
        ]