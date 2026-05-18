import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error
)

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class FitnessEngine:

    """
    Multi-objective fitness engine.

    Fitness Components:
    -------------------
    1. Prediction Performance
    2. SHAP Importance
    3. Complexity Penalty
    4. Stability Bonus
    """

    def __init__(
        self,
        complexity_penalty=0.01
    ):

        self.complexity_penalty = (
            complexity_penalty
        )

    def calculate_metrics(
        self,
        y_true,
        predictions
    ):

        mse = mean_squared_error(
            y_true,
            predictions
        )

        rmse = np.sqrt(mse)

        mae = mean_absolute_error(
            y_true,
            predictions
        )

        r2 = r2_score(
            y_true,
            predictions
        )

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        }

    def expression_complexity(
        self,
        expression
    ):

        expression_str = str(expression)

        operators = [
            "+",
            "-",
            "*",
            "/",
            "sin",
            "cos",
            "tan",
            "log",
            "sqrt",
            "exp"
        ]

        complexity = 0

        for op in operators:
            complexity += expression_str.count(op)

        return complexity

    def calculate_fitness(
        self,
        expression,
        y_true,
        predictions,
        shap_values
    ):

        metrics = self.calculate_metrics(
            y_true,
            predictions
        )

        shap_score = float(
            np.mean(np.abs(shap_values))
        )

        complexity = (
            self.expression_complexity(
                expression
            )
        )

        prediction_score = (
            metrics["r2"] * 100
        ) - metrics["rmse"]

        complexity_penalty = (
            complexity *
            self.complexity_penalty
        )

        final_fitness = (
            prediction_score
            + shap_score
            - complexity_penalty
        )

        logger.info(
            (
                f"Fitness Calculated | "
                f"Expr={expression} | "
                f"Fitness={final_fitness:.4f}"
            )
        )

        return {
            "expression": str(expression),
            "fitness": float(final_fitness),
            "metrics": metrics,
            "shap_score": shap_score,
            "complexity": complexity
        }

    def rank_population(
        self,
        evaluated_population
    ):

        ranked = sorted(
            evaluated_population,
            key=lambda x: x["fitness"],
            reverse=True
        )

        logger.info(
            f"Population Ranked | Size={len(ranked)}"
        )

        return ranked