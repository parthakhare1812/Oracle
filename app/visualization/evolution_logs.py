import pandas as pd
import matplotlib.pyplot as plt

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class EvolutionLogger:

    def __init__(self):

        self.history = []

    def log_generation(
        self,
        generation,
        fitness,
        expression
    ):

        record = {
            "generation": generation,
            "fitness": fitness,
            "expression": str(expression)
        }

        self.history.append(record)

        logger.info(
            (
                f"Generation={generation} | "
                f"Fitness={fitness:.4f}"
            )
        )

    def export_csv(
        self,
        path="outputs/evolution_logs.csv"
    ):

        df = pd.DataFrame(
            self.history
        )

        df.to_csv(
            path,
            index=False
        )

        logger.info(
            f"Evolution logs exported -> {path}"
        )

    def plot_fitness_curve(
        self,
        path="outputs/fitness_curve.png"
    ):

        df = pd.DataFrame(
            self.history
        )

        plt.figure(figsize=(12, 6))

        plt.plot(
            df["generation"],
            df["fitness"]
        )

        plt.xlabel("Generation")

        plt.ylabel("Fitness")

        plt.title(
            "Evolution Fitness Curve"
        )

        plt.savefig(path)

        plt.close()

        logger.info(
            f"Fitness curve saved -> {path}"
        )