import random

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class CrossoverEngine:

    """
    Genetic crossover engine.

    Combines two parent expressions
    into a child expression.
    """

    def __init__(self):

        pass

    def crossover(
        self,
        parent_a,
        parent_b
    ):

        try:

            operation = random.choice(
                [
                    "+",
                    "-",
                    "*",
                    "/"
                ]
            )

            child = eval(
                f"({parent_a}) "
                f"{operation} "
                f"({parent_b})"
            )

            logger.info(
                (
                    f"Crossover Success | "
                    f"{parent_a} x {parent_b}"
                )
            )

            return child

        except Exception as e:

            logger.exception(
                f"Crossover failed: {e}"
            )

            return parent_a

    def batch_crossover(
        self,
        parents,
        offspring_size
    ):

        children = []

        while len(children) < offspring_size:

            parent_a = random.choice(parents)

            parent_b = random.choice(parents)

            if str(parent_a) == str(parent_b):
                continue

            child = self.crossover(
                parent_a,
                parent_b
            )

            children.append(child)

        logger.info(
            (
                f"Batch crossover complete | "
                f"Children={len(children)}"
            )
        )

        return children