import random

from app.core.logger import LoggerManager

from app.evolution.crossover import (
    CrossoverEngine
)

from app.evolution.mutator import (
    Mutator
)


logger = LoggerManager.get_logger(__name__)


class Breeder:

    """
    Responsible for creating
    next generation populations.
    """

    def __init__(self):

        self.crossover_engine = (
            CrossoverEngine()
        )

        self.mutator = Mutator()

    def select_elites(
        self,
        ranked_population,
        elite_size
    ):

        elites = ranked_population[
            :elite_size
        ]

        logger.info(
            f"Elite selection complete | Top={elite_size}"
        )

        return elites

    def breed_next_generation(
        self,
        ranked_population,
        generator,
        population_size,
        elite_size=10,
        mutation_rate=0.3
    ):

        elites = self.select_elites(
            ranked_population,
            elite_size
        )

        elite_expressions = [
            elite["expression"]
            for elite in elites
        ]

        offspring = (
            self.crossover_engine.batch_crossover(
                parents=elite_expressions,
                offspring_size=(
                    population_size
                    - elite_size
                )
            )
        )

        offspring = self.mutator.mutate(
            population=offspring,
            generator=generator,
            mutation_rate=mutation_rate
        )

        next_generation = (
            elite_expressions
            + offspring
        )

        logger.info(
            (
                f"Next generation created | "
                f"Population={len(next_generation)}"
            )
        )

        return next_generation