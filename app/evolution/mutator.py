import random

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class Mutator:

    def mutate(
        self,
        population,
        generator,
        mutation_rate=0.3
    ):

        mutated_population = []

        for expr in population:

            if random.random() < mutation_rate:

                mutated = (
                    generator.generate_random_expression()
                )

                mutated_population.append(
                    mutated
                )

            else:

                mutated_population.append(expr)

        logger.info(
            f"Mutation Complete | Population={len(mutated_population)}"
        )

        return mutated_population