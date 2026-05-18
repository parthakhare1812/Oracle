from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class PopulationManager:

    def __init__(
        self,
        generator,
        size
    ):

        self.population = (
            generator.generate_population(size)
        )

        logger.info(
            f"Population initialized -> {size}"
        )

    def get_population(self):

        return self.population

    def set_population(
        self,
        new_population
    ):

        self.population = new_population

    def top_k(
        self,
        scored_population,
        k
    ):

        sorted_population = sorted(
            scored_population,
            key=lambda x: x[1],
            reverse=True
        )

        return sorted_population[:k]