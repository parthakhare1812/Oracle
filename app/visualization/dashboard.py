import plotly.express as px
import pandas as pd

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class DashboardBuilder:

    def fitness_dashboard(
        self,
        evolution_history,
        save_path
    ):

        df = pd.DataFrame(
            evolution_history
        )

        fig = px.line(
            df,
            x="generation",
            y="fitness",
            title="Evolution Fitness Dashboard"
        )

        fig.write_html(
            save_path
        )

        logger.info(
            f"Dashboard saved -> {save_path}"
        )