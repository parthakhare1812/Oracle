import networkx as nx
import matplotlib.pyplot as plt

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class TreeGraphVisualizer:

    def draw_expression_graph(
        self,
        expressions,
        save_path=None
    ):

        graph = nx.Graph()

        previous = None

        for idx, expr in enumerate(
            expressions
        ):

            node = str(expr)

            graph.add_node(node)

            if previous:

                graph.add_edge(
                    previous,
                    node
                )

            previous = node

        plt.figure(figsize=(15, 10))

        pos = nx.spring_layout(graph)

        nx.draw(
            graph,
            pos,
            with_labels=True,
            node_size=3000,
            font_size=8
        )

        if save_path:

            plt.savefig(save_path)

            logger.info(
                (
                    f"Expression graph saved "
                    f"-> {save_path}"
                )
            )

        plt.close()