import os
import shap
import matplotlib.pyplot as plt

from sklearn.inspection import (
    PartialDependenceDisplay
)

from app.core.logger import LoggerManager
from app.core.config import settings


logger = LoggerManager.get_logger(__name__)


class ExplainabilityEngine:

    def __init__(self):

        self.explainer = None

    def compute_shap_values(
        self,
        model,
        X
    ):

        logger.info(
            "Computing SHAP values"
        )

        self.explainer = (
            shap.Explainer(model)
        )

        shap_values = (
            self.explainer(X)
        )

        return shap_values

    def mean_importance(
        self,
        shap_values
    ):

        return abs(
            shap_values.values
        ).mean(axis=0)

    def save_shap_summary(
        self,
        shap_values,
        X,
        filename="shap_summary.png"
    ):

        os.makedirs(
            settings.SHAP_DIR,
            exist_ok=True
        )

        path = (
            f"{settings.SHAP_DIR}/"
            f"{filename}"
        )

        shap.summary_plot(
            shap_values,
            X,
            show=False
        )

        plt.savefig(
            path,
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            f"SHAP summary saved -> {path}"
        )

    def save_pdp_plot(
        self,
        model,
        X,
        feature_index=0,
        filename="pdp_plot.png"
    ):

        os.makedirs(
            settings.PDP_DIR,
            exist_ok=True
        )

        path = (
            f"{settings.PDP_DIR}/"
            f"{filename}"
        )

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        PartialDependenceDisplay.from_estimator(
            model,
            X,
            [feature_index],
            ax=ax
        )

        plt.savefig(
            path,
            bbox_inches="tight"
        )

        plt.close()

        logger.info(
            f"PDP plot saved -> {path}"
        )