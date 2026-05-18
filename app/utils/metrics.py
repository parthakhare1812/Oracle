import numpy as np


class MetricsUtility:

    @staticmethod
    def sharpe_ratio(
        returns,
        risk_free_rate=0
    ):

        excess_returns = (
            returns - risk_free_rate
        )

        return (
            np.mean(excess_returns)
            /
            (
                np.std(excess_returns)
                + 1e-9
            )
        )

    @staticmethod
    def directional_accuracy(
        y_true,
        predictions
    ):

        true_direction = np.sign(
            np.diff(y_true)
        )

        pred_direction = np.sign(
            np.diff(predictions)
        )

        return np.mean(
            true_direction
            ==
            pred_direction
        )