import joblib
import lightgbm as lgb

from sklearn.model_selection import (
    train_test_split
)

from app.core.config import settings
from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


class ModelTrainer:

    def __init__(self):

        self.model = None

    def split_data(
        self,
        X,
        y
    ):

        return train_test_split(
            X,
            y,
            test_size=(
                1 - settings.TRAIN_SPLIT
            ),
            random_state=(
                settings.RANDOM_STATE
            )
        )

    def build_model(self):

        model = lgb.LGBMRegressor(
            n_estimators=(
                settings.N_ESTIMATORS
            ),
            learning_rate=(
                settings.LEARNING_RATE
            ),
            max_depth=(
                settings.MAX_DEPTH
            ),
            random_state=(
                settings.RANDOM_STATE
            )
        )

        return model

    def train(
        self,
        X,
        y
    ):

        logger.info(
            "Training LightGBM model"
        )

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = self.split_data(X, y)

        self.model = self.build_model()

        self.model.fit(
            X_train,
            y_train
        )

        logger.info(
            "Model training complete"
        )

        return (
            self.model,
            X_test,
            y_test
        )

    def save_model(
        self,
        path
    ):

        joblib.dump(
            self.model,
            path
        )

        logger.info(
            f"Model saved -> {path}"
        )