import os
import random
import numpy as np

from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


def ensure_directory(path):

    os.makedirs(
        path,
        exist_ok=True
    )


def set_global_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    logger.info(
        f"Global seed set -> {seed}"
    )