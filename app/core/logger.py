import os
import logging
from logging.handlers import RotatingFileHandler

from app.core.config import settings


LOG_DIR = "logs"

os.makedirs(LOG_DIR, exist_ok=True)


class LoggerManager:

    _initialized = False

    @staticmethod
    def setup_logger():

        if LoggerManager._initialized:
            return

        formatter = logging.Formatter(
            (
                "[%(asctime)s] "
                "[%(levelname)s] "
                "[%(name)s] "
                "%(message)s"
            )
        )

        file_handler = RotatingFileHandler(
            filename=f"{LOG_DIR}/oracle.log",
            maxBytes=10_000_000,
            backupCount=5
        )

        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler()

        stream_handler.setFormatter(formatter)

        logging.basicConfig(
            level=settings.LOG_LEVEL,
            handlers=[
                file_handler,
                stream_handler
            ]
        )

        LoggerManager._initialized = True

    @staticmethod
    def get_logger(name: str):

        LoggerManager.setup_logger()

        return logging.getLogger(name)