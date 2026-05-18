import numpy as np


class SafeMath:

    @staticmethod
    def safe_divide(a, b):

        return np.divide(
            a,
            b + 1e-9
        )

    @staticmethod
    def safe_log(x):

        return np.log(
            np.abs(x) + 1e-9
        )

    @staticmethod
    def safe_sqrt(x):

        return np.sqrt(
            np.abs(x)
        )

    @staticmethod
    def safe_exp(x):

        return np.exp(
            np.clip(x, -10, 10)
        )