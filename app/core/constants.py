from enum import Enum


class EvolutionStatus(str, Enum):

    CREATED = "CREATED"

    RUNNING = "RUNNING"

    FAILED = "FAILED"

    COMPLETED = "COMPLETED"


class FeatureType(str, Enum):

    RAW = "RAW"

    ENGINEERED = "ENGINEERED"

    MUTATED = "MUTATED"

    ELITE = "ELITE"


class ModelType(str, Enum):

    LIGHTGBM = "lightgbm"

    RANDOM_FOREST = "random_forest"

    XGBOOST = "xgboost"


OPERATIONS = [
    "+",
    "-",
    "*",
    "/"
]


UNARY_OPERATIONS = [
    "sin",
    "cos",
    "tan",
    "log",
    "sqrt",
    "exp"
]


INVALID_VALUES = [
    float("inf"),
    float("-inf")
]