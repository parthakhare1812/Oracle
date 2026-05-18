from pydantic import BaseModel
from typing import List
from typing import Optional
from typing import Dict
from datetime import datetime


class DatasetUploadResponse(
    BaseModel
):

    filename: str

    rows: int

    columns: int

    status: str


class EvolutionRequest(
    BaseModel
):

    generations: int = 20

    population_size: int = 50

    mutation_rate: float = 0.3

    crossover_rate: float = 0.5

    target_column: str


class EvolutionResponse(
    BaseModel
):

    generation: int

    best_expression: str

    best_fitness: float

    created_at: datetime


class FeatureResponse(
    BaseModel
):

    expression: str

    fitness_score: float

    shap_score: float


class HealthResponse(
    BaseModel
):

    status: str

    version: str


class PredictionResponse(
    BaseModel
):

    predictions: List[float]


class MetricsResponse(
    BaseModel
):

    mse: float

    rmse: float

    mae: float

    r2: float


class ExplainabilityResponse(
    BaseModel
):

    shap_importance: Dict

    feature_names: List[str]