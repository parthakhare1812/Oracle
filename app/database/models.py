from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import Float
from sqlalchemy import String
from sqlalchemy import DateTime

from datetime import datetime

from app.database.db import Base


class EvolutionRun(Base):

    __tablename__ = "evolution_runs"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    generation = Column(Integer)

    best_fitness = Column(Float)

    best_expression = Column(String)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class EngineeredFeature(Base):

    __tablename__ = "engineered_features"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    expression = Column(String)

    fitness_score = Column(Float)

    shap_score = Column(Float)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )