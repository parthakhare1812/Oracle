import os
import glob
import traceback

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import LoggerManager

from app.data.loader import DataLoader
from app.data.preprocessing import (
    Preprocessor
)
from app.data.validators import (
    DataValidator
)
from app.data.feature_store import (
    FeatureStore
)

from app.evolution.expression_tree import (
    ExpressionTreeGenerator
)
from app.evolution.population import (
    PopulationManager
)
from app.evolution.breeder import (
    Breeder
)
from app.evolution.fitness import (
    FitnessEngine
)

from app.models.forecasting import (
    ForecastEngine
)
from app.models.trainer import (
    ModelTrainer
)
from app.models.evaluator import (
    ModelEvaluator
)
from app.models.explainability import (
    ExplainabilityEngine
)

from app.visualization.evolution_logs import (
    EvolutionLogger
)
from app.visualization.tree_graph import (
    TreeGraphVisualizer
)
from app.visualization.dashboard import (
    DashboardBuilder
)

from app.utils.helpers import (
    ensure_directory,
    set_global_seed
)

from app.database.db import (
    Base,
    engine
)
from app.database.models import (
    EvolutionRun
)


logger = LoggerManager.get_logger(__name__)


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

Base.metadata.create_all(bind=engine)


# =========================================================
# OUTPUT DIRECTORIES
# =========================================================

ensure_directory(settings.OUTPUT_DIR)
ensure_directory(settings.MODEL_DIR)
ensure_directory(settings.SHAP_DIR)
ensure_directory(settings.PDP_DIR)
ensure_directory(settings.EVOLUTION_DIR)
ensure_directory("datasets")


# =========================================================
# GLOBAL SEED
# =========================================================

set_global_seed(
    settings.RANDOM_STATE
)


# =========================================================
# AUTO DATASET DISCOVERY
# =========================================================

logger.info(
    "Searching for datasets..."
)

dataset_dir = os.path.join(
    os.getcwd(),
    "datasets"
)

csv_files = glob.glob(
    os.path.join(
        dataset_dir,
        "*.csv"
    )
)

if len(csv_files) == 0:

    raise FileNotFoundError(
        (
            "No CSV dataset found.\n"
            "Place a .csv file inside:\n"
            "project-oracle/datasets/"
        )
    )

dataset_path = csv_files[0]

logger.info(
    f"Dataset Found -> {dataset_path}"
)


# =========================================================
# LOAD DATASET
# =========================================================

df = DataLoader.load_csv(
    dataset_path
)

DataValidator.validate_dataframe(df)

DataValidator.validate_target(
    df,
    settings.TARGET_COLUMN
)


# =========================================================
# FEATURE / TARGET SPLIT
# =========================================================

target = df[
    settings.TARGET_COLUMN
]

features = df.drop(
    columns=[settings.TARGET_COLUMN]
)


# =========================================================
# PREPROCESSING
# =========================================================

logger.info(
    "Starting preprocessing"
)

preprocessor = Preprocessor()

features = (
    preprocessor.clean_dataframe(
        features
    )
)

features = (
    preprocessor.fit_transform(
        features
    )
)

logger.info(
    (
        f"Preprocessing Complete | "
        f"Shape={features.shape}"
    )
)


# =========================================================
# FEATURE STORE
# =========================================================

feature_store = FeatureStore()

feature_store.save_features(
    features,
    "initial_features"
)


# =========================================================
# EVOLUTION ENGINE SETUP
# =========================================================

generator = (
    ExpressionTreeGenerator(
        feature_columns=list(
            features.columns
        )
    )
)

population_manager = (
    PopulationManager(
        generator=generator,
        size=settings.POPULATION_SIZE
    )
)

breeder = Breeder()

fitness_engine = (
    FitnessEngine()
)

forecast_engine = (
    ForecastEngine()
)

trainer = (
    ModelTrainer()
)

evaluator = (
    ModelEvaluator()
)

explainer = (
    ExplainabilityEngine()
)

evolution_logger = (
    EvolutionLogger()
)

tree_visualizer = (
    TreeGraphVisualizer()
)

dashboard_builder = (
    DashboardBuilder()
)


# =========================================================
# INITIAL POPULATION
# =========================================================

population = (
    population_manager
    .get_population()
)

logger.info(
    (
        f"Initial Population Created | "
        f"Population={len(population)}"
    )
)


# =========================================================
# GLOBAL BEST TRACKING
# =========================================================

global_best_fitness = -999999999

global_best_expression = None

global_best_model = None

generation_history = []


# =========================================================
# EVOLUTIONARY LOOP
# =========================================================

logger.info(
    "Starting Evolution Engine"
)

for generation in range(
    settings.GENERATIONS
):

    logger.info(
        "=" * 60
    )

    logger.info(
        f"GENERATION {generation}"
    )

    logger.info(
        "=" * 60
    )

    evaluated_population = []

    for idx, expression in enumerate(
        population
    ):

        try:

            logger.info(
                (
                    f"Evaluating "
                    f"Expression {idx+1}/"
                    f"{len(population)}"
                )
            )

            # =============================================
            # BUILD ENGINEERED FEATURES
            # =============================================

            engineered_df = (
                forecast_engine
                .build_feature_matrix(
                    expressions=[expression],
                    dataframe=features
                )
            )

            if engineered_df.empty:

                logger.warning(
                    "Engineered dataframe empty"
                )

                continue

            # =============================================
            # TRAIN MODEL
            # =============================================

            (
                model,
                X_test,
                y_test
            ) = trainer.train(
                engineered_df,
                target
            )

            predictions = model.predict(
                X_test
            )

            # =============================================
            # MODEL EVALUATION
            # =============================================

            metrics = (
                evaluator.evaluate(
                    model,
                    X_test,
                    y_test
                )
            )

            # =============================================
            # SHAP ANALYSIS
            # =============================================

            shap_values = (
                explainer
                .compute_shap_values(
                    model,
                    X_test
                )
            )

            shap_importance = (
                explainer
                .mean_importance(
                    shap_values
                )
            )

            # =============================================
            # FITNESS COMPUTATION
            # =============================================

            fitness_result = (
                fitness_engine
                .calculate_fitness(
                    expression=expression,
                    y_true=y_test,
                    predictions=predictions,
                    shap_values=shap_importance
                )
            )

            evaluated_population.append(
                fitness_result
            )

            # =============================================
            # SAVE GLOBAL BEST
            # =============================================

            if (
                fitness_result["fitness"]
                >
                global_best_fitness
            ):

                logger.info(
                    (
                        "NEW GLOBAL BEST "
                        "FEATURE DISCOVERED"
                    )
                )

                global_best_fitness = (
                    fitness_result["fitness"]
                )

                global_best_expression = (
                    expression
                )

                global_best_model = model

                # =========================================
                # SAVE MODEL
                # =========================================

                trainer.save_model(
                    os.path.join(
                        settings.MODEL_DIR,
                        "best_model.pkl"
                    )
                )

                # =========================================
                # SAVE SHAP
                # =========================================

                explainer.save_shap_summary(
                    shap_values=shap_values,
                    X=X_test,
                    filename=(
                        f"best_shap_gen_"
                        f"{generation}.png"
                    )
                )

                # =========================================
                # SAVE PDP
                # =========================================

                explainer.save_pdp_plot(
                    model=model,
                    X=X_test,
                    feature_index=0,
                    filename=(
                        f"best_pdp_gen_"
                        f"{generation}.png"
                    )
                )

        except Exception as e:

            logger.exception(
                (
                    f"Expression Failed -> "
                    f"{expression}"
                )
            )

            traceback.print_exc()

    # =====================================================
    # RANK POPULATION
    # =====================================================

    ranked_population = (
        fitness_engine.rank_population(
            evaluated_population
        )
    )

    if len(ranked_population) == 0:

        raise RuntimeError(
            "All expressions failed."
        )

    best_result = ranked_population[0]

    logger.info(
        (
            f"Generation Best Fitness -> "
            f"{best_result['fitness']}"
        )
    )

    logger.info(
        (
            f"Best Expression -> "
            f"{best_result['expression']}"
        )
    )

    # =====================================================
    # LOG EVOLUTION
    # =====================================================

    evolution_logger.log_generation(
        generation=generation,
        fitness=best_result["fitness"],
        expression=best_result["expression"]
    )

    generation_history.append(
        best_result
    )

    # =====================================================
    # DATABASE STORAGE
    # =====================================================

    session = Session(bind=engine)

    run = EvolutionRun(
        generation=generation,
        best_fitness=(
            best_result["fitness"]
        ),
        best_expression=(
            best_result["expression"]
        )
    )

    session.add(run)

    session.commit()

    session.close()

    # =====================================================
    # BREED NEXT GENERATION
    # =====================================================

    logger.info(
        "Breeding next generation"
    )

    population = (
        breeder.breed_next_generation(
            ranked_population=(
                ranked_population
            ),
            generator=generator,
            population_size=(
                settings.POPULATION_SIZE
            ),
            elite_size=(
                settings.ELITE_TOP_K
            ),
            mutation_rate=(
                settings.MUTATION_RATE
            )
        )
    )


# =========================================================
# EXPORT LOGS
# =========================================================

logger.info(
    "Exporting evolution logs"
)

evolution_logger.export_csv()

evolution_logger.plot_fitness_curve()


# =========================================================
# VISUALIZE EXPRESSION TREES
# =========================================================

tree_visualizer.draw_expression_graph(
    expressions=population,
    save_path=os.path.join(
        settings.EVOLUTION_DIR,
        "expression_graph.png"
    )
)


# =========================================================
# DASHBOARD
# =========================================================

dashboard_builder.fitness_dashboard(
    evolution_history=(
        evolution_logger.history
    ),
    save_path=os.path.join(
        settings.OUTPUT_DIR,
        "dashboard.html"
    )
)


# =========================================================
# FINAL RESULTS
# =========================================================

logger.info("=" * 80)

logger.info(
    "PROJECT ORACLE COMPLETE"
)

logger.info(
    f"BEST FITNESS -> {global_best_fitness}"
)

logger.info(
    (
        f"BEST EXPRESSION -> "
        f"{global_best_expression}"
    )
)

logger.info("=" * 80)