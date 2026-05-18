import os
import pandas as pd

from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException

from app.api.schemas import (
    HealthResponse,
    DatasetUploadResponse
)

from app.core.logger import LoggerManager
from app.core.config import settings

from app.data.loader import DataLoader
from app.data.validators import (
    DataValidator
)


logger = LoggerManager.get_logger(__name__)

router = APIRouter()


# =========================================================
# HEALTH CHECK
# =========================================================

@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="running",
        version=settings.VERSION
    )


# =========================================================
# DATASET UPLOAD
# =========================================================

@router.post(
    "/upload",
    response_model=DatasetUploadResponse
)
async def upload_dataset(
    file: UploadFile = File(...)
):

    try:

        if not file.filename.endswith(".csv"):

            raise HTTPException(
                status_code=400,
                detail="Only CSV files allowed"
            )

        os.makedirs(
            "datasets",
            exist_ok=True
        )

        file_path = (
            f"datasets/{file.filename}"
        )

        with open(
            file_path,
            "wb"
        ) as f:

            content = await file.read()

            f.write(content)

        df = DataLoader.load_csv(
            file_path
        )

        DataValidator.validate_dataframe(df)

        logger.info(
            f"Dataset uploaded -> {file.filename}"
        )

        return DatasetUploadResponse(
            filename=file.filename,
            rows=df.shape[0],
            columns=df.shape[1],
            status="success"
        )

    except Exception as e:

        logger.exception(
            f"Upload failed: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =========================================================
# DATASET INFO
# =========================================================

@router.get("/dataset/info")
def dataset_info():

    try:

        path = settings.DATA_PATH

        if not os.path.exists(path):

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        df = pd.read_csv(path)

        return {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns)
        }

    except Exception as e:

        logger.exception(
            f"Dataset info failed: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =========================================================
# LIST OUTPUT FILES
# =========================================================

@router.get("/outputs")
def list_outputs():

    try:

        outputs = {}

        base_dirs = [
            settings.MODEL_DIR,
            settings.SHAP_DIR,
            settings.PDP_DIR,
            settings.EVOLUTION_DIR
        ]

        for directory in base_dirs:

            if os.path.exists(directory):

                outputs[directory] = (
                    os.listdir(directory)
                )

            else:

                outputs[directory] = []

        return outputs

    except Exception as e:

        logger.exception(
            f"Output listing failed: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )