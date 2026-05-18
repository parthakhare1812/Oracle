import uvicorn

from fastapi import FastAPI

from app.api.routes import router

from app.core.config import settings
from app.core.logger import LoggerManager


logger = LoggerManager.get_logger(__name__)


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION
)

app.include_router(router)


@app.get("/")
def root():

    return {
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "running"
    }


if __name__ == "__main__":

    logger.info(
        "Starting Oracle API Server"
    )

    uvicorn.run(
        "run_api:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True
    )