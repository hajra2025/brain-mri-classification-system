import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import PurePosixPath

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from .config import CORS_ORIGINS, MODEL_NAME, MODEL_VERSION
from .database import Prediction, SessionLocal, init_db
from .inference import model_service
from .schemas import HistoryOut, PredictionOut
from .validation import read_valid_image

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    try:
        init_db()
    except SQLAlchemyError:
        log.exception("Database unavailable at startup")
    yield


app = FastAPI(title="Brain MRI Classification API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
def database_error(request: Request, exc: SQLAlchemyError):
    log.error("Database error: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Database unavailable."})


@app.get("/api/v1/health")
def health():
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1 FROM predictions LIMIT 1"))
        database = True
    except SQLAlchemyError:
        database = False
    return {
        "status": "ok" if model_service.loaded and database else "degraded",
        "model_loaded": model_service.loaded,
        "database_connected": database,
    }


@app.post("/api/v1/predictions", response_model=PredictionOut, status_code=201)
def create_prediction(file: UploadFile = File(...)):
    if not model_service.loaded:
        raise HTTPException(503, "Model is not available.")
    data = read_valid_image(file)
    try:
        scores = model_service.predict(data)
    except Exception:
        log.exception("Inference failed")
        raise HTTPException(500, "Prediction failed.")

    best = max(scores, key=scores.get)
    filename = PurePosixPath((file.filename or "image").replace("\\", "/")).name
    record = Prediction(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        filename=filename[:255],
        predicted_class=best,
        confidence=scores[best],
        scores=scores,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )
    result = PredictionOut.model_validate(record)
    try:
        with SessionLocal() as db:
            db.add(record)
            db.commit()
    except SQLAlchemyError:
        log.exception("Could not save prediction")
        result.saved = False
    return result


@app.get("/api/v1/predictions", response_model=HistoryOut)
def list_predictions(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)
):
    with SessionLocal() as db:
        total = db.scalar(select(func.count()).select_from(Prediction))
        items = db.scalars(
            select(Prediction)
            .order_by(Prediction.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
    return HistoryOut(total=total, items=items)


@app.get("/api/v1/predictions/{prediction_id}", response_model=PredictionOut)
def get_prediction(prediction_id: uuid.UUID):
    with SessionLocal() as db:
        record = db.get(Prediction, str(prediction_id))
    if record is None:
        raise HTTPException(404, "Prediction not found.")
    return record
