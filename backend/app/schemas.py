from datetime import datetime

from pydantic import BaseModel, ConfigDict

from .config import DISCLAIMER


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: str
    created_at: datetime
    filename: str
    predicted_class: str
    confidence: float
    scores: dict[str, float]
    model_name: str
    model_version: str
    saved: bool = True
    disclaimer: str = DISCLAIMER


class HistoryOut(BaseModel):
    total: int
    items: list[PredictionOut]
