import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_DIR / path


MODEL_PATH = _path(os.getenv("MODEL_PATH", "ai/models/best_model.keras"))
MODEL_NAME = os.getenv("MODEL_NAME", "Custom CNN")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://mri:mri@localhost:5432/brain_mri"
)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
MAX_PIXELS = 25_000_000
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(",")
    if o.strip()
]

# Alphabetical folder order used by image_dataset_from_directory in training.
# Do NOT use the order in ai/src/config.py.
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
IMAGE_SIZE = (224, 224)

DISCLAIMER = (
    "Research and educational use only. This result is not a medical diagnosis "
    "and must not be used for patient-care decisions."
)
