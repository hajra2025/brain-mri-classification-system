
from pathlib import Path

# AI project directory
AI_DIR = Path(__file__).resolve().parent.parent

# Project directories
DATA_DIR = AI_DIR / "data"
ARTIFACTS_DIR = AI_DIR / "artifacts"
REPORTS_DIR = AI_DIR / "reports"

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42

# Dataset classes
CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "Pituitary Tumor",
    "No Tumor"
]

NUM_CLASSES = len(CLASS_NAMES)

# Training settings
EPOCHS = 20
LEARNING_RATE = 0.001

# Create output directories if missing
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
