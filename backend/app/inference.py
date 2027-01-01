import logging
import threading

import numpy as np
import tensorflow as tf

from .config import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH

log = logging.getLogger(__name__)


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if not MODEL_PATH.is_file():
            log.error("Model file not found: %s", MODEL_PATH)
            return
        try:
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            if model.output_shape[-1] != len(CLASS_NAMES):
                raise ValueError(f"Model must output {len(CLASS_NAMES)} classes")
            self.model = model
        except Exception:
            log.exception("Could not load model from %s", MODEL_PATH)

    @staticmethod
    def preprocess(data: bytes):
        # Same steps as training: RGB, bilinear resize, scale to 0-1.
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
        return tf.expand_dims(image / 255.0, axis=0)

    def predict(self, data: bytes) -> dict[str, float]:
        batch = self.preprocess(data)
        with self._lock:
            output = self.model(batch, training=False)
        probabilities = np.asarray(output)[0]
        return {name: float(p) for name, p in zip(CLASS_NAMES, probabilities)}


model_service = ModelService()
