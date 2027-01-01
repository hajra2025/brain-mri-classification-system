import io
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import model_service
from app.main import app


def fake_model(batch, training=False):
    assert batch.shape == (1, 224, 224, 3)
    assert 0 <= float(np.min(batch)) and float(np.max(batch)) <= 1
    return np.array([[0.1, 0.2, 0.6, 0.1]])


@pytest.fixture
def client():
    with TestClient(app) as c:
        model_service.model = fake_model
        yield c


def image_bytes(fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("L", (300, 260), 90).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(client, data, name="scan.png"):
    return client.post("/api/v1/predictions", files={"file": (name, data)})


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_predict_and_history(client, fmt):
    response = upload(client, image_bytes(fmt))
    assert response.status_code == 201
    body = response.json()
    assert body["predicted_class"] == "no_tumor"
    assert body["saved"] is True
    assert client.get(f"/api/v1/predictions/{body['id']}").status_code == 200
    assert client.get("/api/v1/predictions").json()["total"] >= 1


@pytest.mark.parametrize(
    "data,status",
    [(b"", 400), (b"not an image", 400), (image_bytes()[:40], 400),
     (image_bytes("GIF"), 415), (b"0" * (11 * 1024 * 1024), 413)],
)
def test_invalid_uploads(client, data, status):
    assert upload(client, data).status_code == status


def test_model_missing(client):
    model_service.model = None
    assert upload(client, image_bytes()).status_code == 503


def test_unknown_id(client):
    url = "/api/v1/predictions/00000000-0000-0000-0000-000000000000"
    assert client.get(url).status_code == 404
