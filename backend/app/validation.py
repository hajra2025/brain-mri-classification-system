import io
import warnings

from fastapi import HTTPException, UploadFile
from PIL import Image

from .config import MAX_PIXELS, MAX_UPLOAD_BYTES

ALLOWED_FORMATS = {"JPEG", "PNG"}


def read_valid_image(file: UploadFile) -> bytes:
    """Check the real file content, not just the name or content type."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413, f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image_format = image.format
                width, height = image.size
                if image_format in ALLOWED_FORMATS and width * height <= MAX_PIXELS:
                    image.load()  # full decode catches truncated files
    except Exception:
        raise HTTPException(400, "The file is not a readable image.")
    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(415, "Only JPEG and PNG images are supported.")
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "Image dimensions are too large.")
    return data
