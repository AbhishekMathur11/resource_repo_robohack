"""JPEG/base64 helpers shared by the /act client and server."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

ACT_IMAGE_SIZE = (640, 360)  # BluPe custom end-point frame size (width, height)


def encode_jpeg(image: np.ndarray, size: tuple[int, int] | None = ACT_IMAGE_SIZE, quality: int = 85) -> bytes:
    picture = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    if size is not None and picture.size != size:
        picture = picture.resize(size)
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def to_b64_jpeg(image: np.ndarray, size: tuple[int, int] | None = ACT_IMAGE_SIZE) -> str:
    return base64.b64encode(encode_jpeg(image, size)).decode("ascii")


def from_b64_jpeg(data: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
