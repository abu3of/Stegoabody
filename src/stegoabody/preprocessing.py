"""Image loading and preprocessing.

This reproduces, step for step, the pipeline used by the original GUI
(``stego_gui.py``) and by the training/evaluation notebook::

    img = tf.keras.preprocessing.image.load_img(path, target_size=(512, 512))
    arr = tf.keras.preprocessing.image.img_to_array(img)
    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)

``load_img`` converts to RGB and, if the size differs, resizes with
nearest-neighbour interpolation (the Keras default). It is re-implemented here
with Pillow so that validating an image does not require importing TensorFlow.
Numerical equivalence with the Keras call is checked by
``tests/test_consistency.py`` (requires TensorFlow).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = (512, 512)  # (width, height) the V5 model was trained on
SUPPORTED_FORMATS = ("PNG", "JPEG", "BMP")  # same set the original GUI offered


class ImageError(Exception):
    """The file cannot be used as model input (missing, invalid, unsupported)."""


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    format: str
    mode: str
    file_size: int

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)


def load_image(path: str | Path) -> tuple[Image.Image, ImageInfo]:
    """Read and validate an image. The file on disk is never modified."""
    p = Path(path)
    if not p.exists():
        raise ImageError(f"File not found: {p}")
    if p.is_dir():
        raise ImageError(f"Expected an image file but got a directory: {p}")

    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ImageError(f"Cannot read file {p}: {exc.strerror or exc}") from exc
    if not data:
        raise ImageError(f"File is empty: {p}")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()  # force a full decode so truncated/corrupt files fail here
    except Exception as exc:  # Pillow raises several unrelated exception types
        raise ImageError(
            f"Not a valid or readable image file: {p} ({type(exc).__name__})"
        ) from exc

    if img.format not in SUPPORTED_FORMATS:
        raise ImageError(
            f"Unsupported image format '{img.format}'. "
            f"Supported formats: {', '.join(SUPPORTED_FORMATS)}."
        )

    info = ImageInfo(
        width=img.width,
        height=img.height,
        format=img.format,
        mode=img.mode,
        file_size=len(data),
    )
    return img, info


def to_model_input(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to the model input: float32, shape (1, 512, 512, 3), 0-1."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != INPUT_SIZE:
        img = img.resize(INPUT_SIZE, Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr / 255.0  # rescale, as in training
    return np.expand_dims(arr, axis=0)
