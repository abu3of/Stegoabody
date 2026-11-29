"""Loading the V5 model and turning its output into a Clean/Stego label.

TensorFlow is imported lazily so that ``--help`` and ``--version`` are instant.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

# Hide TensorFlow's C++ log noise (same setting as the original GUI).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

MODEL_FILENAME = "Steganalysis_V5_Model.h5"
EXPECTED_INPUT_SHAPE = (None, 512, 512, 3)
THRESHOLD = 0.5  # sigmoid output > 0.5 => Stego (class 1); otherwise Clean (class 0)


class ModelError(Exception):
    """The model could not be located, loaded, or run."""


@dataclass(frozen=True)
class Prediction:
    label: str  # "Stego" or "Clean"
    confidence: float  # percent, 0-100 (same formula as the original GUI)
    score: float  # raw sigmoid output of the network


def default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / MODEL_FILENAME


def load_model(path: str | Path | None = None):
    """Load the trained Keras model (inference only, ``compile=False``)."""
    model_path = Path(path) if path else default_model_path()
    if not model_path.is_file():
        raise ModelError(f"Model file not found: {model_path}")

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ModelError(
            "TensorFlow is not installed. Install it with: pip install tensorflow"
        ) from exc

    # Kept from the original GUI, where it was added as a workaround for a
    # Python 3.12 issue. Harmless for single-image inference.
    tf.config.run_functions_eagerly(True)

    try:
        model = tf.keras.models.load_model(str(model_path), compile=False)
    except Exception as exc:
        raise ModelError(
            f"Could not load model '{model_path}': {exc}\n"
            "The model was saved with Keras 3.10.0; make sure keras>=3.10 and a "
            "compatible TensorFlow are installed."
        ) from exc

    if tuple(model.input_shape) != EXPECTED_INPUT_SHAPE:
        raise ModelError(
            f"Unexpected model input shape {tuple(model.input_shape)}; "
            f"expected {EXPECTED_INPUT_SHAPE}."
        )
    return model


def predict(model, batch) -> float:
    """Run the network on one preprocessed image and return the raw sigmoid score."""
    try:
        score = float(model.predict(batch, verbose=0)[0][0])
    except Exception as exc:
        raise ModelError(f"Inference failed: {exc}") from exc
    if not math.isfinite(score):
        raise ModelError("Model returned a non-finite score.")
    return score


def interpret(score: float) -> Prediction:
    """Same decision rule as the original GUI."""
    if score > THRESHOLD:
        return Prediction("Stego", score * 100, score)
    return Prediction("Clean", (1 - score) * 100, score)
