"""
Validator: verifies model persistence round-trip correctness.

After training, the model is saved and reloaded. Predictions from the
original in-memory model and the reloaded model must match exactly.
"""

import logging
import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def validate_round_trip(
    model: keras.Model,
    model_path: str,
    X_sample: np.ndarray,
    tolerance: float = 1e-5,
) -> None:
    """
    Save model to disk, reload it, and verify predictions match.

    Args:
        model:      The original in-memory trained Keras model.
        model_path: Path where the model was saved (.h5).
        X_sample:   A small batch of normalized images to test with.
        tolerance:  Max allowed absolute difference in output probabilities.

    Raises:
        RuntimeError: If any prediction differs beyond tolerance.
    """
    logger.info("[Validator] Starting model persistence round-trip check...")

    # Get predictions from the original in-memory model
    original_preds = model.predict(X_sample, verbose=0)

    # Reload model from disk
    reloaded_model = keras.models.load_model(model_path)
    reloaded_preds = reloaded_model.predict(X_sample, verbose=0)

    # Compare top-1 class indices
    original_classes = np.argmax(original_preds, axis=1)
    reloaded_classes = np.argmax(reloaded_preds, axis=1)

    mismatches = np.where(original_classes != reloaded_classes)[0]
    if len(mismatches) > 0:
        logger.error(
            "[Validator] Round-trip FAILED: %d/%d predictions differ. "
            "Indices: %s",
            len(mismatches),
            len(X_sample),
            mismatches.tolist(),
        )
        raise RuntimeError(
            f"[Validator] Model round-trip validation failed: "
            f"{len(mismatches)} prediction(s) changed after save/reload."
        )

    # Also check probability values are within tolerance
    max_diff = float(np.max(np.abs(original_preds - reloaded_preds)))
    if max_diff > tolerance:
        logger.error(
            "[Validator] Round-trip FAILED: max probability diff %.2e > tolerance %.2e",
            max_diff,
            tolerance,
        )
        raise RuntimeError(
            f"[Validator] Model round-trip validation failed: "
            f"max probability difference {max_diff:.2e} exceeds tolerance {tolerance:.2e}."
        )

    logger.info(
        "[Validator] Round-trip check PASSED. Max diff: %.2e (tolerance: %.2e)",
        max_diff,
        tolerance,
    )
