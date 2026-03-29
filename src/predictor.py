"""
Predictor: loads a saved model and classifies a single traffic sign image.
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from src.class_names import CLASS_NAMES

logger = logging.getLogger(__name__)

TARGET_SIZE = (32, 32)


class Predictor:
    """Loads a trained model and predicts traffic sign class + confidence."""

    def __init__(self, model_path: str):
        """
        Load the Keras model from disk.

        Args:
            model_path: Path to the saved .h5 model file.

        Raises:
            FileNotFoundError: If model_path does not exist.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"[Predictor] Model file not found: '{model_path}'"
            )
        self.model = keras.models.load_model(model_path)
        self.model_path = model_path
        logger.info("[Predictor] Model loaded from %s", model_path)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Resize to 32x32 and normalize to [0, 1]."""
        pil_img = Image.fromarray(image).convert("RGB")
        pil_img = pil_img.resize(TARGET_SIZE, Image.BILINEAR)
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        return arr

    def predict(self, image_path: str) -> tuple:
        """
        Predict the traffic sign class from an image file.

        Args:
            image_path: Path to the input image.

        Returns:
            (class_label: str, confidence: float)

        Raises:
            FileNotFoundError: If image_path does not exist.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"[Predictor] Image file not found: '{image_path}'"
            )

        try:
            img = np.array(Image.open(image_path).convert("RGB"))
        except Exception as e:
            raise ValueError(
                f"[Predictor] Cannot decode image '{image_path}': {e}"
            ) from e

        label, confidence = self.predict_array(img)

        # Display the image with prediction using matplotlib
        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.title(f"Prediction: {label}\nConfidence: {confidence:.2%}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        return label, confidence

    def predict_array(self, image: np.ndarray) -> tuple:
        """
        Predict from a raw numpy image array (H x W x 3, any dtype).

        Args:
            image: numpy array of shape (H, W, 3).

        Returns:
            (class_label: str, confidence: float)
        """
        processed = self._preprocess(image)
        batch = np.expand_dims(processed, axis=0)  # (1, 32, 32, 3)

        probs = self.model.predict(batch, verbose=0)[0]  # shape (43,)
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        class_label = CLASS_NAMES[class_idx]

        return class_label, confidence
