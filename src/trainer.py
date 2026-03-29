"""
Trainer: trains the CNN, saves the model, and produces accuracy/loss plots.
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

logger = logging.getLogger(__name__)


class Trainer:
    """Trains a Keras model on preprocessed GTSRB data."""

    def train(
        self,
        model: keras.Model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 15,
        batch_size: int = 32,
        model_path: str = "models/traffic_sign_model.h5",
        results_dir: str = "results/",
        num_classes: int = 43,
    ) -> keras.callbacks.History:
        """
        Train the model with early stopping and save artifacts.

        Args:
            model:       Compiled Keras model.
            X_train:     Normalized training images (float32).
            y_train:     Integer class labels for training set.
            epochs:      Maximum training epochs (default 15).
            batch_size:  Mini-batch size (default 32).
            model_path:  Where to save the trained model (.h5).
            results_dir: Directory for accuracy/loss plot PNGs.
            num_classes: Number of output classes (43).

        Returns:
            Keras History object.
        """
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        # One-hot encode labels
        y_cat = to_categorical(y_train, num_classes=num_classes)

        callbacks = [
            # Stop early if val_accuracy doesn't improve for 5 epochs
            EarlyStopping(
                monitor="val_accuracy",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            # Always keep the best checkpoint
            ModelCheckpoint(
                filepath=model_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

        logger.info("[Trainer] Starting training for up to %d epochs...", epochs)
        history = model.fit(
            X_train, y_cat,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1,
        )

        # Save final model (in case ModelCheckpoint didn't fire on last epoch)
        model.save(model_path)
        logger.info("[Trainer] Model saved to %s", model_path)

        # ── Plot accuracy ──────────────────────────────────────────────────
        acc_path = os.path.join(results_dir, "training_accuracy.png")
        plt.figure()
        plt.plot(history.history["accuracy"], label="Train Accuracy")
        plt.plot(history.history["val_accuracy"], label="Val Accuracy")
        plt.title("Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(acc_path)
        plt.close()
        logger.info("[Trainer] Accuracy plot saved to %s", acc_path)

        # ── Plot loss ──────────────────────────────────────────────────────
        loss_path = os.path.join(results_dir, "training_loss.png")
        plt.figure()
        plt.plot(history.history["loss"], label="Train Loss")
        plt.plot(history.history["val_loss"], label="Val Loss")
        plt.title("Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(loss_path)
        plt.close()
        logger.info("[Trainer] Loss plot saved to %s", loss_path)

        return history
