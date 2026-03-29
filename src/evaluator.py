"""
Evaluator: computes metrics and saves confusion matrix + classification report.
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
from src.class_names import CLASS_NAMES

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates a trained model on the test set and saves result artifacts."""

    def evaluate(
        self,
        model: keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        results_dir: str = "results/",
    ) -> dict:
        """
        Compute accuracy, precision, recall, F1 and save plots/reports.

        Args:
            model:       Trained Keras model.
            X_test:      Normalized test images (float32).
            y_test:      Integer class labels for test set.
            results_dir: Directory to save confusion_matrix.png and report.

        Returns:
            Dict with keys: accuracy, precision, recall, f1.
        """
        os.makedirs(results_dir, exist_ok=True)

        # Get predictions
        y_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # Compute metrics (macro-averaged)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        logger.info("[Evaluator] Accuracy:  %.4f", acc)
        logger.info("[Evaluator] Precision: %.4f", prec)
        logger.info("[Evaluator] Recall:    %.4f", rec)
        logger.info("[Evaluator] F1-Score:  %.4f", f1)

        if acc < 0.90:
            print(
                f"[WARNING] Test accuracy {acc:.4f} is below 90%. "
                "Consider more epochs, augmentation, or a deeper model."
            )

        # ── Confusion matrix heatmap ───────────────────────────────────────
        cm = confusion_matrix(y_test, y_pred)
        cm_path = os.path.join(results_dir, "confusion_matrix.png")
        plt.figure(figsize=(18, 16))
        sns.heatmap(
            cm,
            annot=False,   # too many classes for per-cell numbers
            fmt="d",
            cmap="Blues",
            xticklabels=list(CLASS_NAMES.values()),
            yticklabels=list(CLASS_NAMES.values()),
        )
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.xticks(rotation=90, fontsize=6)
        plt.yticks(rotation=0, fontsize=6)
        plt.tight_layout()
        plt.savefig(cm_path, dpi=150)
        plt.close()
        logger.info("[Evaluator] Confusion matrix saved to %s", cm_path)

        # ── Per-class classification report ───────────────────────────────
        report = classification_report(
            y_test,
            y_pred,
            target_names=list(CLASS_NAMES.values()),
            zero_division=0,
        )
        report_path = os.path.join(results_dir, "classification_report.txt")
        with open(report_path, "w") as f:
            f.write(report)
        logger.info("[Evaluator] Classification report saved to %s", report_path)

        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
