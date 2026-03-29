"""
Preprocessor: loads GTSRB images, resizes, normalizes, splits, and augments.
"""

import os
import logging
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

TARGET_SIZE = (32, 32)
SEED = 42


class Preprocessor:
    """Handles all data loading and preprocessing for GTSRB."""

    TARGET_SIZE = TARGET_SIZE
    SEED = SEED

    def load_dataset(self, data_dir: str):
        """
        Walk subdirectories 0-42 under data_dir, load and resize images.

        Args:
            data_dir: Path to the GTSRB dataset root (contains folders 0-42).

        Returns:
            Tuple (images, labels) as uint8 numpy arrays.

        Raises:
            FileNotFoundError: If data_dir is missing or contains no images.
        """
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"[Preprocessor] Dataset directory not found: '{data_dir}'"
            )

        images, labels = [], []

        # Each class has its own subdirectory named 0 to 42
        for class_id in range(43):
            class_dir = os.path.join(data_dir, str(class_id))
            if not os.path.isdir(class_dir):
                logger.warning("[Preprocessor] Missing class directory: %s", class_dir)
                continue

            for fname in os.listdir(class_dir):
                fpath = os.path.join(class_dir, fname)
                try:
                    img = Image.open(fpath).convert("RGB")
                    img = img.resize(self.TARGET_SIZE, Image.BILINEAR)
                    images.append(np.array(img, dtype=np.uint8))
                    labels.append(class_id)
                except Exception as e:
                    logger.warning(
                        "[Preprocessor] Skipping unreadable image '%s': %s", fpath, e
                    )

        if len(images) == 0:
            raise FileNotFoundError(
                f"[Preprocessor] No images found in dataset directory: '{data_dir}'"
            )

        return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)

    def split(self, images: np.ndarray, labels: np.ndarray, test_size: float = 0.2):
        """
        Stratified train/test split with a fixed random seed.

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        return train_test_split(
            images, labels,
            test_size=test_size,
            random_state=self.SEED,
            stratify=labels,
        )

    def normalize(self, images: np.ndarray) -> np.ndarray:
        """
        Scale pixel values from [0, 255] to [0.0, 1.0].

        Args:
            images: uint8 array of shape (N, H, W, C) or (H, W, C).

        Returns:
            float32 array with values in [0.0, 1.0].
        """
        return images.astype(np.float32) / 255.0

    def augment(self, images: np.ndarray, labels: np.ndarray):
        """
        Apply random augmentation to training images only:
          - Random horizontal flip (50% chance)
          - Random rotation ±10 degrees
          - Random zoom ±10%

        Args:
            images: float32 array of shape (N, 32, 32, 3), values in [0, 1].
            labels: int array of shape (N,).

        Returns:
            Augmented (images, labels) with same shape.
        """
        from PIL import Image as PILImage
        import random

        rng = np.random.RandomState(self.SEED)
        augmented = []

        for img in images:
            # Convert to uint8 PIL image for transforms
            pil_img = PILImage.fromarray((img * 255).astype(np.uint8))

            # Random horizontal flip
            if rng.rand() > 0.5:
                pil_img = pil_img.transpose(PILImage.FLIP_LEFT_RIGHT)

            # Random rotation ±10 degrees
            angle = rng.uniform(-10, 10)
            pil_img = pil_img.rotate(angle, resample=PILImage.BILINEAR)

            # Random zoom ±10%: crop then resize back
            zoom = rng.uniform(0.9, 1.1)
            w, h = pil_img.size
            new_w, new_h = int(w * zoom), int(h * zoom)
            # Ensure minimum size of 1
            new_w, new_h = max(1, new_w), max(1, new_h)
            pil_img = pil_img.resize((new_w, new_h), PILImage.BILINEAR)
            # Center-crop or pad back to TARGET_SIZE
            pil_img = pil_img.resize(self.TARGET_SIZE, PILImage.BILINEAR)

            augmented.append(np.array(pil_img, dtype=np.float32) / 255.0)

        return np.array(augmented, dtype=np.float32), labels
