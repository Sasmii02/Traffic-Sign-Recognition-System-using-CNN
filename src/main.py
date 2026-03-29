"""
main.py — Full TSRS pipeline entry point.

Usage:
    python src/main.py --data_dir data/GTSRB/train
    python src/main.py --data_dir data/GTSRB/train --epochs 20 --batch_size 64
    python src/main.py --predict path/to/sign.jpg
    python src/main.py --webcam
"""

import argparse
import logging
import os
import sys

# Add project root to path so 'src' imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_PATH = "models/traffic_sign_model.h5"


def run_training(data_dir: str, epochs: int, batch_size: int):
    """Full pipeline: load → preprocess → build → train → evaluate → validate."""
    from src.preprocessor import Preprocessor
    from src.model import build_model
    from src.trainer import Trainer
    from src.evaluator import Evaluator
    from src.validator import validate_round_trip

    # ── 1. Load dataset ────────────────────────────────────────────────────
    logger.info("Loading dataset from '%s'...", data_dir)
    prep = Preprocessor()
    images, labels = prep.load_dataset(data_dir)
    logger.info("Loaded %d images across %d classes.", len(images), len(set(labels)))

    # ── 2. Split ───────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = prep.split(images, labels)
    logger.info("Train: %d  |  Test: %d", len(X_train), len(X_test))

    # ── 3. Normalize ───────────────────────────────────────────────────────
    X_train = prep.normalize(X_train)
    X_test = prep.normalize(X_test)

    # ── 4. Build model ─────────────────────────────────────────────────────
    logger.info("Building CNN model...")
    model = build_model()
    model.summary()

    # ── 5. Train ───────────────────────────────────────────────────────────
    logger.info("Training for up to %d epochs (batch_size=%d)...", epochs, batch_size)
    trainer = Trainer()
    trainer.train(
        model, X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        model_path=MODEL_PATH,
    )

    # ── 6. Evaluate ────────────────────────────────────────────────────────
    logger.info("Evaluating on test set...")
    evaluator = Evaluator()
    metrics = evaluator.evaluate(model, X_test, y_test)
    print("\n── Evaluation Results ──────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k.capitalize():12s}: {v:.4f}")
    print("────────────────────────────────────────────────────\n")

    # ── 7. Round-trip validation ───────────────────────────────────────────
    logger.info("Running model persistence round-trip validation...")
    validate_round_trip(model, MODEL_PATH, X_test[:50])
    logger.info("All done. Model ready at '%s'.", MODEL_PATH)


def run_predict(image_path: str):
    """Predict a single image and display the result."""
    from src.predictor import Predictor
    predictor = Predictor(MODEL_PATH)
    label, confidence = predictor.predict(image_path)
    print(f"\nPrediction : {label}")
    print(f"Confidence : {confidence:.2%}\n")


def run_webcam():
    """Start real-time webcam detection."""
    from src.predictor import Predictor
    from src.realtime import RealtimeDetector
    predictor = Predictor(MODEL_PATH)
    detector = RealtimeDetector()
    detector.run(predictor)


def main():
    parser = argparse.ArgumentParser(description="Traffic Sign Recognition System")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to GTSRB dataset root (triggers training pipeline)")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Number of training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Training batch size (default: 32)")
    parser.add_argument("--predict", type=str, default=None,
                        help="Path to an image file to classify")
    parser.add_argument("--webcam", action="store_true",
                        help="Start real-time webcam detection")
    args = parser.parse_args()

    if args.predict:
        run_predict(args.predict)
    elif args.webcam:
        run_webcam()
    elif args.data_dir:
        run_training(args.data_dir, args.epochs, args.batch_size)
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python src/main.py --data_dir data/GTSRB/train")
        print("  python src/main.py --predict path/to/sign.jpg")
        print("  python src/main.py --webcam")


if __name__ == "__main__":
    main()
