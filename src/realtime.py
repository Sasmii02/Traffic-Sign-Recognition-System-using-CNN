"""
RealtimeDetector: live traffic sign detection from a webcam feed.

Usage:
    from src.predictor import Predictor
    from src.realtime import RealtimeDetector

    predictor = Predictor("models/traffic_sign_model.h5")
    detector = RealtimeDetector()
    detector.run(predictor)

Press 'q' to quit.
"""

import sys
import logging
import numpy as np

logger = logging.getLogger(__name__)


class RealtimeDetector:
    """Captures webcam frames and overlays traffic sign predictions."""

    def run(self, predictor, camera_index: int = 0) -> None:
        """
        Start the webcam loop. Overlay predicted label and confidence on each frame.

        Args:
            predictor:    A Predictor instance with a predict_array() method.
            camera_index: OpenCV camera index (default 0 = built-in webcam).
        """
        try:
            import cv2
        except ImportError:
            print("[RealtimeDetector] ERROR: opencv-python is not installed. "
                  "Run: pip install opencv-python")
            sys.exit(1)

        # Open webcam
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(
                f"[RealtimeDetector] ERROR: Cannot open webcam at index {camera_index}. "
                "Check that a camera is connected and not in use by another application."
            )
            sys.exit(1)

        logger.info("[RealtimeDetector] Webcam opened. Press 'q' to quit.")
        print("[RealtimeDetector] Running... Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("[RealtimeDetector] Failed to read frame. Retrying...")
                continue

            # Convert BGR (OpenCV) to RGB for the predictor
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                label, confidence = predictor.predict_array(rgb_frame)
            except Exception as e:
                label, confidence = "Error", 0.0
                logger.error("[RealtimeDetector] Prediction error: %s", e)

            # Overlay text on the frame
            text = f"{label}  {confidence:.1%}"
            cv2.putText(
                frame,
                text,
                org=(10, 35),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.8,
                color=(0, 255, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

            # Draw a semi-transparent background behind the text for readability
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (5, 5), (text_w + 15, text_h + 45), (0, 0, 0), -1)
            cv2.putText(
                frame, text, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
            )

            cv2.imshow("Traffic Sign Recognition — press Q to quit", frame)

            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        logger.info("[RealtimeDetector] Webcam released.")
