"""
Flask WebApp: upload a traffic sign image and get a prediction.

Run with:
    python src/webapp.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys
import base64
import logging
import io
import numpy as np
from PIL import Image
from flask import Flask, request, render_template, redirect, url_for

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "traffic_sign_model.h5")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}

app = Flask(__name__, template_folder="../templates")

# ── Load model at startup ──────────────────────────────────────────────────────
predictor = None

def _load_predictor():
    """Load the Predictor; exit with error if model is missing."""
    global predictor
    from src.predictor import Predictor
    model_path = os.path.abspath(MODEL_PATH)
    if not os.path.exists(model_path):
        logger.error(
            "[WebApp] Model file not found at '%s'. "
            "Train the model first by running: python src/main.py",
            model_path,
        )
        sys.exit(1)
    predictor = Predictor(model_path)
    logger.info("[WebApp] Predictor ready.")


def _allowed_file(filename: str) -> bool:
    """Return True if the file extension is in ALLOWED_EXTENSIONS."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _image_to_base64(image_bytes: bytes) -> str:
    """Encode raw image bytes to a base64 string for embedding in HTML."""
    return base64.b64encode(image_bytes).decode("utf-8")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the upload form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept an uploaded image, run inference, return result page.

    Returns HTTP 400 with an error message for invalid file formats.
    """
    file = request.files.get("file")

    # Validate file presence
    if not file or file.filename == "":
        return render_template("result.html", error="No file uploaded. Please choose an image."), 400

    # Validate file extension
    if not _allowed_file(file.filename):
        return render_template(
            "result.html",
            error=f"Invalid file format '{file.filename}'. Please upload a JPEG, PNG, or BMP image.",
        ), 400

    # Read file bytes
    image_bytes = file.read()

    # Validate it's actually a decodable image
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(pil_img)
    except Exception as e:
        return render_template("result.html", error=f"Cannot decode image: {e}"), 400

    # Run prediction
    try:
        label, confidence = predictor.predict_array(img_array)
    except Exception as e:
        logger.error("[WebApp] Prediction error: %s", e)
        return render_template("result.html", error=f"Prediction failed: {e}"), 500

    # Encode image for display in result page
    image_data = _image_to_base64(image_bytes)

    return render_template(
        "result.html",
        label=label,
        confidence=f"{confidence:.2%}",
        image_data=image_data,
    )


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _load_predictor()
    app.run(debug=False, host="0.0.0.0", port=5000)
