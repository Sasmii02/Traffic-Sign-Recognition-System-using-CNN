# Design Document: Traffic Sign Recognition System (TSRS)

## Overview

The Traffic Sign Recognition System (TSRS) is a deep learning application that classifies traffic signs from images using a Convolutional Neural Network trained on the GTSRB dataset (43 classes). The system covers the full ML pipeline: data acquisition, preprocessing, model training, evaluation, single-image prediction, and a Flask web interface. An optional real-time webcam detection component is also included.

The primary goals are:
- Achieve ≥90% test accuracy on GTSRB
- Provide a reproducible, well-documented pipeline
- Expose predictions through both a CLI and a web interface
- Guarantee model persistence round-trip correctness

### Technology Stack

- **Language**: Python 3.10+
- **Deep Learning**: TensorFlow 2.x / Keras
- **Data Handling**: NumPy, Pillow, OpenCV
- **Web Framework**: Flask
- **Visualization**: Matplotlib, Seaborn
- **Testing**: pytest, Hypothesis (property-based testing)

---

## Architecture

The system is organized as a pipeline of loosely coupled components. Each component has a single responsibility and communicates through well-defined interfaces (Python classes / functions).

```mermaid
flowchart TD
    A[GTSRB Dataset\n data/] --> B[Preprocessor]
    B --> C[Trainer]
    C --> D[models/traffic_sign_model.h5]
    D --> E[Evaluator]
    D --> F[Predictor]
    F --> G[WebApp\nFlask]
    F --> H[RealtimeDetector\nOpenCV]
    E --> I[results/\nmetrics, plots, report]
```

### Component Interaction Flow

1. **Preprocessor** reads raw images from `data/`, resizes/normalizes them, applies optional augmentation, and returns train/test NumPy arrays.
2. **Trainer** receives the preprocessed arrays, compiles and trains the CNN, saves the model to `models/`, and writes training plots to `results/`.
3. **Evaluator** loads the saved model and test arrays, computes metrics, and writes reports/plots to `results/`.
4. **Predictor** loads the saved model and processes a single image for inference.
5. **WebApp** wraps the Predictor behind a Flask HTTP interface.
6. **RealtimeDetector** wraps the Predictor in an OpenCV webcam loop.

---

## Components and Interfaces

### Preprocessor (`src/preprocessor.py`)

```python
class Preprocessor:
    TARGET_SIZE: tuple = (32, 32)
    SEED: int = 42

    def load_dataset(self, data_dir: str) -> tuple[np.ndarray, np.ndarray]:
        """Discover all images and labels under data_dir. Returns (images, labels)."""

    def split(self, images, labels, test_size=0.2) -> tuple:
        """Stratified train/test split with fixed seed."""

    def normalize(self, images: np.ndarray) -> np.ndarray:
        """Scale pixel values from [0,255] to [0.0,1.0]."""

    def augment(self, images: np.ndarray, labels: np.ndarray) -> tuple:
        """Apply random flips, rotations (±10°), zoom (±10%) to training images."""
```

### ModelBuilder (`src/model.py`)

```python
def build_model(num_classes: int = 43, dropout_rate: float = 0.3) -> keras.Model:
    """
    Returns a compiled Keras CNN with:
      - 2+ Conv2D + ReLU + MaxPooling2D blocks
      - Dropout layer
      - Flatten + Dense layers
      - Final Dense(43, softmax)
    """
```

### Trainer (`src/trainer.py`)

```python
class Trainer:
    def train(
        self,
        model: keras.Model,
        X_train, y_train,
        epochs: int = 15,
        batch_size: int = 32,
        model_path: str = "models/traffic_sign_model.h5",
    ) -> keras.callbacks.History:
        """Train model with EarlyStopping(patience=5). Save model and plots."""
```

### Evaluator (`src/evaluator.py`)

```python
class Evaluator:
    def evaluate(
        self,
        model: keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        results_dir: str = "results/",
    ) -> dict:
        """
        Returns dict with keys: accuracy, precision, recall, f1.
        Saves confusion_matrix.png and classification_report.txt.
        """
```

### Predictor (`src/predictor.py`)

```python
class Predictor:
    def __init__(self, model_path: str):
        """Load model from disk."""

    def predict(self, image_path: str) -> tuple[str, float]:
        """Preprocess image, run inference. Returns (class_label, confidence)."""

    def predict_array(self, image: np.ndarray) -> tuple[str, float]:
        """Run inference on a pre-loaded numpy array (used by WebApp/RealtimeDetector)."""
```

### WebApp (`src/webapp.py`)

```python
app = Flask(__name__)

@app.route("/")
def index(): ...          # GET  / → upload form

@app.route("/predict", methods=["POST"])
def predict(): ...        # POST /predict → result page
```

### RealtimeDetector (`src/realtime.py`)

```python
class RealtimeDetector:
    def run(self, predictor: Predictor, camera_index: int = 0) -> None:
        """Capture frames, overlay prediction, exit on 'q'."""
```

---

## Data Models

### Image Tensor

| Field | Type | Description |
|---|---|---|
| raw pixels | `np.ndarray` shape `(H, W, 3)` uint8 | Original image loaded from disk |
| normalized | `np.ndarray` shape `(32, 32, 3)` float32 | After resize + normalize |
| batch | `np.ndarray` shape `(N, 32, 32, 3)` float32 | Batch fed to model |

### Prediction Result

| Field | Type | Constraints |
|---|---|---|
| `class_label` | `str` | One of 43 GTSRB class names |
| `confidence` | `float` | In `[0.0, 1.0]` |
| `class_index` | `int` | In `[0, 42]` |

### Dataset Split

| Field | Type | Description |
|---|---|---|
| `X_train` | `np.ndarray` float32 | 80% of images, normalized |
| `X_test` | `np.ndarray` float32 | 20% of images, normalized |
| `y_train` | `np.ndarray` int | One-hot encoded labels (train) |
| `y_test` | `np.ndarray` int | One-hot encoded labels (test) |

### GTSRB Class Map

A static dictionary mapping integer indices `0–42` to human-readable `Class_Label` strings (e.g., `{0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", ...}`). Stored in `src/class_names.py`.

### Model Checkpoint

| Field | Description |
|---|---|
| `models/traffic_sign_model.h5` | Keras HDF5 serialized model (weights + architecture) |
| `results/training_accuracy.png` | Training vs. validation accuracy plot |
| `results/training_loss.png` | Training vs. validation loss plot |
| `results/confusion_matrix.png` | Confusion matrix heatmap |
| `results/classification_report.txt` | Per-class metrics table |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Preprocessing output shape invariant

*For any* input image of any dimensions and format, after preprocessing (resize + normalize) the output array must have shape `(32, 32, 3)` and all pixel values must lie in `[0.0, 1.0]`.

**Validates: Requirements 2.1, 2.2**

---

### Property 2: Normalization range invariant

*For any* NumPy array of uint8 pixel values in `[0, 255]`, after applying `normalize()` every element of the resulting array must satisfy `0.0 ≤ value ≤ 1.0`.

**Validates: Requirements 2.2**

---

### Property 3: Deterministic dataset split

*For any* dataset of N images and labels, calling `split()` twice with the same seed must produce identical train and test arrays, and the test set size must be approximately 20% of N (within rounding).

**Validates: Requirements 2.3**

---

### Property 4: Augmentation preserves shape and value range

*For any* batch of normalized training images, applying augmentation must produce output arrays with the same shape `(N, 32, 32, 3)` and all values remaining in `[0.0, 1.0]`.

**Validates: Requirements 2.4**

---

### Property 5: Model output is a valid probability distribution

*For any* input batch fed to the CNN, the output tensor must have shape `(batch_size, 43)`, all values must be in `[0.0, 1.0]`, and each row must sum to approximately 1.0 (within floating-point tolerance of 1e-5).

**Validates: Requirements 3.4**

---

### Property 6: Model architecture structural invariants

*For any* model produced by `build_model()`, the layer list must contain at least two `Conv2D` layers, at least two `MaxPooling2D` layers, at least one `Dropout` layer with rate in `[0.25, 0.5]`, at least one `Flatten` layer, and a final `Dense` layer with 43 units and softmax activation.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4**

---

### Property 7: Training history length matches configured epochs (or early stopping)

*For any* configured epoch count E, the training history returned by `Trainer.train()` must contain at most E entries per metric, and at least 1 entry (early stopping may reduce the count).

**Validates: Requirements 4.2**

---

### Property 8: Evaluator returns complete metrics dict

*For any* model and test set, `Evaluator.evaluate()` must return a dictionary containing all four keys: `accuracy`, `precision`, `recall`, and `f1`, with each value a float in `[0.0, 1.0]`.

**Validates: Requirements 5.1**

---

### Property 9: Predictor output validity

*For any* valid input image (file path or array), `Predictor.predict()` must return a `(class_label, confidence)` pair where `class_label` is one of the 43 GTSRB class name strings and `confidence` is a float in `[0.0, 1.0]`.

**Validates: Requirements 6.1**

---

### Property 10: Model persistence round-trip

*For any* trained model and any valid input image, saving the model to disk with `model.save()` and reloading it with `keras.models.load_model()` must produce the same `class_label` and `confidence` (within floating-point tolerance of 1e-5) as the original in-memory model.

**Validates: Requirements 3.5, 10.1**

---

### Property 11: Web endpoint returns prediction for valid image

*For any* valid JPEG/PNG/BMP image submitted via `POST /predict`, the Flask response must have HTTP status 200 and the response body must contain both a class label string and a confidence value.

**Validates: Requirements 7.2**

---

### Property 12: Webcam frame overlay contains prediction text

*For any* synthetic webcam frame (NumPy array) processed by `RealtimeDetector`, the returned annotated frame must contain overlaid text corresponding to a valid class label and confidence score.

**Validates: Requirements 8.2**

---

## Error Handling

| Scenario | Component | Behavior |
|---|---|---|
| Dataset directory missing or empty | Preprocessor | Raise `FileNotFoundError` with the missing path in the message |
| Image file cannot be decoded/resized | Preprocessor | Log `WARNING` with file path; skip image; continue loading |
| Model file not found at Predictor init | Predictor | Raise `FileNotFoundError` with model path |
| Image path not found at prediction time | Predictor | Raise `FileNotFoundError` with image path |
| Invalid image format uploaded to WebApp | WebApp | Return HTTP 400 with error message on result page; do not crash |
| Model file missing at WebApp startup | WebApp | Log `ERROR`; exit with non-zero code; display operator message |
| Webcam cannot be opened | RealtimeDetector | Print descriptive error; call `sys.exit(1)`; no unhandled exception |
| Round-trip prediction mismatch | Post-training validator | Log `ERROR`; raise `RuntimeError`; halt deployment |
| Test accuracy below 90% | Evaluator | Print `WARNING` recommending further tuning; continue execution |
| Early stopping triggered | Trainer | Restore best weights; log epoch at which training stopped |

All exceptions raised by TSRS components must include the component name and a human-readable description of the problem. No component may swallow exceptions silently.

---

## Testing Strategy

### Dual Testing Approach

Both unit tests and property-based tests are required. They are complementary:
- **Unit tests** verify specific examples, integration points, and error conditions.
- **Property tests** verify universal invariants across many randomly generated inputs.

### Property-Based Testing

**Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (Python)

Each property defined in the Correctness Properties section must be implemented as a single Hypothesis test. Tests must be configured with `@settings(max_examples=100)` minimum.

Tag format for each test:
```
# Feature: traffic-sign-recognition, Property <N>: <property_text>
```

| Property | Test Function | Hypothesis Strategy |
|---|---|---|
| P1: Preprocessing output shape | `test_preprocess_output_shape` | `st.integers(1,512)` for H/W, random image arrays |
| P2: Normalization range | `test_normalize_range` | `st.arrays(np.uint8, shape=(32,32,3))` |
| P3: Deterministic split | `test_split_determinism` | `st.integers(10, 500)` for dataset size |
| P4: Augmentation shape/range | `test_augmentation_invariants` | random float32 arrays in [0,1] |
| P5: Softmax output validity | `test_model_output_distribution` | random float32 input batches |
| P6: Model architecture | `test_model_architecture` | parametrize over dropout rates in [0.25, 0.5] |
| P7: Training history length | `test_training_history_length` | `st.integers(1, 20)` for epochs |
| P8: Evaluator metrics dict | `test_evaluator_metrics_keys` | mock model with random predictions |
| P9: Predictor output validity | `test_predictor_output_validity` | random valid image arrays |
| P10: Model round-trip | `test_model_persistence_roundtrip` | random input images |
| P11: Web endpoint response | `test_webapp_predict_endpoint` | random valid image bytes |
| P12: Webcam frame overlay | `test_realtime_overlay` | random frame arrays |

### Unit Tests

Unit tests focus on:
- **Architecture examples**: verify `build_model()` produces the correct layer types (3.1–3.4)
- **Trainer integration**: verify model file and plot files are created after training (4.3, 4.4)
- **Evaluator outputs**: verify confusion matrix PNG and classification report file are created (5.2, 5.3)
- **Error conditions**: missing dataset dir (1.3), corrupt image (2.5), missing model file (6.4, 7.5), invalid upload format (7.4), webcam failure (8.4), round-trip mismatch (10.3)
- **Web routes**: GET / returns upload form (7.1), POST /predict with valid image returns result page with image (7.3)
- **Project structure**: required directories and files exist (9.1, 9.2, 9.3)

### Test Organization

```
tests/
  unit/
    test_preprocessor.py
    test_model.py
    test_trainer.py
    test_evaluator.py
    test_predictor.py
    test_webapp.py
    test_realtime.py
    test_project_structure.py
  property/
    test_preprocessing_props.py
    test_model_props.py
    test_training_props.py
    test_evaluator_props.py
    test_predictor_props.py
    test_webapp_props.py
    test_realtime_props.py
    test_persistence_props.py
```

### Test Execution

```bash
# Unit tests only
pytest tests/unit/ -v

# Property tests (single run, no watch mode)
pytest tests/property/ -v --hypothesis-seed=42

# Full suite
pytest tests/ -v
```
