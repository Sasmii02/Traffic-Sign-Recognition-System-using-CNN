# Implementation Plan: Traffic Sign Recognition System (TSRS)

## Overview

Incremental implementation of the full TSRS pipeline in Python: project scaffolding → preprocessing → CNN model → training → evaluation → prediction → web app → real-time detector → persistence validation. Each task builds on the previous and wires into the overall pipeline.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create directories: `data/`, `models/`, `results/`, `templates/`, `src/`, `tests/unit/`, `tests/property/`
  - Create `requirements.txt` with pinned major versions: tensorflow>=2.12, numpy, pillow, opencv-python, flask, matplotlib, seaborn, pytest, hypothesis
  - Create `src/__init__.py` and `tests/__init__.py` stubs
  - Create `src/class_names.py` with the static dict mapping indices 0–42 to GTSRB class label strings
  - _Requirements: 9.1, 9.3_

- [x] 2. Implement Preprocessor
  - [x] 2.1 Implement `src/preprocessor.py` with `Preprocessor` class
    - `load_dataset(data_dir)`: walk subdirs 0–42, load images with Pillow/OpenCV, resize to 32×32, return `(images, labels)` as uint8 arrays; raise `FileNotFoundError` if dir missing/empty; log WARNING and skip on decode failure
    - `split(images, labels, test_size=0.2)`: stratified split with `random_state=42`
    - `normalize(images)`: cast to float32, divide by 255.0
    - `augment(images, labels)`: random horizontal flip, rotation ±10°, zoom ±10% on training images only
    - _Requirements: 1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 2.4, 2.5_

  - [ ]* 2.2 Write property test for preprocessing output shape (Property 1)
    - **Property 1: Preprocessing output shape invariant**
    - **Validates: Requirements 2.1, 2.2**
    - File: `tests/property/test_preprocessing_props.py`
    - Use `@settings(max_examples=100)`, `st.integers(1, 512)` for H/W, random uint8 image arrays

  - [ ]* 2.3 Write property test for normalization range (Property 2)
    - **Property 2: Normalization range invariant**
    - **Validates: Requirements 2.2**
    - File: `tests/property/test_preprocessing_props.py`
    - Use `st.arrays(np.uint8, shape=(32,32,3))`

  - [ ]* 2.4 Write property test for deterministic split (Property 3)
    - **Property 3: Deterministic dataset split**
    - **Validates: Requirements 2.3**
    - File: `tests/property/test_preprocessing_props.py`
    - Use `st.integers(10, 500)` for dataset size; assert identical arrays on two calls with same seed

  - [ ]* 2.5 Write property test for augmentation invariants (Property 4)
    - **Property 4: Augmentation preserves shape and value range**
    - **Validates: Requirements 2.4**
    - File: `tests/property/test_preprocessing_props.py`
    - Random float32 arrays in [0,1]; assert output shape `(N,32,32,3)` and values in [0,1]

  - [ ]* 2.6 Write unit tests for Preprocessor
    - File: `tests/unit/test_preprocessor.py`
    - Test: missing dataset dir raises `FileNotFoundError` (Req 1.3)
    - Test: corrupt/undecodable image is skipped with warning (Req 2.5)
    - _Requirements: 1.3, 2.5_

- [x] 3. Implement CNN model builder
  - [x] 3.1 Implement `src/model.py` with `build_model(num_classes=43, dropout_rate=0.3)`
    - At least 2 Conv2D+ReLU+MaxPooling2D blocks, Dropout(0.25–0.5), Flatten, Dense, final Dense(43, softmax)
    - Compile with Adam, categorical_crossentropy, metrics=['accuracy']
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

  - [ ]* 3.2 Write property test for model output distribution (Property 5)
    - **Property 5: Model output is a valid probability distribution**
    - **Validates: Requirements 3.4**
    - File: `tests/property/test_model_props.py`
    - Random float32 input batches; assert shape `(batch,43)`, values in [0,1], rows sum ≈ 1.0 (tol 1e-5)

  - [ ]* 3.3 Write property test for model architecture invariants (Property 6)
    - **Property 6: Model architecture structural invariants**
    - **Validates: Requirements 3.1, 3.2, 3.3, 3.4**
    - File: `tests/property/test_model_props.py`
    - Parametrize over dropout rates in [0.25, 0.5]; assert layer counts and final layer config

  - [ ]* 3.4 Write unit tests for model architecture
    - File: `tests/unit/test_model.py`
    - Test: `build_model()` contains correct layer types and counts (Req 3.1–3.4)
    - _Requirements: 3.1, 3.2, 3.3, 3.4_

- [x] 4. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement Trainer
  - [x] 5.1 Implement `src/trainer.py` with `Trainer` class
    - `train(model, X_train, y_train, epochs=15, batch_size=32, model_path="models/traffic_sign_model.h5")`: fit with 20% validation split, `EarlyStopping(patience=5, restore_best_weights=True)`, save model to `model_path`, save accuracy/loss PNG plots to `results/`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [ ]* 5.2 Write property test for training history length (Property 7)
    - **Property 7: Training history length matches configured epochs (or early stopping)**
    - **Validates: Requirements 4.2**
    - File: `tests/property/test_training_props.py`
    - Use `st.integers(1, 20)` for epochs; assert `1 ≤ len(history) ≤ epochs`

  - [ ]* 5.3 Write unit tests for Trainer
    - File: `tests/unit/test_trainer.py`
    - Test: `models/traffic_sign_model.h5` exists after training (Req 4.3)
    - Test: accuracy and loss PNG files exist in `results/` after training (Req 4.4)
    - _Requirements: 4.3, 4.4_

- [x] 6. Implement Evaluator
  - [x] 6.1 Implement `src/evaluator.py` with `Evaluator` class
    - `evaluate(model, X_test, y_test, results_dir="results/")`: compute accuracy, macro precision/recall/F1; save `confusion_matrix.png` and `classification_report.txt`; print WARNING if accuracy < 0.90
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [ ]* 6.2 Write property test for evaluator metrics dict (Property 8)
    - **Property 8: Evaluator returns complete metrics dict**
    - **Validates: Requirements 5.1**
    - File: `tests/property/test_evaluator_props.py`
    - Mock model with random predictions; assert dict has keys `accuracy`, `precision`, `recall`, `f1` all in [0,1]

  - [ ]* 6.3 Write unit tests for Evaluator
    - File: `tests/unit/test_evaluator.py`
    - Test: `confusion_matrix.png` created in results dir (Req 5.2)
    - Test: `classification_report.txt` created in results dir (Req 5.3)
    - _Requirements: 5.2, 5.3_

- [x] 7. Implement Predictor
  - [x] 7.1 Implement `src/predictor.py` with `Predictor` class
    - `__init__(model_path)`: load model; raise `FileNotFoundError` if missing
    - `predict(image_path)`: load image, preprocess (resize 32×32, normalize), run inference, return `(class_label, confidence)`; raise `FileNotFoundError` if path missing
    - `predict_array(image)`: same but accepts numpy array directly
    - Display image + prediction with matplotlib (Req 6.3)
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [ ]* 7.2 Write property test for predictor output validity (Property 9)
    - **Property 9: Predictor output validity**
    - **Validates: Requirements 6.1**
    - File: `tests/property/test_predictor_props.py`
    - Random valid image arrays; assert `class_label` in CLASS_NAMES and `confidence` in [0,1]

  - [ ]* 7.3 Write unit tests for Predictor
    - File: `tests/unit/test_predictor.py`
    - Test: missing model file raises `FileNotFoundError` (Req 6.4)
    - Test: missing image path raises `FileNotFoundError` (Req 6.4)
    - _Requirements: 6.4_

- [x] 8. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement model persistence round-trip validation
  - [x] 9.1 Add round-trip validation logic (can be a function in `src/trainer.py` or a standalone `src/validator.py`)
    - After training, save model, reload with `keras.models.load_model()`, run same input through both, assert predictions match within 1e-5; log ERROR and raise `RuntimeError` on mismatch
    - _Requirements: 10.1, 10.2, 10.3_

  - [ ]* 9.2 Write property test for model persistence round-trip (Property 10)
    - **Property 10: Model persistence round-trip**
    - **Validates: Requirements 3.5, 10.1**
    - File: `tests/property/test_persistence_props.py`
    - Random input images; save/reload model; assert same `class_label` and `confidence` within 1e-5

  - [ ]* 9.3 Write unit tests for round-trip mismatch error handling
    - File: `tests/unit/test_trainer.py` (or `test_validator.py`)
    - Test: mismatch between original and reloaded model raises `RuntimeError` and logs ERROR (Req 10.3)
    - _Requirements: 10.3_

- [x] 10. Implement Flask WebApp
  - [x] 10.1 Create `templates/index.html` with image upload form and `templates/result.html` with prediction display
    - _Requirements: 7.1, 7.3_

  - [x] 10.2 Implement `src/webapp.py`
    - `GET /`: render `index.html` upload form
    - `POST /predict`: validate file format (JPEG/PNG/BMP); run `Predictor.predict_array()`; render `result.html` with image, class label, confidence; return HTTP 400 on invalid format; log ERROR and exit if model missing at startup
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

  - [ ]* 10.3 Write property test for web endpoint (Property 11)
    - **Property 11: Web endpoint returns prediction for valid image**
    - **Validates: Requirements 7.2**
    - File: `tests/property/test_webapp_props.py`
    - Random valid image bytes via Flask test client; assert HTTP 200 and body contains class label + confidence

  - [ ]* 10.4 Write unit tests for WebApp
    - File: `tests/unit/test_webapp.py`
    - Test: `GET /` returns 200 with upload form (Req 7.1)
    - Test: `POST /predict` with valid image returns result page with image (Req 7.3)
    - Test: invalid file format returns HTTP 400 (Req 7.4)
    - Test: missing model at startup logs error (Req 7.5)
    - _Requirements: 7.1, 7.3, 7.4, 7.5_

- [x] 11. Implement RealtimeDetector (optional feature)
  - [x] 11.1 Implement `src/realtime.py` with `RealtimeDetector` class
    - `run(predictor, camera_index=0)`: open webcam, capture frames, call `predictor.predict_array()`, overlay class label + confidence with `cv2.putText`, display frame, exit on 'q'; print error and `sys.exit(1)` if webcam cannot be opened
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

  - [ ]* 11.2 Write property test for webcam frame overlay (Property 12)
    - **Property 12: Webcam frame overlay contains prediction text**
    - **Validates: Requirements 8.2**
    - File: `tests/property/test_realtime_props.py`
    - Synthetic numpy frame arrays; assert annotated frame contains valid class label text

  - [ ]* 11.3 Write unit tests for RealtimeDetector
    - File: `tests/unit/test_realtime.py`
    - Test: webcam open failure prints error and calls `sys.exit(1)` (Req 8.4)
    - _Requirements: 8.4_

- [x] 12. Create entry-point scripts and project documentation
  - [x] 12.1 Create `src/main.py` (or top-level `train.py` / `evaluate.py`) wiring all components together
    - CLI flow: load dataset → preprocess → build model → train → evaluate → round-trip validate
    - _Requirements: 1.2, 4.1–4.5, 5.1–5.4, 10.2_

  - [x] 12.2 Create `README.md` with Abstract, Introduction, Methodology, Results summary, Conclusion, and Future Scope sections; document dataset folder structure (one sub-folder per class, named 0–42)
    - _Requirements: 1.4, 9.2_

  - [x] 12.3 Write unit tests for project structure
    - File: `tests/unit/test_project_structure.py`
    - Test: required directories exist (`data/`, `models/`, `results/`, `templates/`, `src/`) (Req 9.1)
    - Test: `README.md` and `requirements.txt` exist (Req 9.2, 9.3)
    - _Requirements: 9.1, 9.2, 9.3_

- [x] 13. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation at key pipeline stages
- Property tests use Hypothesis with `@settings(max_examples=100)` minimum
- Unit tests and property tests are complementary — both are needed for full coverage
