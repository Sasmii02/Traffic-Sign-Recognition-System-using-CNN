# Requirements Document

## Introduction

The Traffic Sign Recognition System (TSRS) is a deep learning-based application that automatically identifies and classifies traffic signs from images using a Convolutional Neural Network (CNN). The system addresses a critical need in autonomous driving and road safety: enabling vehicles and driver-assistance systems to reliably interpret road signage in real time. The project uses the GTSRB (German Traffic Sign Recognition Benchmark) dataset, covers the full ML pipeline from data preprocessing through model training and evaluation, and exposes predictions via a Flask web interface and optional real-time webcam feed.

## Glossary

- **TSRS**: Traffic Sign Recognition System — the software system described in this document.
- **CNN**: Convolutional Neural Network — the deep learning model architecture used for image classification.
- **GTSRB**: German Traffic Sign Recognition Benchmark — the standard public dataset of 43 traffic sign classes used for training and evaluation.
- **Preprocessor**: The component responsible for resizing, normalizing, and augmenting input images before they are fed to the model.
- **Trainer**: The component that executes the model training loop, records metrics, and saves checkpoints.
- **Evaluator**: The component that computes classification metrics (accuracy, precision, recall, F1, confusion matrix) on the test split.
- **Predictor**: The component that loads a saved model and returns a class label and confidence score for a single input image.
- **WebApp**: The Flask-based web application that accepts image uploads and returns predictions to the user.
- **RealtimeDetector**: The optional OpenCV-based component that captures webcam frames and runs the Predictor on each frame.
- **Class_Label**: A human-readable string name for one of the 43 GTSRB traffic sign categories.
- **Confidence_Score**: A floating-point value in [0, 1] representing the model's predicted probability for the top class.

---

## Requirements

### Requirement 1: Dataset Acquisition and Structure

**User Story:** As a developer, I want to load and understand the GTSRB dataset structure, so that I can feed correctly labelled images into the training pipeline.

#### Acceptance Criteria

1. THE TSRS SHALL support loading the GTSRB dataset containing exactly 43 traffic sign classes.
2. WHEN the dataset directory is provided, THE Preprocessor SHALL discover all image files and their corresponding class labels without manual intervention.
3. IF the dataset directory is missing or empty, THEN THE TSRS SHALL raise a descriptive error message identifying the missing path.
4. THE TSRS SHALL document the dataset folder structure (one sub-folder per class, named 0–42) in the project README.

---

### Requirement 2: Data Preprocessing

**User Story:** As a data scientist, I want images to be consistently resized and normalized, so that the CNN receives uniform input tensors.

#### Acceptance Criteria

1. THE Preprocessor SHALL resize every input image to 32×32 pixels before passing it to the model.
2. THE Preprocessor SHALL normalize pixel values from the range [0, 255] to [0.0, 1.0].
3. THE Preprocessor SHALL split the dataset into a training set (80%) and a test set (20%) using a fixed random seed of 42 to ensure reproducibility.
4. WHERE data augmentation is enabled, THE Preprocessor SHALL apply random horizontal flips, rotations up to 10 degrees, and zoom up to 10% to training images only.
5. IF an input image cannot be decoded or resized, THEN THE Preprocessor SHALL log a warning with the file path and skip that image.

---

### Requirement 3: CNN Model Architecture

**User Story:** As a developer, I want a well-defined CNN architecture, so that the model can learn discriminative features from traffic sign images.

#### Acceptance Criteria

1. THE CNN SHALL consist of at least two convolutional blocks, each containing a Conv2D layer, a ReLU activation, and a MaxPooling2D layer.
2. THE CNN SHALL include at least one Dropout layer with a rate between 0.25 and 0.5 to reduce overfitting.
3. THE CNN SHALL include a Flatten layer followed by at least one Dense layer before the output layer.
4. THE CNN SHALL use a final Dense layer with 43 units and a softmax activation to produce a probability distribution over all 43 classes.
5. THE CNN SHALL be implemented using TensorFlow/Keras and be serializable to the HDF5 or SavedModel format.

---

### Requirement 4: Model Training

**User Story:** As a developer, I want to train the CNN on the preprocessed dataset, so that the model learns to classify traffic signs accurately.

#### Acceptance Criteria

1. THE Trainer SHALL compile the CNN with the Adam optimizer, categorical cross-entropy loss, and accuracy as the monitored metric.
2. THE Trainer SHALL train the model for a configurable number of epochs (default: 15) with a configurable batch size (default: 32).
3. WHEN training completes, THE Trainer SHALL save the trained model weights to a file named `traffic_sign_model.h5` in the `models/` directory.
4. WHEN training completes, THE Trainer SHALL produce and save accuracy and loss plots (training vs. validation) as PNG files in the `results/` directory.
5. IF validation accuracy does not improve for 5 consecutive epochs, THEN THE Trainer SHALL stop training early and restore the best weights.

---

### Requirement 5: Model Evaluation

**User Story:** As a data scientist, I want comprehensive evaluation metrics, so that I can assess the model's real-world performance.

#### Acceptance Criteria

1. WHEN evaluation is run on the test set, THE Evaluator SHALL report overall accuracy, macro-averaged precision, macro-averaged recall, and macro-averaged F1-score.
2. WHEN evaluation is run, THE Evaluator SHALL generate and save a confusion matrix heatmap as a PNG file in the `results/` directory.
3. THE Evaluator SHALL report per-class accuracy for all 43 GTSRB classes in a tabular format saved as `results/classification_report.txt`.
4. IF the overall test accuracy is below 90%, THEN THE Evaluator SHALL print a warning recommending further tuning.

---

### Requirement 6: Single-Image Prediction

**User Story:** As a user, I want to provide a single image and receive the predicted traffic sign label and confidence, so that I can verify the model works on new data.

#### Acceptance Criteria

1. WHEN a valid image path is provided to the Predictor, THE Predictor SHALL return the Class_Label and Confidence_Score of the top predicted class.
2. THE Predictor SHALL preprocess the input image (resize to 32×32, normalize) before inference, matching the training pipeline.
3. WHEN a prediction is made, THE Predictor SHALL display the input image alongside the predicted Class_Label and Confidence_Score using matplotlib.
4. IF the provided image path does not exist or cannot be decoded, THEN THE Predictor SHALL raise a descriptive error message and exit gracefully.

---

### Requirement 7: Flask Web Application

**User Story:** As an end user, I want a web interface where I can upload a traffic sign image and see the prediction, so that I can use the system without writing code.

#### Acceptance Criteria

1. THE WebApp SHALL expose a route `GET /` that renders an HTML page with an image upload form.
2. WHEN a user submits a valid image via `POST /predict`, THE WebApp SHALL return the predicted Class_Label and Confidence_Score on the result page within 3 seconds.
3. THE WebApp SHALL display the uploaded image alongside the prediction result on the result page.
4. IF the uploaded file is not a valid image format (JPEG, PNG, BMP), THEN THE WebApp SHALL return an error message on the result page without crashing.
5. IF no model file is found at startup, THEN THE WebApp SHALL log an error and refuse to start, displaying a clear message to the operator.

---

### Requirement 8: Real-Time Webcam Detection (Optional Feature)

**User Story:** As a developer, I want to run real-time traffic sign detection from a webcam feed, so that I can demonstrate the system's live inference capability.

#### Acceptance Criteria

1. WHERE real-time detection is enabled, THE RealtimeDetector SHALL capture frames from the default webcam at the system's native frame rate.
2. WHERE real-time detection is enabled, THE RealtimeDetector SHALL overlay the predicted Class_Label and Confidence_Score on each captured frame before displaying it.
3. WHEN the user presses the 'q' key, THE RealtimeDetector SHALL release the webcam and close the display window cleanly.
4. IF the webcam cannot be opened, THEN THE RealtimeDetector SHALL print a descriptive error message and exit without raising an unhandled exception.

---

### Requirement 9: Project Structure and Documentation

**User Story:** As a student or reviewer, I want a clear folder structure and documentation, so that I can navigate, reproduce, and evaluate the project easily.

#### Acceptance Criteria

1. THE TSRS SHALL organize source code under the following top-level directories: `data/`, `models/`, `results/`, `templates/`, and `src/`.
2. THE TSRS SHALL include a `README.md` file containing: Abstract, Introduction, Methodology, Results summary, Conclusion, and Future Scope sections.
3. THE TSRS SHALL include a `requirements.txt` file listing all Python dependencies with pinned major versions.
4. THE TSRS SHALL include inline code comments explaining each major step: data loading, preprocessing, model layers, training loop, evaluation, and prediction.

---

### Requirement 10: Parser / Serializer Round-Trip (Model Persistence)

**User Story:** As a developer, I want the saved model to be loadable and produce identical predictions, so that deployment is reliable.

#### Acceptance Criteria

1. WHEN a trained model is saved to disk and reloaded, THE Predictor SHALL produce the same Class_Label and Confidence_Score for the same input image as the original in-memory model (round-trip property).
2. THE TSRS SHALL verify the round-trip property as part of the post-training validation step before the model is considered ready for deployment.
3. IF the reloaded model produces a different top-1 prediction than the original model for any test image, THEN THE TSRS SHALL log an error and halt deployment.
