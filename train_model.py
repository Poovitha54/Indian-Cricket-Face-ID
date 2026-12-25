"""Training pipeline for Indian Cricket Team Member Face Identification.

Steps performed by this script:
1. Scan all player folders inside dataset/.
2. Load images and detect faces using MTCNN (rejecting images with 0 or >1 faces).
3. Extract 512-dim facial embeddings using pretrained FaceNet (InceptionResnetV1).
4. Validate that enough valid face samples exist for training and testing.
5. Split embeddings into stratified 80:20 training and testing sets (random_state=42).
6. Train an SVM classifier on the 80% training split and evaluate on the 20% test split
   (accuracy, precision, recall, F1-score, confusion matrix, correct/incorrect predictions).
7. After evaluation, train the final SVM classifier on all valid dataset images.
8. Save the trained model bundle, class labels, evaluation metrics JSON, and
   confusion matrix image inside models/.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# Use non-interactive backend so matplotlib saves plots without opening a GUI window
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from face_utils import FaceFeatureExtractor  # noqa: E402

# Project paths resolved relative to this script's location
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"

MODEL_OUTPUT_PATH = MODELS_DIR / "face_svm_model.joblib"
METRICS_OUTPUT_PATH = MODELS_DIR / "training_metrics.json"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SAMPLES_PER_PLAYER = 2  # Minimum required so train/test split can include each player
RECOMMENDED_SAMPLES_PER_PLAYER = 15
TEST_SPLIT_RATIO = 0.2


def collect_dataset_embeddings(
    dataset_dir: Path, extractor: FaceFeatureExtractor
) -> Tuple[np.ndarray, np.ndarray, List[Path], Dict[str, Any]]:
    """Read player folders, extract single-face embeddings, and report skipped images.

    Returns:
        features: 2D numpy array of shape (num_valid_faces, 512).
        labels: 1D numpy array of player names matching each feature row.
        valid_paths: List of Path objects for each valid image kept.
        summary: Dictionary with counts and lists of skipped images for review.
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found at: {dataset_dir}. "
            "Please create it and add player subfolders with images."
        )

    player_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    if len(player_dirs) < 2:
        raise ValueError(
            f"Found {len(player_dirs)} player folder(s) in {dataset_dir}. "
            "At least 2 player folders are required to train a classifier."
        )

    features: List[np.ndarray] = []
    labels: List[str] = []
    valid_paths: List[Path] = []

    empty_folders: List[str] = []
    insufficient_folders: List[str] = []
    low_count_warnings: List[str] = []

    invalid_images: List[str] = []
    no_face_images: List[str] = []
    multiple_face_images: List[str] = []
    per_player_valid_counts: Dict[str, int] = {}

    total_files_checked = 0

    for player_dir in player_dirs:
        player_name = player_dir.name
        image_paths = sorted(
            [
                p
                for p in player_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
        )

        if not image_paths:
            empty_folders.append(player_name)
            per_player_valid_counts[player_name] = 0
            print(f"[WARNING] No supported images found in: {player_dir}")
            continue

        print(f"Processing {player_name}: {len(image_paths)} image(s) found...")
        valid_for_player = 0

        for img_path in image_paths:
            total_files_checked += 1
            rel_path = f"{player_name}/{img_path.name}"
            try:
                image_rgb = extractor.load_image_rgb(img_path)
            except (FileNotFoundError, ValueError) as exc:
                invalid_images.append(f"{rel_path} ({exc})")
                print(f"  [REJECTED - INVALID IMAGE] {img_path.name}: {exc}")
                continue

            analysis = extractor.analyze_image(image_rgb)
            face_count = analysis["face_count"]
            embedding = analysis["embedding"]

            if face_count == 0 or embedding is None:
                no_face_images.append(rel_path)
                print(f"  [REJECTED - NO FACE DETECTED] {img_path.name}")
                continue

            if face_count > 1:
                multiple_face_images.append(f"{rel_path} ({face_count} faces)")
                print(
                    f"  [REJECTED - MULTIPLE FACES ({face_count})] {img_path.name}"
                )
                continue

            features.append(embedding)
            labels.append(player_name)
            valid_paths.append(img_path)
            valid_for_player += 1

        per_player_valid_counts[player_name] = valid_for_player
        print(f"  -> Valid single-face images kept for {player_name}: {valid_for_player}")

        if valid_for_player < MIN_SAMPLES_PER_PLAYER:
            insufficient_folders.append(f"{player_name} ({valid_for_player} valid)")
        elif valid_for_player < RECOMMENDED_SAMPLES_PER_PLAYER:
            low_count_warnings.append(f"{player_name} ({valid_for_player} valid)")

    # Stop early with clear messages if dataset is missing or too small
    errors: List[str] = []
    if empty_folders:
        errors.append(
            "Folders with missing images: " + ", ".join(empty_folders)
        )
    if insufficient_folders:
        errors.append(
            f"Players with fewer than {MIN_SAMPLES_PER_PLAYER} valid single-face images "
            "(needed for train/test split): " + ", ".join(insufficient_folders)
        )
    if errors:
        raise ValueError(
            "Insufficient training data.\n- "
            + "\n- ".join(errors)
            + "\nPlease add clear single-face photos for each player and try again."
        )

    if low_count_warnings:
        print(
            "\n[NOTE] The following players have fewer than "
            f"{RECOMMENDED_SAMPLES_PER_PLAYER} valid faces; adding more photos "
            "usually improves accuracy:\n  "
            + ", ".join(low_count_warnings)
        )

    summary: Dict[str, Any] = {
        "total_images_checked": total_files_checked,
        "valid_faces_extracted": len(features),
        "skipped_invalid_images": len(invalid_images),
        "skipped_no_face_detected": len(no_face_images),
        "skipped_multiple_faces": len(multiple_face_images),
        "per_player_valid_counts": per_player_valid_counts,
        "invalid_image_files": invalid_images,
        "no_face_files": no_face_images,
        "multiple_face_files": multiple_face_images,
    }
    return np.vstack(features), np.array(labels), valid_paths, summary


def save_confusion_matrix_plot(
    cm: np.ndarray, class_names: List[str], output_path: Path
) -> None:
    """Render and save the confusion matrix as a PNG image."""
    fig_size = max(8, len(class_names))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=class_names
    )
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("Indian Cricket Team Face Identification - Confusion Matrix")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate() -> None:
    """Run feature extraction, 80:20 SVM evaluation, and final model saving."""
    print("Initializing MTCNN and FaceNet (InceptionResnetV1) on CPU...")
    extractor = FaceFeatureExtractor(device="cpu")

    print(f"\nLoading dataset from: {DATASET_DIR}")
    X, y_names, valid_paths, data_summary = collect_dataset_embeddings(
        DATASET_DIR, extractor
    )

    print("\n=== Rejected / Skipped Images Report ===")
    print(f"Total checked           : {data_summary['total_images_checked']}")
    print(f"Valid single-face kept  : {data_summary['valid_faces_extracted']}")
    print(f"Rejected (invalid)      : {data_summary['skipped_invalid_images']}")
    print(f"Rejected (no face)      : {data_summary['skipped_no_face_detected']}")
    print(f"Rejected (multiple face): {data_summary['skipped_multiple_faces']}")

    if data_summary["multiple_face_files"]:
        print("\nMultiple-face images rejected for review:")
        for item in data_summary["multiple_face_files"]:
            print(f"  - {item}")
    if data_summary["no_face_files"]:
        print("\nNo-face images rejected for review:")
        for item in data_summary["no_face_files"]:
            print(f"  - {item}")

    # Convert string player names (e.g., 'Virat_Kohli') into integer class IDs
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_names)
    class_names = list(label_encoder.classes_)
    num_classes = len(class_names)

    # Ensure test set has at least 1 image per player class for stratified splitting
    min_test_ratio = num_classes / len(y_encoded)
    effective_test_size = max(TEST_SPLIT_RATIO, min_test_ratio)
    if effective_test_size >= 1.0:
        raise ValueError(
            "Dataset is too small to split into separate training and testing sets."
        )

    X_train, X_test, y_train, y_test, _, test_paths = train_test_split(
        X,
        y_encoded,
        valid_paths,
        test_size=effective_test_size,
        random_state=42,
        stratify=y_encoded,
    )

    print(
        f"\nStratified split complete: {len(X_train)} training sample(s), "
        f"{len(X_test)} testing sample(s) across {num_classes} players."
    )

    # Train evaluation SVM on the 80% training split
    eval_svm = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    print("Training evaluation SVM classifier on training split...")
    eval_svm.fit(X_train, y_train)

    # Evaluate on the held-out 20% test set
    y_pred = eval_svm.predict(X_test)
    y_prob = eval_svm.predict_proba(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(
        precision_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    recall = float(
        recall_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred)

    print("\n=== Test Set Evaluation Metrics (80:20 Split) ===")
    print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    print("\n=== Per-Player Classification Report ===")
    print(
        classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0
        )
    )

    print("=== Confusion Matrix (rows = actual, cols = predicted) ===")
    print("Classes:", class_names)
    print(cm)

    # Display correct and incorrect test predictions
    correct_predictions: List[str] = []
    incorrect_predictions: List[str] = []
    for path, true_idx, pred_idx, probs in zip(test_paths, y_test, y_pred, y_prob):
        true_name = class_names[int(true_idx)]
        pred_name = class_names[int(pred_idx)]
        conf = float(probs[int(pred_idx)]) * 100.0
        entry = f"{true_name}/{path.name}: predicted={pred_name} ({conf:.2f}%)"
        if int(true_idx) == int(pred_idx):
            correct_predictions.append(entry)
        else:
            incorrect_predictions.append(entry)

    print("\n=== Test Set Prediction Breakdown ===")
    print(f"Correct predictions  : {len(correct_predictions)} / {len(y_test)}")
    for item in correct_predictions:
        print(f"  [OK] {item}")
    print(f"Incorrect predictions: {len(incorrect_predictions)} / {len(y_test)}")
    for item in incorrect_predictions:
        print(f"  [MISS] {item}")

    # After evaluation, train the final SVM classifier on ALL valid dataset images
    print(f"\nTraining final SVM classifier on all {len(X)} valid dataset images...")
    final_svm = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    final_svm.fit(X, y_encoded)

    # Save the trained model bundle and evaluation outputs inside models/
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "dataset_summary": data_summary,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "final_model_total_samples": int(len(X)),
        "correct_test_predictions": len(correct_predictions),
        "incorrect_test_predictions": len(incorrect_predictions),
        "classes": class_names,
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "confusion_matrix": cm.tolist(),
    }

    model_bundle = {
        "classifier": final_svm,
        "label_encoder": label_encoder,
        "classes": class_names,
        "metrics": metrics_payload,
    }

    joblib.dump(model_bundle, MODEL_OUTPUT_PATH)
    METRICS_OUTPUT_PATH.write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(cm, class_names, CONFUSION_MATRIX_PATH)

    print("\n=== Saved Artifacts ===")
    print(f"Trained model    : {MODEL_OUTPUT_PATH}")
    print(f"Metrics summary  : {METRICS_OUTPUT_PATH}")
    print(f"Confusion matrix : {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    try:
        train_and_evaluate()
    except (FileNotFoundError, ValueError) as err:
        print(f"\n[ERROR] {err}")
        raise SystemExit(1) from err
