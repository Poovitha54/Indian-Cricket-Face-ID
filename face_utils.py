"""Face detection and FaceNet feature extraction utilities.

This module uses:
- OpenCV to safely read, decode, and annotate images.
- MTCNN to detect and align faces.
- Pretrained FaceNet (InceptionResnetV1) to convert a face into a
  512-dimensional numerical embedding vector.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


class FaceFeatureExtractor:
    """Detects faces with MTCNN and extracts FaceNet embeddings."""

    def __init__(
        self,
        device: Optional[str] = None,
        image_size: int = 160,
        margin: int = 20,
        min_face_size: int = 40,
        prob_threshold: float = 0.90,
    ) -> None:
        """Initialize the face detector and pretrained FaceNet model.

        Args:
            device: Computation device ('cpu' or 'cuda'). If None, automatically
                uses CUDA if available, otherwise falls back to CPU.
            image_size: Target width/height expected by FaceNet (160x160).
            margin: Extra pixels added around the detected face box.
            min_face_size: Minimum face size (in pixels) for MTCNN to detect.
            prob_threshold: Minimum detection confidence (0.0 to 1.0) required
                to accept a detected face.
        """
        # Default to CPU when no GPU is available or when 'cpu' is requested
        if device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        if resolved_device == "cuda" and not torch.cuda.is_available():
            resolved_device = "cpu"

        self.device = torch.device(resolved_device)
        self.prob_threshold = prob_threshold

        # MTCNN detects the face, aligns it, and returns a normalized 160x160 tensor
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            keep_all=False,
            post_process=True,
            device=self.device,
        )

        # Load FaceNet pretrained on VGGFace2 and set to evaluation mode (no training)
        self.facenet = (
            InceptionResnetV1(pretrained="vggface2")
            .eval()
            .to(self.device)
        )

    @staticmethod
    def load_image_rgb(image_path: Union[str, Path]) -> np.ndarray:
        """Load an image file from disk and convert it from BGR to RGB.

        Uses numpy.fromfile + cv2.imdecode so Windows paths with spaces or
        special characters are read reliably.

        Raises:
            FileNotFoundError: If the image path does not exist.
            ValueError: If the file is empty or cannot be decoded as an image.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        file_bytes = np.fromfile(str(path), dtype=np.uint8)
        if file_bytes.size == 0:
            raise ValueError(f"Image file is empty (0 bytes): {path}")

        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Invalid or corrupted image file: {path}")

        # OpenCV loads images in BGR order; MTCNN and FaceNet expect RGB
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def load_image_rgb_from_bytes(image_bytes: bytes) -> np.ndarray:
        """Decode raw uploaded image bytes into an RGB numpy array.

        Raises:
            ValueError: If the bytes are empty or not a valid image format.
        """
        if not image_bytes:
            raise ValueError("Uploaded image file is empty.")

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(
                "Could not decode the uploaded file. Please upload a valid JPG, JPEG, or PNG image."
            )

        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def detect_face(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[torch.Tensor], Optional[float]]:
        """Detect the most prominent face in an RGB image.

        Args:
            image_rgb: Image array in RGB format with shape (H, W, 3).

        Returns:
            A tuple (face_tensor, confidence). Returns (None, None) if no face
            is detected or if confidence is below self.prob_threshold.
        """
        if image_rgb is None or image_rgb.size == 0:
            return None, None

        pil_image = Image.fromarray(image_rgb)

        try:
            face_tensor, prob = self.mtcnn(pil_image, return_prob=True)
        except Exception:
            # Handle rare edge cases (e.g., extremely small or malformed arrays)
            return None, None

        if face_tensor is None or prob is None or float(prob) < self.prob_threshold:
            return None, None

        return face_tensor, float(prob)

    def _tensor_to_embedding(self, face_tensor: torch.Tensor) -> np.ndarray:
        """Run FaceNet on an aligned face tensor and L2-normalize the embedding."""
        face_batch = face_tensor.unsqueeze(0).to(self.device)

        # Disable gradient tracking during inference for speed and lower memory usage
        with torch.no_grad():
            embedding_tensor = self.facenet(face_batch)

        embedding = embedding_tensor.squeeze(0).cpu().numpy().astype(np.float32)

        # L2-normalize the embedding so all face vectors lie on a unit hypersphere
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def extract_embedding_from_rgb(
        self, image_rgb: np.ndarray
    ) -> Optional[np.ndarray]:
        """Extract a 512-dimensional L2-normalized FaceNet embedding from an RGB image.

        Returns:
            1D numpy array of shape (512,) if a face is detected, else None.
        """
        face_tensor, _ = self.detect_face(image_rgb)
        if face_tensor is None:
            return None

        return self._tensor_to_embedding(face_tensor)

    def analyze_image(self, image_rgb: np.ndarray) -> Dict[str, Any]:
        """Detect all faces for UI display and extract the primary face embedding.

        This method is designed for the web interface so it can:
        - Report how many faces were found (0, 1, or multiple).
        - Draw bounding boxes on a preview copy of the uploaded image.
        - Crop and return the detected primary face for display.
        - Return the 512-dimensional FaceNet embedding for SVM prediction.
        """
        result: Dict[str, Any] = {
            "face_count": 0,
            "detection_confidence": None,
            "annotated_rgb": image_rgb.copy(),
            "face_crop_rgb": None,
            "embedding": None,
        }

        if image_rgb is None or image_rgb.size == 0:
            return result

        pil_image = Image.fromarray(image_rgb)

        try:
            boxes, probs = self.mtcnn.detect(pil_image)
        except Exception:
            boxes, probs = None, None

        # Keep only detections that pass the confidence threshold
        valid_detections: List[Tuple[np.ndarray, float]] = []
        if boxes is not None and probs is not None:
            for box, prob in zip(boxes, probs):
                if box is not None and prob is not None and float(prob) >= self.prob_threshold:
                    valid_detections.append((box, float(prob)))

        # Extract the aligned primary face tensor using the exact training pipeline
        face_tensor, primary_prob = self.detect_face(image_rgb)
        if face_tensor is None:
            return result

        # If detect() filtered out boxes slightly differently, fall back to 1 detected face
        if not valid_detections:
            result["face_count"] = 1
            result["detection_confidence"] = primary_prob
            result["embedding"] = self._tensor_to_embedding(face_tensor)
            return result

        # Sort detections by confidence (highest first) so index 0 is the primary face
        valid_detections.sort(key=lambda item: item[1], reverse=True)

        height, width = image_rgb.shape[:2]
        annotated = image_rgb.copy()
        line_thickness = max(2, min(height, width) // 200)

        for idx, (box, _) in enumerate(valid_detections):
            x1 = max(0, int(round(box[0])))
            y1 = max(0, int(round(box[1])))
            x2 = min(width, int(round(box[2])))
            y2 = min(height, int(round(box[3])))

            # Highlight primary face in green, extra faces in amber
            box_color = (16, 185, 129) if idx == 0 else (245, 158, 11)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, line_thickness)

        # Crop the primary face with a small padding for clean visual display
        primary_box, best_box_prob = valid_detections[0]
        box_w = primary_box[2] - primary_box[0]
        box_h = primary_box[3] - primary_box[1]
        pad_x = int(box_w * 0.12)
        pad_y = int(box_h * 0.12)

        cx1 = max(0, int(round(primary_box[0])) - pad_x)
        cy1 = max(0, int(round(primary_box[1])) - pad_y)
        cx2 = min(width, int(round(primary_box[2])) + pad_x)
        cy2 = min(height, int(round(primary_box[3])) + pad_y)

        face_crop = image_rgb[cy1:cy2, cx1:cx2]

        result["face_count"] = len(valid_detections)
        result["detection_confidence"] = primary_prob if primary_prob is not None else best_box_prob
        result["annotated_rgb"] = annotated
        result["face_crop_rgb"] = face_crop if face_crop.size > 0 else None
        result["embedding"] = self._tensor_to_embedding(face_tensor)
        return result

    def extract_embedding(
        self, image_path: Union[str, Path]
    ) -> Optional[np.ndarray]:
        """Load an image from disk and extract its 512-dimensional face embedding.

        Args:
            image_path: Path to the image file.

        Returns:
            1D numpy array of shape (512,), or None if no face was detected.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is empty or unreadable as an image.
        """
        image_rgb = self.load_image_rgb(image_path)
        return self.extract_embedding_from_rgb(image_rgb)


def predict_player(
    embedding: np.ndarray,
    model_bundle: Dict[str, Any],
    confidence_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Predict the cricket player name and confidence score from a FaceNet embedding.

    Args:
        embedding: 1D numpy array of shape (512,).
        model_bundle: Dictionary loaded from models/face_svm_model.joblib.
        confidence_threshold: Minimum SVM probability required to accept a match;
            predictions below this value are labeled 'Unknown'.

    Returns:
        Dictionary containing predicted_name, raw_label, confidence, is_unknown,
        and top_predictions (sorted list of (player_name, probability)).
    """
    classifier = model_bundle["classifier"]
    label_encoder = model_bundle["label_encoder"]

    features_2d = np.asarray(embedding, dtype=np.float32).reshape(1, -1)

    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(features_2d)[0]
        best_idx = int(np.argmax(probabilities))
        best_confidence = float(probabilities[best_idx])

        # Build sorted list of (Formatted Name, probability) using classifier.classes_
        class_ids = getattr(classifier, "classes_", np.arange(len(probabilities)))
        all_labels = label_encoder.inverse_transform(class_ids)
        top_predictions = sorted(
            [
                (str(lbl).replace("_", " "), float(prob))
                for lbl, prob in zip(all_labels, probabilities)
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        best_class_id = class_ids[best_idx]
    else:
        pred_idx = int(classifier.predict(features_2d)[0])
        best_class_id = pred_idx
        best_confidence = 1.0
        raw = str(label_encoder.inverse_transform([pred_idx])[0])
        top_predictions = [(raw.replace("_", " "), 1.0)]

    raw_label = str(label_encoder.inverse_transform([best_class_id])[0])
    formatted_name = raw_label.replace("_", " ")
    is_unknown = best_confidence < confidence_threshold

    return {
        "predicted_name": "Unknown" if is_unknown else formatted_name,
        "closest_match": formatted_name,
        "raw_label": raw_label,
        "confidence": best_confidence,
        "is_unknown": is_unknown,
        "top_predictions": top_predictions,
    }
