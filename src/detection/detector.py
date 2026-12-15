"""YOLO-based person detector for intruder detection."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from ..utils.config import config


class PersonDetector:
    """
    Person detection using YOLOv8 (or YOLOv11) models.

    Detects people in video frames and returns bounding boxes with confidence scores.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the person detector.

        Args:
            model_name: YOLO model name (e.g., 'yolov8n.pt', 'yolov8s.pt')
                       Uses config if not specified
            confidence_threshold: Confidence threshold for detections
                                  Uses config if not specified
            device: Device to run on ('cpu', 'cuda', 'auto')
                   Uses config if not specified
        """
        # Use config values if not provided
        self.model_name = model_name or config.get("detection.model", "yolov8n.pt")
        self.confidence_threshold = (
            confidence_threshold or config.get("detection.confidence_threshold", 0.5)
        )
        self.device = device or config.get("detection.device", "auto")

        logger = __import__("loguru").logger
        logger.info(f"Loading YOLO model: {self.model_name} on device: {self.device}")

        # Load YOLO model
        self.model = YOLO(self.model_name)

        # Set device if specified
        if self.device != "auto":
            self.model.to(self.device)

        # COCO class 0 = person
        self.person_class_id = 0

        logger.info(
            f"Person detector initialized with confidence threshold: "
            f"{self.confidence_threshold}"
        )

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect persons in a video frame.

        Args:
            frame: Input frame as numpy array (BGR format from OpenCV)

        Returns:
            List of dictionaries with detection info:
                - bbox: [x1, y1, x2, y2] in pixel coordinates
                - confidence: Confidence score
                - class_id: Class ID (should be 0 for person)
                - class_name: Class name ('person')
        """
        if frame is None or frame.size == 0:
            return []

        # Run YOLO inference
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # Only detect persons (class 0 in COCO)
                if int(box.cls[0]) != self.person_class_id:
                    continue

                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue

                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                detection = {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])],
                }
                detections.append(detection)

        return detections

    def detect_with_tracking(
        self, frame: np.ndarray, tracker_state: Optional[Dict] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Detect persons and track them across frames.

        Args:
            frame: Input frame
            tracker_state: Previous tracker state for continuity

        Returns:
            Tuple of (detections, tracker_state)
        """
        # Run YOLO with tracking
        results = self.model.track(
            frame,
            conf=self.confidence_threshold,
            verbose=False,
            persist=True,
        )

        detections = []
        tracker_state = {}

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                track_id = int(box.id[0]) if box.id is not None else None
                if int(box.cls[0]) != self.person_class_id:
                    continue

                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                detection = {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])],
                    "track_id": track_id,
                }
                detections.append(detection)

                # Store tracker state
                if track_id is not None:
                    tracker_state[track_id] = {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": confidence,
                    }

        return detections, tracker_state

    def draw_detections(
        self, frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.

        Args:
            frame: Input frame
            detections: List of detection dictionaries

        Returns:
            Frame with detections drawn
        """
        output = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            confidence = det["confidence"]
            class_name = det.get("class_name", "person")

            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label background
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )[0]
            cv2.rectangle(
                output,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1,
            )

            # Draw label text
            cv2.putText(
                output,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
            )

        return output

    def count_persons(self, detections: List[Dict[str, Any]]) -> int:
        """Count the number of detected persons."""
        return len(detections)


# Global detector instance
_detector: Optional[PersonDetector] = None


def get_detector() -> PersonDetector:
    """Get or create the global detector instance."""
    global _detector
    if _detector is None:
        _detector = PersonDetector()
    return _detector


def detect_persons(frame: np.ndarray) -> List[Dict[str, Any]]:
    """Convenience function to detect persons in a frame."""
    return get_detector().detect(frame)


def detect_persons_with_tracking(
    frame: np.ndarray, tracker_state: Optional[Dict] = None
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Convenience function with tracking."""
    return get_detector().detect_with_tracking(frame, tracker_state)