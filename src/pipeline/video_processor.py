"""Real-time video processing pipeline for intruder detection."""

import asyncio
import time
import os
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..detection.detector import detect_persons_with_tracking
from ..models.activity_classifier import predict_activity_from_detections, get_activity_model
from ..alerts.alert_system import get_alert_system, send_alert
from ..utils.config import config


class VideoProcessor:
    """
    Real-time video processing pipeline for intruder detection.

    Processes video frames from webcam, video file, or RTSP stream,
    detecting persons, classifying activities, and triggering alerts.
    """

    def __init__(
        self,
        source: Optional[int] = None,
        config_path: Optional[str] = None,
    ):
        """
        Initialize the video processor.

        Args:
            source: Video source index (0 for webcam) or RTSP URL
            config_path: Path to configuration file
        """
        # Load config
        if config_path:
            from ..utils.config import Config
            self.cfg = Config(config_path)
        else:
            self.cfg = config

        self.source = source or self.cfg.get("video.input_source", 0)
        self.confidence_threshold = self.cfg.get(
            "detection.confidence_threshold", 0.5
        )
        self.activity_threshold = self.cfg.get(
            "activity_classifier.threshold_suspicious", 0.7
        )
        self.record_on_alert = self.cfg.get("video.record_on_alert", True)
        self.record_duration = self.cfg.get("video.record_duration", 10)

        # State
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.frame_count = 0
        self.alert_count = 0

        # Tracking and activity
        self.tracker = None  # Will be initialized per frame
        self.activity_buffer: deque = deque(
            maxlen=self.cfg.get("detection.sequence_length", 30)
        )
        self.last_alert_time = 0
        self.alert_cooldown = self.cfg.get("alerts.cooldown", 30)

        # Recording
        self.video_writer = None
        self.recorded_frames = deque(maxlen=self.record_duration * 30)  # ~30 FPS

        # Logging
        self.logger = __import__("loguru").logger

    def start(self):
        """Start the video processing pipeline."""
        self.is_running = True
        self.cap = cv2.VideoCapture(self.source)

        # Set video properties
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30

        self.logger.info(
            f"Starting video processor on source {self.source} "
            f"({width}x{height} @ {fps}fps)"
        )

        if not self.cap.isOpened():
            self.logger.error(f"Could not open video source: {self.source}")
            return

        # Start processing loop
        try:
            self._process_loop()
        except KeyboardInterrupt:
            self.logger.info("Video processor interrupted")
        finally:
            self.stop()

    def _process_loop(self):
        """Main video processing loop."""
        while self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()

            if not ret:
                self.logger.warning("Failed to grab frame, ending stream")
                break

            self.frame_count += 1

            # Process frame
            processed_frame = self._process_frame(frame)

            # Display result
            cv2.imshow("AI Intruder Detector", processed_frame)

            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single video frame."""
        # 1. Detect persons
        detections, tracker_state = detect_persons_with_tracking(
            frame, self.tracker
        )

        # Update tracker
        if tracker_state:
            self.tracker = tracker_state

        # 2. Draw detections
        output_frame = self._draw_detections(frame, detections)

        # 3. Activity classification (every few frames)
        if self.frame_count % 3 == 0 and detections:
            self._classify_activity(detections, output_frame)

        # 4. Check for suspicious activity and alerts
        self._check_alerts(detections, output_frame)

        # 5. Draw info overlay
        output_frame = self._draw_info(output_frame, detections)

        return output_frame

    def _draw_detections(
        self, frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Draw bounding boxes on the frame."""
        output = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
            confidence = det.get("confidence", 0)

            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"Person: {confidence:.2f}"
            cv2.putText(
                output,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        return output

    def _classify_activity(
        self, detections: List[Dict[str, Any]], frame: np.ndarray
    ):
        """Classify activity for detected persons."""
        # Collect features from detections
        features = []

        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox

            # Feature vector
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height > 0 else 0
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            features.append(
                [area, aspect_ratio, width, height, center_x, center_y]
            )

        if not features:
            return

        # Predict activity
        try:
            # predict_activity_from_detections expects list of dicts with bbox, etc.
            detections_for_activity = []
            for i, det in enumerate(detections):
                detections_for_activity.append({
                    "bbox": det.get("bbox", [0, 0, 0, 0]),
                    "confidence": det.get("confidence", 0),
                    "class_id": 0,
                    "class_name": "person",
                    "track_id": det.get("track_id", i + 1),
                })
            result = predict_activity_from_detections(detections_for_activity)

            # Display activity label
            class_name = result.get("class_name", "normal")
            confidence = result.get("confidence", 0)

            # Color code based on severity
            if class_name in ["loitering", "tailgating", "vandalism"]:
                color = (0, 165, 255)  # Orange for suspicious
            else:
                color = (0, 255, 0)  # Green for normal

            for det in detections:
                x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
                label = f"Activity: {class_name} ({confidence:.2f})"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
        except Exception as e:
            self.logger.error(f"Activity classification error: {e}")

    def _check_alerts(
        self, detections: List[Dict[str, Any]], frame: np.ndarray
    ):
        """Check for suspicious activity and trigger alerts."""
        # Check if any detection has suspicious activity
        for det in detections:
            result = self._analyze_detection_suspicion(det)

            if result["is_suspicious"]:
                current_time = time.time()
                if current_time - self.last_alert_time > self.alert_cooldown:

                    # Save snapshot for Telegram
                    snapshot_path = self._save_snapshot(frame, det)

                    # Create alert
                    alert = get_alert_system().create_alert(
                        event_type=result["event_type"],
                        severity=result["severity"],
                        description=result["description"],
                        metadata={
                            "bbox": det.get("bbox"),
                            "confidence": det.get("confidence"),
                            "class_name": result["class_name"],
                            "snapshot_path": snapshot_path,
                        },
                    )

                    # Send alert
                    get_alert_system().send(alert)
                    self.last_alert_time = current_time
                    self.alert_count += 1

                    # Start recording if enabled
                    if self.record_on_alert:
                        self._start_recording()

    def _analyze_detection_suspicion(
        self, det: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze a detection for suspicious behavior."""
        bbox = det.get("bbox", [0, 0, 0, 0])
        confidence = det.get("confidence", 0)

        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1

        # Simple heuristic-based suspicion analysis
        is_suspicious = False
        event_type = "normal_activity"
        severity = "info"
        class_name = "normal"
        description = "No suspicious activity detected"

        # Check bounding box size and position
        frame_height = frame.shape[0] if 'frame' in dir() else 480
        frame_width = frame.shape[1] if 'frame' in dir() else 640

        # Loitering: person stays in one area for too long
        # tailgating: person follows closely behind another
        # vandalism: large movements or aggressive posture

        if confidence < 0.4:
            # Low confidence detection might indicate unusual behavior
            is_suspicious = True
            event_type = "low_confidence_detection"
            severity = "warning"
            description = f"Low confidence person detection: {confidence:.2f}"

        if height > frame_height * 0.8:
            # Very large person might indicate approaching camera
            is_suspicious = True
            if not is_suspicious:
                event_type = "approaching_camera"
                severity = "warning"
                description = "Person approaching camera closely"

        if width > frame_width * 0.5:
            # Wide detection might indicate multiple people or unusual posture
            is_suspicious = True
            if not is_suspicious:
                event_type = "multiple_persons"
                severity = "warning"
                description = "Wide detection - possible multiple persons"

        # Determine class name based on criteria
        if is_suspicious:
            if height > frame_height * 0.7:
                class_name = "vandalism"
                description = "Possible vandalism - person very close to camera"
            elif width > frame_width * 0.4:
                class_name = "tailgating"
                description = "Possible tailgating detected"
            else:
                class_name = "loitering"
                description = "Suspicious loitering behavior detected"

        return {
            "is_suspicious": is_suspicious,
            "event_type": event_type,
            "severity": severity,
            "class_name": class_name,
            "description": description,
        }

    def _start_recording(self):
        """Start video recording on alert."""
        if self.video_writer is not None:
            return  # Already recording

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"data/recordings/alert_{timestamp}.avi"

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.video_writer = cv2.VideoWriter(
            filename, fourcc, fps, (width, height)
        )

        self.logger.info(f"Started recording alert to {filename}")

    def _stop_recording(self):
        """Stop video recording."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            self.logger.info("Stopped recording")

    def _save_snapshot(self, frame: np.ndarray, det: Dict[str, Any]) -> str:
        """Save a snapshot of the suspicious detection for Telegram."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_dir = "data/snapshots"
        os.makedirs(snapshot_dir, exist_ok=True)

        # Crop the detection region with some padding
        bbox = det.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        padding = 20
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        crop = frame[y1:y2, x1:x2]

        filename = f"{snapshot_dir}/snapshot_{timestamp}.jpg"
        cv2.imwrite(filename, crop)

        return filename

    def _draw_info(self, frame: np.ndarray, detections: List[Dict[str, Any]] = None) -> np.ndarray:
        """Draw information overlay on the frame."""
        output = frame.copy()

        # FPS counter
        if not hasattr(self, 'start_time'):
            self.start_time = time.time()
        fps = self.frame_count / max(1, time.time() - self.start_time)
        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Person count
        person_count = len(detections) if detections else 0
        cv2.putText(
            output,
            f"Persons: {person_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Alert count
        cv2.putText(
            output,
            f"Alerts: {self.alert_count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Status
        status = "RUNNING" if self.is_running else "STOPPED"
        color = (0, 255, 0) if self.is_running else (0, 0, 255)
        cv2.putText(
            output,
            f"Status: {status}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

        return output

    def stop(self):
        """Stop the video processing pipeline."""
        self.is_running = False

        if self.cap is not None:
            self.cap.release()

        if self.video_writer is not None:
            self.video_writer.release()

        cv2.destroyAllWindows()

        self.logger.info("Video processor stopped")


# Convenience function
def process_video(source: Optional[int] = None):
    """Start video processing on the given source."""
    processor = VideoProcessor(source=source)
    processor.start()


if __name__ == "__main__":
    process_video()