"""Object tracking module for person tracking across frames."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ByteTrack:
    """
    Simple object tracker based on IOU matching.

    A lightweight tracker that associates detections across frames
    using Intersection-over-Union (IOU) matching.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize the ByteTrack tracker.

        Args:
            max_age: Maximum number of frames to keep a track alive
                     without detections
            min_hits: Minimum number of hits to consider a track valid
            iou_threshold: IOU threshold for matching detections
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        # Track storage
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.frame_count = 0

    def iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection-over-Union (IOU) between two boxes.

        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]

        Returns:
            IOU score (0 to 1)
        """
        # Calculate intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        # Calculate union
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = box1_area + box2_area - intersection

        if union == 0:
            return 0.0

        return intersection / union

    def update(self, detections: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detection dictionaries with 'bbox' and optional 'track_id'

        Returns:
            Updated tracks dictionary
        """
        self.frame_count += 1

        # Get current tracks' boxes
        active_tracks = {
            track_id: track["bbox"]
            for track_id, track in self.tracks.items()
            if track.get("age", 0) < self.max_age
        }

        # If no existing tracks, initialize with detections
        if not active_tracks and detections:
            for det in detections:
                bbox = det.get("bbox", [0, 0, 0, 0])
                track_id = det.get("track_id", 0)
                self.tracks[track_id] = {
                    "bbox": bbox,
                    "age": 0,
                    "hits": 1,
                    "last_seen": self.frame_count,
                }
            return self.tracks

        # Match detections to existing tracks
        matched_tracks = set()
        matched_detections = set()

        for track_id, track_box in active_tracks.items():
            best_iou = 0
            best_det_idx = -1

            for det_idx, det in enumerate(detections):
                if det_idx in matched_detections:
                    continue

                det_box = det.get("bbox", [0, 0, 0, 0])
                iou_score = self.iou(track_box, det_box)

                if iou_score > best_iou:
                    best_iou = iou_score
                    best_det_idx = det_idx

            # Match if IOU above threshold
            if best_iou >= self.iou_threshold and best_det_idx >= 0:
                det = detections[best_det_idx]
                bbox = det.get("bbox", [0, 0, 0, 0])
                track_id = det.get("track_id", track_id)

                # Update track
                self.tracks[track_id] = {
                    "bbox": bbox,
                    "age": 0,
                    "hits": self.tracks.get(track_id, {}).get("hits", 0) + 1,
                    "last_seen": self.frame_count,
                }

                matched_tracks.add(track_id)
                matched_detections.add(best_det_idx)

        # Update ages and remove expired tracks
        expired_tracks = []
        for track_id, track in self.tracks.items():
            if track["age"] >= self.max_age:
                expired_tracks.append(track_id)

        for track_id in expired_tracks:
            del self.tracks[track_id]

        # Update ages for unmatched tracks
        for track_id in self.tracks:
            if track_id not in matched_tracks:
                self.tracks[track_id]["age"] += 1

        # Add new detections that weren't matched
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_detections:
                bbox = det.get("bbox", [0, 0, 0, 0])
                # Use a new track ID (simple approach: max existing + 1)
                new_id = max(self.tracks.keys(), default=0) + 1
                self.tracks[new_id] = {
                    "bbox": bbox,
                    "age": 0,
                    "hits": 1,
                    "last_seen": self.frame_count,
                }

        return self.tracks

    def get_active_tracks(self) -> Dict[int, Dict[str, Any]]:
        """Get all active tracks (age < max_age)."""
        return {
            track_id: track
            for track_id, track in self.tracks.items()
            if track.get("age", self.max_age) < self.max_age
        }

    def get_track_bboxes(self) -> List[List[float]]:
        """Get list of all track bounding boxes."""
        return [track["bbox"] for track in self.tracks.values()]

    def reset(self):
        """Reset all tracks."""
        self.tracks = {}
        self.frame_count = 0


class SimpleTracker:
    """
    Simple frame-to-frame tracker using nearest-neighbor IOU matching.

    Good for basic tracking without the complexity of deep sorts.
    """

    def __init__(self, max_lost: int = 5):
        """
        Initialize the simple tracker.

        Args:
            max_lost: Maximum frames a track can be lost before removal
        """
        self.max_lost = max_lost
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.frame_count = 0
        self.next_id = 1

    def update(self, detections: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detection dictionaries with 'bbox'

        Returns:
            Updated tracks
        """
        self.frame_count += 1

        if not detections:
            # Increment age for all tracks
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id]["lost_frames"] += 1
                if self.tracks[track_id]["lost_frames"] > self.max_lost:
                    del self.tracks[track_id]
            return self.tracks

        # If no existing tracks, create new ones
        if not self.tracks:
            for det in detections:
                bbox = det.get("bbox", [0, 0, 0, 0])
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    "bbox": bbox,
                    "lost_frames": 0,
                    "age": 0,
                }
            return self.tracks

        # Calculate IOU matrix
        existing_boxes = [
            track["bbox"] for track in self.tracks.values()
        ]
        detection_boxes = [
            det.get("bbox", [0, 0, 0, 0]) for det in detections
        ]

        iou_matrix = np.zeros((len(existing_boxes), len(detection_boxes)))

        for i, box1 in enumerate(existing_boxes):
            for j, box2 in enumerate(detection_boxes):
                iou_matrix[i, j] = self._calculate_iou(box1, box2)

        # Assignment using Hungarian-like greedy approach
        used_detection_indices = set()
        used_track_indices = set()

        # Sort by IOU to match highest first
        flat_indices = np.argsort(iou_matrix.ravel())[::-1]

        for idx in flat_indices:
            i = idx // len(detection_boxes)
            j = idx % len(detection_boxes)

            if i in used_track_indices or j in used_detection_indices:
                continue

            iou_val = iou_matrix[i, j]

            if iou_val > 0.3:  # Threshold for matching
                track_id = list(self.tracks.keys())[i]
                det = detections[j]

                # Update existing track
                bbox = det.get("bbox", [0, 0, 0, 0])
                self.tracks[track_id]["bbox"] = bbox
                self.tracks[track_id]["lost_frames"] = 0
                self.tracks[track_id]["age"] += 1

                used_track_indices.add(i)
                used_detection_indices.add(j)

        # Handle unmatched tracks
        for track_id in list(self.tracks.keys()):
            if track_id not in used_track_indices:
                self.tracks[track_id]["lost_frames"] += 1
                if self.tracks[track_id]["lost_frames"] > self.max_lost:
                    del self.tracks[track_id]

        # Handle unmatched detections
        for j in range(len(detections)):
            if j not in used_detection_indices:
                bbox = detection_boxes[j]
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    "bbox": bbox,
                    "lost_frames": 0,
                    "age": 0,
                }

        return self.tracks

    @staticmethod
    def _calculate_iou(box1: List[float], box2: List[float]) -> float:
        """Calculate IOU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = box1_area + box2_area - intersection

        if union == 0:
            return 0.0

        return intersection / union

    def get_active_tracks(self) -> Dict[int, Dict[str, Any]]:
        """Get all active tracks."""
        return {
            track_id: track
            for track_id, track in self.tracks.items()
            if track.get("lost_frames", self.max_lost) < self.max_lost
        }

    def reset(self):
        """Reset all tracks."""
        self.tracks = {}
        self.frame_count = 0
        self.next_id = 1