"""
Player Tracker Module
Detects and tracks basketball players across video frames using YOLOv8 and ByteTrack.
"""

from ultralytics import YOLO
import supervision as sv
import numpy as np
from typing import Dict, List, Optional


class PlayerTracker:
    """
    Handles detection and tracking of basketball players in video frames.
    Uses YOLOv8 for detection and ByteTrack for maintaining player IDs across frames.
    """

    def __init__(
        self,
        model_path: str = 'yolov8x.pt',
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.7
    ):
        """
        Initialize the PlayerTracker.

        Args:
            model_path: Path to YOLO model weights (.pt file)
            confidence_threshold: Minimum confidence for detections (0-1)
            iou_threshold: IoU threshold for NMS and tracking
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        # Initialize ByteTrack tracker from supervision
        self.tracker = sv.ByteTrack(
            track_activation_threshold=confidence_threshold,
            lost_track_buffer=30,  # Keep lost tracks for 30 frames
            minimum_matching_threshold=0.8,
            frame_rate=30
        )

        # Store player tracking history for smoothing and statistics
        self.track_history: Dict[int, List[np.ndarray]] = {}

    def detect_players(self, frame: np.ndarray) -> sv.Detections:
        """
        Detect people (players and referees) in a single frame.

        Args:
            frame: Input video frame (BGR format from OpenCV)

        Returns:
            supervision.Detections object containing bounding boxes and metadata
        """
        # Run YOLO inference
        results = self.model(frame, verbose=False)[0]

        # Convert to supervision Detections format
        detections = sv.Detections.from_ultralytics(results)

        # Filter for 'person' class only (class_id = 0 in COCO dataset)
        person_mask = detections.class_id == 0
        detections = detections[person_mask]

        # Apply confidence threshold
        confidence_mask = detections.confidence >= self.confidence_threshold
        detections = detections[confidence_mask]

        return detections

    def track_players(self, frame: np.ndarray) -> sv.Detections:
        """
        Detect and track players across frames, maintaining consistent IDs.

        Args:
            frame: Input video frame (BGR format)

        Returns:
            supervision.Detections with tracker_id assigned to each detection
        """
        # Get detections for current frame
        detections = self.detect_players(frame)

        # Update tracker with new detections
        detections = self.tracker.update_with_detections(detections)

        # Store tracking history for each player
        if detections.tracker_id is not None:
            for idx, tracker_id in enumerate(detections.tracker_id):
                bbox = detections.xyxy[idx]
                center = self._get_bbox_center(bbox)

                if tracker_id not in self.track_history:
                    self.track_history[tracker_id] = []

                self.track_history[tracker_id].append(center)

                # Keep only last 30 positions for memory efficiency
                if len(self.track_history[tracker_id]) > 30:
                    self.track_history[tracker_id].pop(0)

        return detections

    def get_player_positions(self, detections: sv.Detections) -> Dict[int, np.ndarray]:
        """
        Extract player positions (centers of bounding boxes) from detections.

        Args:
            detections: Detections object with tracker IDs

        Returns:
            Dictionary mapping tracker_id to (x, y) position
        """
        positions = {}

        if detections.tracker_id is not None:
            for idx, tracker_id in enumerate(detections.tracker_id):
                bbox = detections.xyxy[idx]
                center = self._get_bbox_center(bbox)
                positions[int(tracker_id)] = center

        return positions

    def get_player_bboxes(self, detections: sv.Detections) -> Dict[int, np.ndarray]:
        """
        Extract player bounding boxes from detections.

        Args:
            detections: Detections object with tracker IDs

        Returns:
            Dictionary mapping tracker_id to [x1, y1, x2, y2] bbox
        """
        bboxes = {}

        if detections.tracker_id is not None:
            for idx, tracker_id in enumerate(detections.tracker_id):
                bbox = detections.xyxy[idx]
                bboxes[int(tracker_id)] = bbox

        return bboxes

    def get_track_history(self, tracker_id: int) -> Optional[List[np.ndarray]]:
        """
        Get position history for a specific player.

        Args:
            tracker_id: ID of the tracked player

        Returns:
            List of (x, y) positions or None if tracker_id not found
        """
        return self.track_history.get(tracker_id)

    def reset_tracker(self):
        """Reset the tracker and clear history. Useful for processing new videos."""
        self.tracker.reset()
        self.track_history.clear()

    @staticmethod
    def _get_bbox_center(bbox: np.ndarray) -> np.ndarray:
        """
        Calculate the center point of a bounding box.

        Args:
            bbox: Bounding box in format [x1, y1, x2, y2]

        Returns:
            Center point as [x, y]
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return np.array([center_x, center_y])

    @staticmethod
    def _get_bbox_bottom_center(bbox: np.ndarray) -> np.ndarray:
        """
        Get the bottom center point of a bounding box (foot position).
        Useful for perspective transformation and distance calculation.

        Args:
            bbox: Bounding box in format [x1, y1, x2, y2]

        Returns:
            Bottom center point as [x, y]
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        bottom_y = y2
        return np.array([center_x, bottom_y])

    def __repr__(self) -> str:
        return (f"PlayerTracker(model={self.model.model_name}, "
                f"conf_thresh={self.confidence_threshold}, "
                f"tracked_players={len(self.track_history)})")


if __name__ == "__main__":
    # Example usage
    import cv2

    print("PlayerTracker Module - Test")
    print("=" * 50)

    # Initialize tracker
    tracker = PlayerTracker(
        model_path='yolov8x.pt',
        confidence_threshold=0.3
    )

    print(f"Initialized: {tracker}")
    print("\nTo use this tracker in your pipeline:")
    print("1. Load video with cv2.VideoCapture()")
    print("2. Call tracker.track_players(frame) for each frame")
    print("3. Use returned detections for annotation and analysis")
