"""
Ball Tracker Module
Detects and tracks basketball across video frames using YOLOv8.
Includes interpolation for missing detections (motion blur, occlusion).
"""

from ultralytics import YOLO
import supervision as sv
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class BallTracker:
    """
    Handles detection and tracking of basketball in video frames.
    Uses YOLOv8 for detection and implements interpolation for missing frames.
    """

    def __init__(
        self,
        model_path: str = 'yolov8x.pt',
        confidence_threshold: float = 0.15,
        max_interpolation_frames: int = 10
    ):
        """
        Initialize the BallTracker.

        Args:
            model_path: Path to YOLO model weights (.pt file)
            confidence_threshold: Minimum confidence for ball detections (lower than players due to small size)
            max_interpolation_frames: Maximum number of frames to interpolate missing ball positions
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.max_interpolation_frames = max_interpolation_frames

        # Store ball detection history for interpolation
        self.ball_positions: List[Optional[np.ndarray]] = []
        self.ball_detections_history: List[Optional[sv.Detections]] = []

        # COCO dataset class IDs
        self.SPORTS_BALL_CLASS_ID = 32  # 'sports ball' in COCO

    def detect_ball(self, frame: np.ndarray) -> Optional[sv.Detections]:
        """
        Detect basketball in a single frame.

        Args:
            frame: Input video frame (BGR format from OpenCV)

        Returns:
            supervision.Detections object with single ball detection, or None if not detected
        """
        # Run YOLO inference
        results = self.model(frame, verbose=False)[0]

        # Convert to supervision Detections format
        detections = sv.Detections.from_ultralytics(results)

        # Filter for 'sports ball' class only
        ball_mask = detections.class_id == self.SPORTS_BALL_CLASS_ID
        detections = detections[ball_mask]

        # Apply confidence threshold
        confidence_mask = detections.confidence >= self.confidence_threshold
        detections = detections[confidence_mask]

        # If multiple balls detected, take the one with highest confidence
        if len(detections) > 1:
            best_idx = np.argmax(detections.confidence)
            detections = detections[best_idx:best_idx+1]

        # Return None if no ball detected
        if len(detections) == 0:
            return None

        return detections

    def track_ball(self, frame: np.ndarray) -> Optional[sv.Detections]:
        """
        Detect and track ball, with interpolation for missing detections.

        Args:
            frame: Input video frame (BGR format)

        Returns:
            supervision.Detections with ball position (may be interpolated)
        """
        # Get detection for current frame
        detection = self.detect_ball(frame)

        # Store detection in history
        self.ball_detections_history.append(detection)

        # Extract position
        if detection is not None and len(detection) > 0:
            position = self._get_bbox_center(detection.xyxy[0])
        else:
            position = None

        self.ball_positions.append(position)

        return detection

    def interpolate_ball_positions(self) -> List[Optional[np.ndarray]]:
        """
        Interpolate missing ball positions using linear interpolation.

        Returns:
            List of ball positions with interpolated values filled in
        """
        # Convert to pandas DataFrame for easy interpolation
        positions_array = np.array([
            pos if pos is not None else [np.nan, np.nan]
            for pos in self.ball_positions
        ])

        df = pd.DataFrame(positions_array, columns=['x', 'y'])

        # Interpolate missing values (linear interpolation)
        df['x'] = df['x'].interpolate(method='linear', limit=self.max_interpolation_frames)
        df['y'] = df['y'].interpolate(method='linear', limit=self.max_interpolation_frames)

        # Fill forward/backward for values at edges
        df = df.fillna(method='ffill', limit=self.max_interpolation_frames)
        df = df.fillna(method='bfill', limit=self.max_interpolation_frames)

        # Convert back to list of positions
        interpolated_positions = []
        for idx, row in df.iterrows():
            if pd.notna(row['x']) and pd.notna(row['y']):
                interpolated_positions.append(np.array([row['x'], row['y']]))
            else:
                interpolated_positions.append(None)

        return interpolated_positions

    def get_ball_position(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get ball position for a specific frame (with interpolation applied).

        Args:
            frame_idx: Frame index

        Returns:
            Ball position [x, y] or None if not available
        """
        if frame_idx >= len(self.ball_positions):
            return None

        return self.ball_positions[frame_idx]

    def get_interpolated_ball_positions(self) -> List[Optional[np.ndarray]]:
        """
        Get all ball positions with interpolation applied.

        Returns:
            List of interpolated ball positions
        """
        return self.interpolate_ball_positions()

    def apply_interpolation_to_history(self):
        """
        Apply interpolation to ball positions and update internal history.
        Call this after processing all frames before accessing positions.
        """
        self.ball_positions = self.interpolate_ball_positions()

    def get_ball_bbox(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get ball bounding box for a specific frame.

        Args:
            frame_idx: Frame index

        Returns:
            Bounding box [x1, y1, x2, y2] or None if not detected
        """
        if frame_idx >= len(self.ball_detections_history):
            return None

        detection = self.ball_detections_history[frame_idx]

        if detection is not None and len(detection) > 0:
            return detection.xyxy[0]

        return None

    def create_interpolated_detections(self, frame_idx: int, bbox_size: int = 20) -> Optional[sv.Detections]:
        """
        Create a detection object for interpolated ball position.
        Useful for visualization when ball wasn't detected but position was interpolated.

        Args:
            frame_idx: Frame index
            bbox_size: Size of bounding box to create around interpolated position

        Returns:
            sv.Detections object with interpolated ball position
        """
        position = self.get_ball_position(frame_idx)

        if position is None:
            return None

        # Check if this was an actual detection or interpolated
        if self.ball_detections_history[frame_idx] is not None:
            return self.ball_detections_history[frame_idx]

        # Create synthetic bounding box around interpolated position
        x, y = position
        half_size = bbox_size / 2

        xyxy = np.array([[
            x - half_size,
            y - half_size,
            x + half_size,
            y + half_size
        ]])

        # Create detection with low confidence to indicate it's interpolated
        return sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.1]),  # Low confidence indicates interpolation
            class_id=np.array([self.SPORTS_BALL_CLASS_ID])
        )

    def get_detection_statistics(self) -> Dict[str, float]:
        """
        Get statistics about ball detection quality.

        Returns:
            Dictionary with detection statistics
        """
        total_frames = len(self.ball_detections_history)
        detected_frames = sum(1 for d in self.ball_detections_history if d is not None)

        if total_frames == 0:
            return {
                'total_frames': 0,
                'detected_frames': 0,
                'detection_rate': 0.0,
                'missing_frames': 0
            }

        return {
            'total_frames': total_frames,
            'detected_frames': detected_frames,
            'detection_rate': detected_frames / total_frames * 100,
            'missing_frames': total_frames - detected_frames
        }

    def reset_tracker(self):
        """Reset the tracker and clear history. Useful for processing new videos."""
        self.ball_positions.clear()
        self.ball_detections_history.clear()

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
    def calculate_ball_speed(positions: List[np.ndarray], fps: float, pixels_to_meters: float = 0.1) -> List[float]:
        """
        Calculate ball speed between consecutive positions.

        Args:
            positions: List of ball positions [(x1, y1), (x2, y2), ...]
            fps: Video frame rate
            pixels_to_meters: Conversion factor from pixels to meters

        Returns:
            List of speeds in m/s
        """
        speeds = []

        for i in range(1, len(positions)):
            if positions[i] is not None and positions[i-1] is not None:
                # Calculate distance in pixels
                distance_pixels = np.linalg.norm(positions[i] - positions[i-1])

                # Convert to meters
                distance_meters = distance_pixels * pixels_to_meters

                # Calculate speed (distance per frame * fps = distance per second)
                speed = distance_meters * fps
                speeds.append(speed)
            else:
                speeds.append(0.0)

        return speeds

    def __repr__(self) -> str:
        stats = self.get_detection_statistics()
        return (f"BallTracker(model={self.model.model_name}, "
                f"conf_thresh={self.confidence_threshold}, "
                f"detection_rate={stats['detection_rate']:.1f}%)")


if __name__ == "__main__":
    # Example usage
    import cv2

    print("BallTracker Module - Test")
    print("=" * 50)

    # Initialize tracker
    tracker = BallTracker(
        model_path='yolov8x.pt',
        confidence_threshold=0.15
    )

    print(f"Initialized: {tracker}")
    print("\nTo use this tracker in your pipeline:")
    print("1. Load video with cv2.VideoCapture()")
    print("2. Call tracker.track_ball(frame) for each frame")
    print("3. After all frames: tracker.apply_interpolation_to_history()")
    print("4. Use tracker.get_ball_position(frame_idx) to get positions")
    print("\nNote: Ball detection works best with:")
    print("  - Clear view of the ball")
    print("  - Good lighting conditions")
    print("  - Fine-tuned model (best_ball.pt) for better accuracy")
