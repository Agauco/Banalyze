"""
Court Detector Module

This module detects basketball court keypoints using YOLOv8 Pose model.
Keypoints include court corners, free throw lines, 3-point lines, etc.
"""

import cv2
import numpy as np
from typing import Optional, Dict, List, Tuple
from ultralytics import YOLO


class CourtDetector:
    """
    Detects basketball court keypoints using YOLO Pose model.

    The detector identifies key court features like:
    - Court corners (4 points)
    - Free throw line endpoints (4 points)
    - 3-point line key points (variable)
    - Center circle points (variable)

    These keypoints are used for perspective transformation and distance measurement.
    """

    # Standard basketball court dimensions (in meters)
    # Full court: 28m x 15m (FIBA) or 28.65m x 15.24m (NBA)
    COURT_LENGTH = 28.0  # meters (FIBA standard)
    COURT_WIDTH = 15.0   # meters (FIBA standard)

    # Keypoint names/indices (to be defined based on trained model)
    KEYPOINT_NAMES = [
        "corner_tl",      # Top-left corner
        "corner_tr",      # Top-right corner
        "corner_bl",      # Bottom-left corner
        "corner_br",      # Bottom-right corner
        "ft_left_top",    # Free throw line left top
        "ft_left_bottom", # Free throw line left bottom
        "ft_right_top",   # Free throw line right top
        "ft_right_bottom" # Free throw line right bottom
    ]

    def __init__(
        self,
        model_path: str = 'models/court_keypoints.pt',
        confidence_threshold: float = 0.3,
        use_fallback: bool = True
    ):
        """
        Initialize the court detector.

        Args:
            model_path: Path to YOLOv8 Pose model trained on court keypoints
            confidence_threshold: Minimum confidence for keypoint detection
            use_fallback: If True and model not found, use heuristic detection
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.use_fallback = use_fallback

        # Try to load the model
        self.model = None
        self.model_available = False

        try:
            self.model = YOLO(model_path)
            self.model_available = True
            print(f"✓ Court detector model loaded: {model_path}")
        except Exception as e:
            print(f"⚠ Could not load court keypoints model: {e}")
            if use_fallback:
                print("  Using fallback heuristic detection (court edge detection)")
            else:
                raise

        # Cache for detected keypoints (to avoid re-detection on every frame)
        self.keypoints_cache: Optional[Dict[str, np.ndarray]] = None
        self.cache_frame_number: int = -1
        self.cache_valid_frames: int = 30  # Re-detect every N frames

    def detect_keypoints(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        force_detection: bool = False
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Detect court keypoints in the frame.

        Args:
            frame: Input frame (BGR format)
            frame_number: Current frame number (for caching)
            force_detection: Force re-detection even if cache is valid

        Returns:
            Dictionary mapping keypoint names to [x, y] coordinates, or None if not detected
        """
        # Check cache
        if (not force_detection and
            self.keypoints_cache is not None and
            abs(frame_number - self.cache_frame_number) < self.cache_valid_frames):
            return self.keypoints_cache

        # Detect keypoints
        if self.model_available:
            keypoints = self._detect_with_model(frame)
        elif self.use_fallback:
            keypoints = self._detect_with_heuristic(frame)
        else:
            keypoints = None

        # Update cache
        if keypoints is not None:
            self.keypoints_cache = keypoints
            self.cache_frame_number = frame_number

        return keypoints

    def _detect_with_model(self, frame: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        """
        Detect keypoints using trained YOLO Pose model.

        Args:
            frame: Input frame

        Returns:
            Dictionary of keypoints or None
        """
        try:
            # Run inference
            results = self.model(frame, verbose=False)

            if len(results) == 0 or results[0].keypoints is None:
                return None

            # Get keypoints from first detection (assuming one court per frame)
            keypoints_tensor = results[0].keypoints

            if keypoints_tensor.xy is None or len(keypoints_tensor.xy) == 0:
                return None

            # Extract keypoints (format: [x, y, confidence])
            kpts = keypoints_tensor.xy[0].cpu().numpy()  # First detection

            if keypoints_tensor.conf is not None:
                confs = keypoints_tensor.conf[0].cpu().numpy()
            else:
                confs = np.ones(len(kpts))

            # Build keypoint dictionary
            keypoints_dict = {}
            for i, (kpt, conf) in enumerate(zip(kpts, confs)):
                if conf >= self.confidence_threshold:
                    if i < len(self.KEYPOINT_NAMES):
                        name = self.KEYPOINT_NAMES[i]
                        keypoints_dict[name] = kpt

            return keypoints_dict if len(keypoints_dict) >= 4 else None

        except Exception as e:
            print(f"Error in court detection: {e}")
            return None

    def _detect_with_heuristic(self, frame: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        """
        Fallback heuristic detection using edge detection and line detection.

        This is a simplified approach that tries to find court boundaries
        using computer vision techniques (Canny edges + Hough lines).

        Args:
            frame: Input frame

        Returns:
            Dictionary of estimated keypoints or None
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # Edge detection
            edges = cv2.Canny(blurred, 50, 150)

            # Dilate edges to connect nearby lines
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            # Detect lines using Hough transform
            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi/180,
                threshold=100,
                minLineLength=100,
                maxLineGap=50
            )

            if lines is None or len(lines) < 4:
                return None

            # Find vertical and horizontal lines
            vertical_lines = []
            horizontal_lines = []

            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

                if angle < 20 or angle > 160:  # Horizontal
                    horizontal_lines.append((x1, y1, x2, y2))
                elif 70 < angle < 110:  # Vertical
                    vertical_lines.append((x1, y1, x2, y2))

            if len(vertical_lines) < 2 or len(horizontal_lines) < 2:
                return None

            # Sort lines
            vertical_lines.sort(key=lambda l: min(l[0], l[2]))  # Sort by x
            horizontal_lines.sort(key=lambda l: min(l[1], l[3]))  # Sort by y

            # Get extreme lines (court boundaries)
            left_line = vertical_lines[0]
            right_line = vertical_lines[-1]
            top_line = horizontal_lines[0]
            bottom_line = horizontal_lines[-1]

            # Calculate corner intersections
            tl = self._line_intersection(left_line, top_line)
            tr = self._line_intersection(right_line, top_line)
            bl = self._line_intersection(left_line, bottom_line)
            br = self._line_intersection(right_line, bottom_line)

            # Check if intersections are valid
            if None in [tl, tr, bl, br]:
                return None

            # Build keypoints dictionary with at least the corners
            keypoints = {
                "corner_tl": np.array(tl, dtype=np.float32),
                "corner_tr": np.array(tr, dtype=np.float32),
                "corner_bl": np.array(bl, dtype=np.float32),
                "corner_br": np.array(br, dtype=np.float32)
            }

            return keypoints

        except Exception as e:
            print(f"Error in heuristic court detection: {e}")
            return None

    def _line_intersection(
        self,
        line1: Tuple[float, float, float, float],
        line2: Tuple[float, float, float, float]
    ) -> Optional[Tuple[float, float]]:
        """
        Calculate intersection point of two lines.

        Args:
            line1: First line (x1, y1, x2, y2)
            line2: Second line (x1, y1, x2, y2)

        Returns:
            Intersection point (x, y) or None if lines are parallel
        """
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

        if abs(denom) < 1e-6:  # Lines are parallel
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)

        return (x, y)

    def get_corner_points(
        self,
        keypoints: Optional[Dict[str, np.ndarray]] = None
    ) -> Optional[np.ndarray]:
        """
        Get the four corner points of the court.

        Args:
            keypoints: Keypoints dictionary (if None, uses cached keypoints)

        Returns:
            Array of shape (4, 2) with corner coordinates [TL, TR, BL, BR], or None
        """
        if keypoints is None:
            keypoints = self.keypoints_cache

        if keypoints is None:
            return None

        corners = []
        for corner_name in ["corner_tl", "corner_tr", "corner_bl", "corner_br"]:
            if corner_name in keypoints:
                corners.append(keypoints[corner_name])
            else:
                return None  # Missing corner

        return np.array(corners, dtype=np.float32)

    def visualize_keypoints(
        self,
        frame: np.ndarray,
        keypoints: Optional[Dict[str, np.ndarray]] = None,
        draw_labels: bool = True
    ) -> np.ndarray:
        """
        Draw detected keypoints on the frame for visualization.

        Args:
            frame: Input frame
            keypoints: Keypoints to draw (if None, uses cached keypoints)
            draw_labels: Whether to draw keypoint labels

        Returns:
            Frame with keypoints drawn
        """
        if keypoints is None:
            keypoints = self.keypoints_cache

        if keypoints is None:
            return frame

        annotated = frame.copy()

        # Define colors for different keypoint types
        corner_color = (0, 255, 0)      # Green for corners
        line_color = (255, 0, 0)        # Blue for line points
        other_color = (0, 255, 255)     # Yellow for others

        # Draw keypoints
        for name, point in keypoints.items():
            x, y = int(point[0]), int(point[1])

            # Choose color based on keypoint type
            if "corner" in name:
                color = corner_color
            elif "ft" in name or "line" in name:
                color = line_color
            else:
                color = other_color

            # Draw circle
            cv2.circle(annotated, (x, y), 8, color, -1)
            cv2.circle(annotated, (x, y), 10, color, 2)

            # Draw label
            if draw_labels:
                cv2.putText(
                    annotated,
                    name,
                    (x + 12, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1
                )

        # Draw lines connecting corners
        corners = self.get_corner_points(keypoints)
        if corners is not None:
            # Draw court boundary
            pts = corners.astype(np.int32)
            cv2.polylines(annotated, [pts[[0, 1, 3, 2]]], True, (0, 255, 0), 2)

        return annotated

    def get_court_dimensions(self) -> Tuple[float, float]:
        """
        Get standard court dimensions in meters.

        Returns:
            Tuple of (length, width) in meters
        """
        return (self.COURT_LENGTH, self.COURT_WIDTH)


# Example usage and testing
if __name__ == "__main__":
    """
    Test the court detector on a sample frame or video.
    """
    import sys

    print("Testing Court Detector Module...")

    # Initialize detector with fallback
    detector = CourtDetector(use_fallback=True)

    # Test with a sample video/image
    test_video = "input_videos/sample.mp4"

    try:
        cap = cv2.VideoCapture(test_video)

        if not cap.isOpened():
            print(f"Could not open video: {test_video}")
            print("Testing with synthetic frame...")

            # Create a synthetic basketball court image for testing
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            # Draw a simple court outline
            cv2.rectangle(frame, (200, 100), (1080, 620), (255, 255, 255), 2)
            cv2.line(frame, (640, 100), (640, 620), (255, 255, 255), 2)
            cv2.circle(frame, (640, 360), 80, (255, 255, 255), 2)

        else:
            ret, frame = cap.read()
            cap.release()

            if not ret:
                print("Could not read frame from video")
                sys.exit(1)

        # Detect keypoints
        print("\nDetecting court keypoints...")
        keypoints = detector.detect_keypoints(frame, frame_number=0, force_detection=True)

        if keypoints is None:
            print("❌ No keypoints detected")
        else:
            print(f"✓ Detected {len(keypoints)} keypoints:")
            for name, point in keypoints.items():
                print(f"  {name}: ({point[0]:.1f}, {point[1]:.1f})")

            # Get corner points
            corners = detector.get_corner_points(keypoints)
            if corners is not None:
                print(f"\n✓ Court corners extracted:")
                for i, corner in enumerate(corners):
                    print(f"  Corner {i}: ({corner[0]:.1f}, {corner[1]:.1f})")

            # Visualize
            print("\nVisualizing keypoints...")
            annotated = detector.visualize_keypoints(frame, keypoints)

            # Save output
            output_path = "output/court_detection_test.jpg"
            cv2.imwrite(output_path, annotated)
            print(f"✓ Visualization saved to: {output_path}")

            # Display (if running in environment with display)
            cv2.imshow("Court Detection Test", annotated)
            print("\nPress any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        print("\n✓ Court Detector test complete!")

    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
