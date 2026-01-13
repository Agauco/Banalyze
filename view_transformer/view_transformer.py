"""
View Transformer Module

This module handles perspective transformation from camera view to tactical 2D top-down view.
Uses homography to convert pixel coordinates to real-world coordinates (meters).
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict


class ViewTransformer:
    """
    Transforms perspective from camera view to tactical 2D top-down view.

    Uses homography matrix computed from court keypoints to:
    - Convert pixel coordinates to real-world meters
    - Measure actual distances and speeds
    - Generate tactical mini-map visualization
    """

    def __init__(
        self,
        court_length: float = 28.0,
        court_width: float = 15.0,
        tactical_view_width: int = 500,
        tactical_view_height: int = 940
    ):
        """
        Initialize the view transformer.

        Args:
            court_length: Basketball court length in meters (FIBA: 28m, NBA: 28.65m)
            court_width: Basketball court width in meters (FIBA: 15m, NBA: 15.24m)
            tactical_view_width: Width of tactical view image in pixels
            tactical_view_height: Height of tactical view image in pixels
        """
        self.court_length = court_length  # meters
        self.court_width = court_width    # meters

        # Tactical view dimensions (pixels)
        self.tactical_width = tactical_view_width
        self.tactical_height = tactical_view_height

        # Homography matrices
        self.homography_matrix: Optional[np.ndarray] = None
        self.inverse_homography_matrix: Optional[np.ndarray] = None

        # Calibration status
        self.is_calibrated = False

        # Pixels per meter in tactical view
        self.pixels_per_meter_x = tactical_view_width / court_width
        self.pixels_per_meter_y = tactical_view_height / court_length

        print(f"✓ View Transformer initialized (Court: {court_length}x{court_width}m)")

    def calibrate(
        self,
        source_points: np.ndarray,
        use_full_court: bool = True
    ) -> bool:
        """
        Calibrate the transformer using court corner points.

        Args:
            source_points: Array of 4 court corner points in image space (pixels)
                          Expected order: [top-left, top-right, bottom-left, bottom-right]
            use_full_court: If True, map to full court; if False, map to half court

        Returns:
            True if calibration successful, False otherwise
        """
        if source_points is None or len(source_points) != 4:
            print("❌ Calibration failed: Need exactly 4 corner points")
            return False

        # Define destination points in tactical view (pixels)
        # Map court corners to tactical view corners with some margin
        margin = 20

        if use_full_court:
            # Full court mapping
            dst_points = np.array([
                [margin, margin],                                    # Top-left
                [self.tactical_width - margin, margin],             # Top-right
                [margin, self.tactical_height - margin],            # Bottom-left
                [self.tactical_width - margin, self.tactical_height - margin]  # Bottom-right
            ], dtype=np.float32)
        else:
            # Half court mapping (for single-basket view)
            dst_points = np.array([
                [margin, margin],
                [self.tactical_width - margin, margin],
                [margin, self.tactical_height - margin],
                [self.tactical_width - margin, self.tactical_height - margin]
            ], dtype=np.float32)

        # Ensure source points are float32
        src_points = np.array(source_points, dtype=np.float32)

        try:
            # Calculate homography matrix (from image to tactical view)
            self.homography_matrix = cv2.getPerspectiveTransform(src_points, dst_points)

            # Calculate inverse (from tactical view to image)
            self.inverse_homography_matrix = cv2.getPerspectiveTransform(dst_points, src_points)

            self.is_calibrated = True
            print("✓ View transformer calibrated successfully")
            return True

        except Exception as e:
            print(f"❌ Calibration failed: {e}")
            self.is_calibrated = False
            return False

    def transform_point(
        self,
        point: np.ndarray,
        to_tactical: bool = True
    ) -> Optional[np.ndarray]:
        """
        Transform a single point between views.

        Args:
            point: Point coordinates [x, y]
            to_tactical: If True, transform image->tactical; if False, tactical->image

        Returns:
            Transformed point [x, y] or None if not calibrated
        """
        if not self.is_calibrated:
            return None

        # Choose appropriate matrix
        H = self.homography_matrix if to_tactical else self.inverse_homography_matrix

        # Convert point to homogeneous coordinates
        point_h = np.array([point[0], point[1], 1.0], dtype=np.float32)

        # Apply transformation
        transformed_h = H @ point_h

        # Convert back to 2D
        if abs(transformed_h[2]) < 1e-6:
            return None

        transformed = np.array([
            transformed_h[0] / transformed_h[2],
            transformed_h[1] / transformed_h[2]
        ])

        return transformed

    def transform_points(
        self,
        points: np.ndarray,
        to_tactical: bool = True
    ) -> Optional[np.ndarray]:
        """
        Transform multiple points between views.

        Args:
            points: Array of points, shape (N, 2)
            to_tactical: If True, transform image->tactical; if False, tactical->image

        Returns:
            Transformed points, shape (N, 2), or None if not calibrated
        """
        if not self.is_calibrated or points is None or len(points) == 0:
            return None

        # Use cv2.perspectiveTransform (faster for multiple points)
        points_reshaped = points.reshape(-1, 1, 2).astype(np.float32)

        H = self.homography_matrix if to_tactical else self.inverse_homography_matrix

        transformed = cv2.perspectiveTransform(points_reshaped, H)

        return transformed.reshape(-1, 2)

    def pixel_distance_to_meters(
        self,
        point1: np.ndarray,
        point2: np.ndarray
    ) -> Optional[float]:
        """
        Calculate real-world distance between two points in image space.

        Args:
            point1: First point in image coordinates [x, y]
            point2: Second point in image coordinates [x, y]

        Returns:
            Distance in meters, or None if not calibrated
        """
        if not self.is_calibrated:
            return None

        # Transform both points to tactical view
        p1_tactical = self.transform_point(point1, to_tactical=True)
        p2_tactical = self.transform_point(point2, to_tactical=True)

        if p1_tactical is None or p2_tactical is None:
            return None

        # Calculate distance in tactical view (pixels)
        pixel_distance = np.linalg.norm(p2_tactical - p1_tactical)

        # Convert to meters using average pixels per meter
        avg_pixels_per_meter = (self.pixels_per_meter_x + self.pixels_per_meter_y) / 2
        meters = pixel_distance / avg_pixels_per_meter

        return meters

    def calculate_speed(
        self,
        point1: np.ndarray,
        point2: np.ndarray,
        time_delta: float
    ) -> Optional[float]:
        """
        Calculate speed between two points.

        Args:
            point1: Starting point in image coordinates [x, y]
            point2: Ending point in image coordinates [x, y]
            time_delta: Time elapsed in seconds

        Returns:
            Speed in km/h, or None if not calibrated or invalid time
        """
        if time_delta <= 0:
            return None

        # Calculate distance in meters
        distance_meters = self.pixel_distance_to_meters(point1, point2)

        if distance_meters is None:
            return None

        # Calculate speed (m/s -> km/h)
        speed_mps = distance_meters / time_delta
        speed_kmh = speed_mps * 3.6

        return speed_kmh

    def create_tactical_view(
        self,
        draw_court: bool = True,
        court_color: Tuple[int, int, int] = (50, 120, 50),
        line_color: Tuple[int, int, int] = (255, 255, 255)
    ) -> np.ndarray:
        """
        Create a blank tactical view image with court markings.

        Args:
            draw_court: Whether to draw court lines
            court_color: Background color (BGR)
            line_color: Court lines color (BGR)

        Returns:
            Tactical view image (BGR)
        """
        # Create blank image with court color
        tactical_view = np.full(
            (self.tactical_height, self.tactical_width, 3),
            court_color,
            dtype=np.uint8
        )

        if not draw_court:
            return tactical_view

        margin = 20

        # Court boundary
        cv2.rectangle(
            tactical_view,
            (margin, margin),
            (self.tactical_width - margin, self.tactical_height - margin),
            line_color,
            2
        )

        # Center line
        center_y = self.tactical_height // 2
        cv2.line(
            tactical_view,
            (margin, center_y),
            (self.tactical_width - margin, center_y),
            line_color,
            2
        )

        # Center circle
        cv2.circle(
            tactical_view,
            (self.tactical_width // 2, center_y),
            int(1.8 * self.pixels_per_meter_x),  # 1.8m radius
            line_color,
            2
        )

        # 3-point arcs (simplified)
        # Top basket
        basket_top_y = margin + int(1.575 * self.pixels_per_meter_y)
        cv2.ellipse(
            tactical_view,
            (self.tactical_width // 2, basket_top_y),
            (int(6.75 * self.pixels_per_meter_x), int(6.75 * self.pixels_per_meter_y)),
            0, 30, 150,
            line_color,
            2
        )

        # Bottom basket
        basket_bottom_y = self.tactical_height - margin - int(1.575 * self.pixels_per_meter_y)
        cv2.ellipse(
            tactical_view,
            (self.tactical_width // 2, basket_bottom_y),
            (int(6.75 * self.pixels_per_meter_x), int(6.75 * self.pixels_per_meter_y)),
            180, 30, 150,
            line_color,
            2
        )

        # Free throw circles
        ft_radius = int(1.8 * self.pixels_per_meter_x)
        ft_top_y = margin + int(5.8 * self.pixels_per_meter_y)
        ft_bottom_y = self.tactical_height - margin - int(5.8 * self.pixels_per_meter_y)

        cv2.circle(tactical_view, (self.tactical_width // 2, ft_top_y), ft_radius, line_color, 2)
        cv2.circle(tactical_view, (self.tactical_width // 2, ft_bottom_y), ft_radius, line_color, 2)

        return tactical_view

    def add_players_to_tactical_view(
        self,
        tactical_view: np.ndarray,
        player_positions: Dict[int, np.ndarray],
        player_colors: Dict[int, Tuple[int, int, int]],
        draw_labels: bool = True
    ) -> np.ndarray:
        """
        Add player positions to tactical view.

        Args:
            tactical_view: Base tactical view image
            player_positions: Dictionary mapping player_id to image coordinates [x, y]
            player_colors: Dictionary mapping player_id to color (BGR)
            draw_labels: Whether to draw player ID labels

        Returns:
            Tactical view with players drawn
        """
        if not self.is_calibrated:
            return tactical_view

        view = tactical_view.copy()

        for player_id, position in player_positions.items():
            # Transform to tactical coordinates
            tactical_pos = self.transform_point(position, to_tactical=True)

            if tactical_pos is None:
                continue

            x, y = int(tactical_pos[0]), int(tactical_pos[1])

            # Get color
            color = player_colors.get(player_id, (255, 255, 255))

            # Draw player circle
            cv2.circle(view, (x, y), 8, color, -1)
            cv2.circle(view, (x, y), 10, color, 2)

            # Draw label
            if draw_labels:
                cv2.putText(
                    view,
                    str(player_id),
                    (x + 12, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

        return view

    def add_ball_to_tactical_view(
        self,
        tactical_view: np.ndarray,
        ball_position: np.ndarray,
        ball_color: Tuple[int, int, int] = (0, 140, 255)
    ) -> np.ndarray:
        """
        Add ball position to tactical view.

        Args:
            tactical_view: Base tactical view image
            ball_position: Ball position in image coordinates [x, y]
            ball_color: Ball color (BGR)

        Returns:
            Tactical view with ball drawn
        """
        if not self.is_calibrated or ball_position is None:
            return tactical_view

        view = tactical_view.copy()

        # Transform to tactical coordinates
        tactical_pos = self.transform_point(ball_position, to_tactical=True)

        if tactical_pos is None:
            return view

        x, y = int(tactical_pos[0]), int(tactical_pos[1])

        # Draw ball
        cv2.circle(view, (x, y), 6, ball_color, -1)
        cv2.circle(view, (x, y), 8, ball_color, 2)

        return view

    def get_calibration_status(self) -> Dict[str, any]:
        """
        Get calibration status and parameters.

        Returns:
            Dictionary with calibration info
        """
        return {
            'is_calibrated': self.is_calibrated,
            'court_length_m': self.court_length,
            'court_width_m': self.court_width,
            'tactical_view_size': (self.tactical_width, self.tactical_height),
            'pixels_per_meter': (self.pixels_per_meter_x, self.pixels_per_meter_y)
        }


# Example usage and testing
if __name__ == "__main__":
    """
    Test the view transformer with sample data.
    """
    import sys
    from pathlib import Path

    print("Testing View Transformer Module...")

    # Initialize transformer
    transformer = ViewTransformer(
        court_length=28.0,
        court_width=15.0,
        tactical_view_width=500,
        tactical_view_height=940
    )

    # Simulate court corner points (from a typical camera view)
    # These would normally come from CourtDetector
    source_corners = np.array([
        [300, 200],   # Top-left corner
        [980, 180],   # Top-right corner
        [150, 650],   # Bottom-left corner
        [1130, 670]   # Bottom-right corner
    ], dtype=np.float32)

    # Calibrate transformer
    print("\nCalibrating with sample court corners...")
    success = transformer.calibrate(source_corners)

    if not success:
        print("❌ Calibration failed")
        sys.exit(1)

    print("✓ Calibration successful")
    print(f"Status: {transformer.get_calibration_status()}")

    # Create tactical view
    print("\nCreating tactical view...")
    tactical_view = transformer.create_tactical_view()

    # Test point transformation
    print("\nTesting point transformation...")
    test_point = np.array([640, 400])  # Center of typical HD frame
    transformed = transformer.transform_point(test_point, to_tactical=True)

    if transformed is not None:
        print(f"  Original point: {test_point}")
        print(f"  Transformed point: {transformed}")

        # Transform back
        back_transformed = transformer.transform_point(transformed, to_tactical=False)
        print(f"  Back-transformed: {back_transformed}")

    # Test distance calculation
    print("\nTesting distance measurement...")
    point_a = np.array([400, 300])
    point_b = np.array([600, 500])
    distance = transformer.pixel_distance_to_meters(point_a, point_b)

    if distance is not None:
        print(f"  Distance between {point_a} and {point_b}: {distance:.2f} meters")

    # Test speed calculation
    print("\nTesting speed calculation...")
    speed = transformer.calculate_speed(point_a, point_b, time_delta=1.0)
    if speed is not None:
        print(f"  Speed over 1 second: {speed:.2f} km/h")

    # Add sample players to tactical view
    print("\nAdding sample players to tactical view...")
    player_positions = {
        1: np.array([400, 300]),
        2: np.array([500, 350]),
        3: np.array([600, 400]),
        4: np.array([700, 450]),
        5: np.array([800, 500])
    }

    player_colors = {
        1: (255, 0, 0),    # Blue - Team 1
        2: (255, 0, 0),
        3: (255, 0, 0),
        4: (0, 0, 255),    # Red - Team 2
        5: (0, 0, 255)
    }

    tactical_with_players = transformer.add_players_to_tactical_view(
        tactical_view,
        player_positions,
        player_colors
    )

    # Add ball
    ball_position = np.array([640, 400])
    tactical_final = transformer.add_ball_to_tactical_view(
        tactical_with_players,
        ball_position
    )

    # Save output
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "tactical_view_test.jpg"

    cv2.imwrite(str(output_path), tactical_final)
    print(f"\n✓ Tactical view saved to: {output_path}")

    # Display
    cv2.imshow("Tactical View Test", tactical_final)
    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n✓ View Transformer test complete!")
