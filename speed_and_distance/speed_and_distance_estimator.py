"""
Speed and Distance Estimator Module

This module calculates player speed and total distance traveled.
Requires ViewTransformer for accurate real-world measurements.
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
from collections import defaultdict, deque


class SpeedAndDistanceEstimator:
    """
    Estimates player speed and total distance traveled.

    Uses ViewTransformer to convert pixel coordinates to real-world meters,
    then calculates speed and cumulative distance for each tracked player.
    """

    def __init__(
        self,
        view_transformer,
        fps: float = 30.0,
        smoothing_window: int = 5,
        max_speed_kmh: float = 35.0
    ):
        """
        Initialize the speed and distance estimator.

        Args:
            view_transformer: ViewTransformer instance (must be calibrated)
            fps: Video frame rate (frames per second)
            smoothing_window: Number of frames for moving average smoothing
            max_speed_kmh: Maximum realistic speed (km/h) - values above are filtered
        """
        self.view_transformer = view_transformer
        self.fps = fps
        self.frame_time = 1.0 / fps  # Time per frame in seconds
        self.smoothing_window = smoothing_window
        self.max_speed_kmh = max_speed_kmh

        # Player tracking data
        # Format: player_id -> list of positions (in image coordinates)
        self.position_history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=smoothing_window * 2)
        )

        # Cumulative distance traveled (in meters)
        self.total_distance: Dict[int, float] = defaultdict(float)

        # Current speed (in km/h)
        self.current_speed: Dict[int, float] = defaultdict(float)

        # Speed history for smoothing
        self.speed_history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=smoothing_window)
        )

        # Frame counter
        self.frame_count = 0

        print(f"✓ Speed and Distance Estimator initialized (FPS: {fps})")

    def update(
        self,
        player_positions: Dict[int, np.ndarray],
        frame_number: Optional[int] = None
    ):
        """
        Update speed and distance calculations for current frame.

        Args:
            player_positions: Dictionary mapping player_id to position [x, y] in image coords
            frame_number: Current frame number (optional, auto-increments if None)
        """
        if frame_number is not None:
            self.frame_count = frame_number
        else:
            self.frame_count += 1

        # Check if view transformer is calibrated
        if not self.view_transformer.is_calibrated:
            # Can't calculate without calibration
            return

        # Update each player
        for player_id, current_position in player_positions.items():
            # Add position to history
            self.position_history[player_id].append(current_position.copy())

            # Need at least 2 positions to calculate speed/distance
            if len(self.position_history[player_id]) < 2:
                continue

            # Get previous position
            previous_position = self.position_history[player_id][-2]

            # Calculate distance moved (in meters)
            distance_moved = self.view_transformer.pixel_distance_to_meters(
                previous_position,
                current_position
            )

            if distance_moved is None:
                continue

            # Calculate instantaneous speed
            speed_kmh = self.view_transformer.calculate_speed(
                previous_position,
                current_position,
                self.frame_time
            )

            if speed_kmh is None:
                continue

            # Filter unrealistic speeds
            if speed_kmh > self.max_speed_kmh:
                # Use previous speed if available
                if len(self.speed_history[player_id]) > 0:
                    speed_kmh = self.speed_history[player_id][-1]
                else:
                    speed_kmh = 0.0

            # Add to speed history
            self.speed_history[player_id].append(speed_kmh)

            # Calculate smoothed speed (moving average)
            smoothed_speed = np.mean(list(self.speed_history[player_id]))

            # Update current speed
            self.current_speed[player_id] = smoothed_speed

            # Update total distance
            # Only add distance if speed is reasonable (avoid tracking errors)
            if speed_kmh <= self.max_speed_kmh:
                self.total_distance[player_id] += distance_moved

    def get_speed(self, player_id: int) -> float:
        """
        Get current speed for a player.

        Args:
            player_id: Player ID

        Returns:
            Current speed in km/h, or 0.0 if not available
        """
        return self.current_speed.get(player_id, 0.0)

    def get_distance(self, player_id: int) -> float:
        """
        Get total distance traveled by a player.

        Args:
            player_id: Player ID

        Returns:
            Total distance in meters, or 0.0 if not available
        """
        return self.total_distance.get(player_id, 0.0)

    def get_all_speeds(self) -> Dict[int, float]:
        """
        Get current speeds for all tracked players.

        Returns:
            Dictionary mapping player_id to speed (km/h)
        """
        return dict(self.current_speed)

    def get_all_distances(self) -> Dict[int, float]:
        """
        Get total distances for all tracked players.

        Returns:
            Dictionary mapping player_id to distance (meters)
        """
        return dict(self.total_distance)

    def get_statistics(self) -> Dict[str, any]:
        """
        Get overall statistics.

        Returns:
            Dictionary with summary statistics
        """
        if len(self.current_speed) == 0:
            return {
                'num_players': 0,
                'avg_speed': 0.0,
                'max_speed': 0.0,
                'total_distance_all': 0.0,
                'avg_distance': 0.0
            }

        speeds = list(self.current_speed.values())
        distances = list(self.total_distance.values())

        return {
            'num_players': len(speeds),
            'avg_speed': np.mean(speeds) if speeds else 0.0,
            'max_speed': np.max(speeds) if speeds else 0.0,
            'min_speed': np.min(speeds) if speeds else 0.0,
            'total_distance_all': np.sum(distances) if distances else 0.0,
            'avg_distance': np.mean(distances) if distances else 0.0,
            'max_distance': np.max(distances) if distances else 0.0
        }

    def get_player_statistics(self, player_id: int) -> Dict[str, any]:
        """
        Get detailed statistics for a specific player.

        Args:
            player_id: Player ID

        Returns:
            Dictionary with player statistics
        """
        if player_id not in self.current_speed:
            return {
                'player_id': player_id,
                'current_speed': 0.0,
                'total_distance': 0.0,
                'avg_speed': 0.0,
                'max_speed': 0.0,
                'num_frames': 0
            }

        speed_hist = list(self.speed_history.get(player_id, []))

        return {
            'player_id': player_id,
            'current_speed': self.current_speed[player_id],
            'total_distance': self.total_distance[player_id],
            'avg_speed': np.mean(speed_hist) if speed_hist else 0.0,
            'max_speed': np.max(speed_hist) if speed_hist else 0.0,
            'num_frames': len(self.position_history.get(player_id, []))
        }

    def reset(self):
        """Reset all tracking data."""
        self.position_history.clear()
        self.total_distance.clear()
        self.current_speed.clear()
        self.speed_history.clear()
        self.frame_count = 0
        print("✓ Speed and Distance Estimator reset")

    def reset_player(self, player_id: int):
        """
        Reset data for a specific player.

        Args:
            player_id: Player ID to reset
        """
        if player_id in self.position_history:
            del self.position_history[player_id]
        if player_id in self.total_distance:
            del self.total_distance[player_id]
        if player_id in self.current_speed:
            del self.current_speed[player_id]
        if player_id in self.speed_history:
            del self.speed_history[player_id]

    def draw_speed_on_frame(
        self,
        frame: np.ndarray,
        player_positions: Dict[int, np.ndarray],
        draw_distance: bool = True
    ) -> np.ndarray:
        """
        Draw speed (and optionally distance) information on frame.

        Args:
            frame: Input frame
            player_positions: Current player positions (image coordinates)
            draw_distance: Whether to also draw total distance

        Returns:
            Frame with speed/distance annotations
        """
        import cv2

        annotated = frame.copy()

        for player_id, position in player_positions.items():
            speed = self.get_speed(player_id)
            distance = self.get_distance(player_id)

            # Position for text (above player)
            x, y = int(position[0]), int(position[1])
            text_y = y - 50

            # Draw speed
            speed_text = f"{speed:.1f} km/h"
            cv2.putText(
                annotated,
                speed_text,
                (x - 40, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )

            # Draw distance if requested
            if draw_distance:
                distance_text = f"{distance:.0f}m"
                cv2.putText(
                    annotated,
                    distance_text,
                    (x - 30, text_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 255),
                    1
                )

        return annotated

    def export_data(self) -> Dict[int, Dict[str, any]]:
        """
        Export all data for external analysis.

        Returns:
            Dictionary mapping player_id to their complete statistics
        """
        export = {}

        for player_id in self.current_speed.keys():
            export[player_id] = self.get_player_statistics(player_id)

        return export


# Example usage and testing
if __name__ == "__main__":
    """
    Test the speed and distance estimator with sample data.
    """
    import sys
    from pathlib import Path

    # Import view transformer for testing
    sys.path.append(str(Path(__file__).parent.parent))
    from view_transformer.view_transformer import ViewTransformer

    print("Testing Speed and Distance Estimator Module...")

    # Initialize view transformer
    transformer = ViewTransformer(
        court_length=28.0,
        court_width=15.0
    )

    # Calibrate with sample corners
    source_corners = np.array([
        [300, 200],
        [980, 180],
        [150, 650],
        [1130, 670]
    ], dtype=np.float32)

    print("\nCalibrating view transformer...")
    if not transformer.calibrate(source_corners):
        print("❌ Calibration failed")
        sys.exit(1)

    print("✓ View transformer calibrated")

    # Initialize speed estimator
    estimator = SpeedAndDistanceEstimator(
        view_transformer=transformer,
        fps=30.0,
        smoothing_window=5
    )

    # Simulate player movement over multiple frames
    print("\nSimulating player movement over 100 frames...")

    # Player 1: Moving from left to right
    # Player 2: Moving in a circle

    for frame in range(100):
        # Simulate positions
        player_positions = {
            1: np.array([300 + frame * 5, 400], dtype=np.float32),  # Moving right
            2: np.array([
                640 + 100 * np.cos(frame * 0.1),
                400 + 100 * np.sin(frame * 0.1)
            ], dtype=np.float32)  # Circular motion
        }

        # Update estimator
        estimator.update(player_positions)

    # Get results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)

    # Overall statistics
    overall_stats = estimator.get_statistics()
    print("\nOverall Statistics:")
    print(f"  Players tracked: {overall_stats['num_players']}")
    print(f"  Average speed: {overall_stats['avg_speed']:.2f} km/h")
    print(f"  Maximum speed: {overall_stats['max_speed']:.2f} km/h")
    print(f"  Total distance (all): {overall_stats['total_distance_all']:.2f} m")

    # Per-player statistics
    print("\nPer-Player Statistics:")
    for player_id in [1, 2]:
        stats = estimator.get_player_statistics(player_id)
        print(f"\n  Player {player_id}:")
        print(f"    Current speed: {stats['current_speed']:.2f} km/h")
        print(f"    Average speed: {stats['avg_speed']:.2f} km/h")
        print(f"    Max speed: {stats['max_speed']:.2f} km/h")
        print(f"    Total distance: {stats['total_distance']:.2f} m")
        print(f"    Frames tracked: {stats['num_frames']}")

    # Export data
    print("\nExporting data...")
    exported = estimator.export_data()
    print(f"✓ Exported data for {len(exported)} players")

    print("\n✓ Speed and Distance Estimator test complete!")
