"""
Ball Acquisition Module
Determines which player possesses the basketball at any given time.
Designed for OFFLINE video processing - uses two-pass approach for better accuracy.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import supervision as sv
from collections import defaultdict


class BallAcquisition:
    """
    Determines ball possession based on player-ball proximity and containment.
    Uses offline processing: first pass collects data, second pass smooths and detects events.
    """

    def __init__(
        self,
        proximity_threshold: float = 100.0,
        containment_threshold: float = 0.3,
        min_possession_frames: int = 5
    ):
        """
        Initialize Ball Acquisition module.

        Args:
            proximity_threshold: Maximum distance (pixels) for ball to be "near" player
            containment_threshold: Minimum overlap ratio for containment
            min_possession_frames: Minimum frames to consider valid possession (for smoothing)
        """
        self.proximity_threshold = proximity_threshold
        self.containment_threshold = containment_threshold
        self.min_possession_frames = min_possession_frames

        # Storage for raw data (first pass)
        self.possession_history: List[Optional[int]] = []  # player_id per frame
        self.distances_history: List[Dict[int, float]] = []  # {player_id: distance} per frame

        # Storage for player and ball positions
        self.player_positions_history: List[Dict[int, np.ndarray]] = []
        self.ball_positions_history: List[Optional[np.ndarray]] = []

        # Storage for teams (for event detection)
        self.player_teams: Dict[int, int] = {}

        # Events detected during finalization
        self.passes: List[Tuple[int, int, int]] = []  # (frame, from_player, to_player)
        self.steals: List[Tuple[int, int, int]] = []  # (frame, from_player, to_player)

        # Finalized data (after smoothing)
        self.finalized_possession: Optional[List[Optional[int]]] = None
        self.is_finalized = False

    def update(
        self,
        player_detections: sv.Detections,
        ball_position: Optional[np.ndarray],
        player_positions: Dict[int, np.ndarray],
        player_teams: Optional[Dict[int, int]] = None
    ):
        """
        Update possession for current frame (first pass - raw data collection).

        Args:
            player_detections: Detections with tracker IDs and bounding boxes
            ball_position: Ball position [x, y] or None
            player_positions: Dictionary {player_id: position}
            player_teams: Dictionary {player_id: team_id} (optional)
        """
        # Store positions for later analysis
        self.player_positions_history.append(player_positions.copy())
        self.ball_positions_history.append(ball_position)

        # Update team info
        if player_teams:
            self.player_teams.update(player_teams)

        # Calculate possession for this frame
        if ball_position is None or len(player_positions) == 0:
            self.possession_history.append(None)
            self.distances_history.append({})
            return

        # Calculate distances from ball to all players
        distances = {}
        for player_id, player_pos in player_positions.items():
            distance = np.linalg.norm(ball_position - player_pos)
            distances[player_id] = distance

        self.distances_history.append(distances)

        # Find closest player
        closest_player_id = min(distances, key=distances.get)
        closest_distance = distances[closest_player_id]

        # Check if close enough to possess
        if closest_distance <= self.proximity_threshold:
            # Additional check: is ball within player's bounding box area?
            if player_detections.tracker_id is not None:
                for idx, tracker_id in enumerate(player_detections.tracker_id):
                    if int(tracker_id) == closest_player_id:
                        bbox = player_detections.xyxy[idx]
                        if self._is_ball_near_player(ball_position, bbox):
                            self.possession_history.append(closest_player_id)
                            return

            # If no containment check passed, still assign if very close
            if closest_distance <= self.proximity_threshold * 0.5:
                self.possession_history.append(closest_player_id)
            else:
                self.possession_history.append(None)
        else:
            self.possession_history.append(None)

    def finalize(self):
        """
        Finalize possession data after all frames processed (second pass).
        Applies smoothing, filters noise, and detects events.
        """
        if self.is_finalized:
            return

        print("Finalizing ball possession data...")

        # Start with raw possession
        smoothed = self.possession_history.copy()

        # 1. Fill short gaps (ball in flight between same player)
        smoothed = self._fill_possession_gaps(smoothed, max_gap=10)

        # 2. Remove very short possessions (likely noise)
        smoothed = self._remove_short_possessions(smoothed, min_frames=self.min_possession_frames)

        # 3. Detect events (passes and steals)
        self._detect_events(smoothed)

        self.finalized_possession = smoothed
        self.is_finalized = True

        print(f"✓ Finalized possession data")
        print(f"  Total frames: {len(smoothed)}")
        print(f"  Frames with possession: {sum(1 for p in smoothed if p is not None)}")
        print(f"  Passes detected: {len(self.passes)}")
        print(f"  Steals detected: {len(self.steals)}")

    def get_possession(self, frame_idx: int) -> Optional[int]:
        """
        Get ball possession for specific frame.

        Args:
            frame_idx: Frame index

        Returns:
            Player ID who has possession, or None
        """
        if self.is_finalized and self.finalized_possession:
            if 0 <= frame_idx < len(self.finalized_possession):
                return self.finalized_possession[frame_idx]
        else:
            if 0 <= frame_idx < len(self.possession_history):
                return self.possession_history[frame_idx]

        return None

    def get_possession_stats(self) -> Dict:
        """
        Get possession statistics.

        Returns:
            Dictionary with possession stats per player and team
        """
        possession_data = self.finalized_possession if self.is_finalized else self.possession_history

        player_frames = defaultdict(int)
        team_frames = defaultdict(int)

        for possession in possession_data:
            if possession is not None:
                player_frames[possession] += 1
                team_id = self.player_teams.get(possession)
                if team_id:
                    team_frames[team_id] += 1

        total_frames = len(possession_data)
        frames_with_possession = sum(1 for p in possession_data if p is not None)

        return {
            'total_frames': total_frames,
            'frames_with_possession': frames_with_possession,
            'possession_rate': frames_with_possession / total_frames * 100 if total_frames > 0 else 0,
            'player_possession': dict(player_frames),
            'team_possession': dict(team_frames),
            'passes': len(self.passes),
            'steals': len(self.steals)
        }

    def get_events(self) -> Dict[str, List]:
        """
        Get detected events (passes and steals).

        Returns:
            Dictionary with 'passes' and 'steals' lists
        """
        return {
            'passes': self.passes,
            'steals': self.steals
        }

    def _is_ball_near_player(self, ball_pos: np.ndarray, player_bbox: np.ndarray) -> bool:
        """
        Check if ball is near player's bounding box.

        Args:
            ball_pos: Ball position [x, y]
            player_bbox: Player bounding box [x1, y1, x2, y2]

        Returns:
            True if ball is near player
        """
        x1, y1, x2, y2 = player_bbox
        bx, by = ball_pos

        # Expand bbox slightly for tolerance
        margin = 30
        x1 -= margin
        y1 -= margin
        x2 += margin
        y2 += margin

        return x1 <= bx <= x2 and y1 <= by <= y2

    def _fill_possession_gaps(self, possession: List[Optional[int]], max_gap: int = 10) -> List[Optional[int]]:
        """
        Fill short gaps in possession (ball in flight back to same player).

        Args:
            possession: List of possession per frame
            max_gap: Maximum gap size to fill

        Returns:
            Smoothed possession list
        """
        result = possession.copy()

        i = 0
        while i < len(result):
            if result[i] is not None:
                # Found possession start
                player_id = result[i]
                j = i + 1

                # Look ahead for gaps
                while j < len(result):
                    if result[j] == player_id:
                        # Same player - check gap
                        gap_size = j - i - 1
                        if gap_size <= max_gap and gap_size > 0:
                            # Fill the gap
                            for k in range(i + 1, j):
                                if result[k] is None:
                                    result[k] = player_id
                        i = j
                        break
                    elif result[j] is not None:
                        # Different player - stop
                        break
                    j += 1

                if j >= len(result):
                    break
            i += 1

        return result

    def _remove_short_possessions(self, possession: List[Optional[int]], min_frames: int = 5) -> List[Optional[int]]:
        """
        Remove very short possessions (likely noise/errors).

        Args:
            possession: List of possession per frame
            min_frames: Minimum frames for valid possession

        Returns:
            Filtered possession list
        """
        result = possession.copy()

        i = 0
        while i < len(result):
            if result[i] is not None:
                player_id = result[i]
                start = i

                # Count consecutive frames with same player
                while i < len(result) and result[i] == player_id:
                    i += 1

                possession_length = i - start

                # Remove if too short
                if possession_length < min_frames:
                    for j in range(start, i):
                        result[j] = None
            else:
                i += 1

        return result

    def _detect_events(self, possession: List[Optional[int]]):
        """
        Detect passes and steals from possession changes.

        Args:
            possession: Smoothed possession list
        """
        self.passes.clear()
        self.steals.clear()

        prev_player = None

        for frame_idx, current_player in enumerate(possession):
            if current_player is not None and prev_player is not None and current_player != prev_player:
                # Possession changed
                prev_team = self.player_teams.get(prev_player)
                current_team = self.player_teams.get(current_player)

                if prev_team and current_team:
                    if prev_team == current_team:
                        # Same team - it's a pass
                        self.passes.append((frame_idx, prev_player, current_player))
                    else:
                        # Different team - it's a steal/interception
                        self.steals.append((frame_idx, prev_player, current_player))

            if current_player is not None:
                prev_player = current_player

    def reset(self):
        """Reset all data. Useful for processing new videos."""
        self.possession_history.clear()
        self.distances_history.clear()
        self.player_positions_history.clear()
        self.ball_positions_history.clear()
        self.player_teams.clear()
        self.passes.clear()
        self.steals.clear()
        self.finalized_possession = None
        self.is_finalized = False

    def __repr__(self) -> str:
        stats = self.get_possession_stats()
        return (f"BallAcquisition(frames={stats['total_frames']}, "
                f"possession_rate={stats['possession_rate']:.1f}%, "
                f"passes={stats['passes']}, steals={stats['steals']})")


if __name__ == "__main__":
    # Example usage
    print("BallAcquisition Module - Test")
    print("=" * 50)

    # Initialize module
    acquisition = BallAcquisition(
        proximity_threshold=100.0,
        min_possession_frames=5
    )

    print(f"Initialized: {acquisition}")
    print("\nTo use this module in your pipeline:")
    print("1. In first pass (frame by frame):")
    print("   acquisition.update(player_detections, ball_pos, player_positions, teams)")
    print("2. After all frames processed:")
    print("   acquisition.finalize()  # Smooths data and detects events")
    print("3. Query possession for any frame:")
    print("   player_id = acquisition.get_possession(frame_idx)")
    print("4. Get statistics:")
    print("   stats = acquisition.get_possession_stats()")
    print("   events = acquisition.get_events()")
    print("\nNote: This module is designed for offline video processing.")
    print("It performs better analysis by looking at the entire video context.")
