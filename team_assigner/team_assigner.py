"""
Team Assigner Module
Assigns players to teams based on jersey color using K-Means clustering.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
import supervision as sv
from typing import Dict, Optional, Tuple, List


class TeamAssigner:
    """
    Assigns basketball players to teams (Team A or Team B) based on jersey colors.
    Uses K-Means clustering on player image crops to determine dominant colors.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        sampling_ratio: float = 0.5
    ):
        """
        Initialize the TeamAssigner.

        Args:
            n_clusters: Number of color clusters for K-Means (typically 3: jersey, shorts, skin)
            sampling_ratio: Ratio of pixels to sample for clustering (0-1, lower = faster)
        """
        self.n_clusters = n_clusters
        self.sampling_ratio = sampling_ratio

        # Cache for player team assignments {tracker_id: team_id}
        self.player_teams: Dict[int, int] = {}

        # Team color representatives (BGR format)
        self.team_colors: Dict[int, np.ndarray] = {}

        # Team statistics
        self.team_stats: Dict[int, Dict] = {
            1: {'players': [], 'color': None},
            2: {'players': [], 'color': None}
        }

    def get_player_color(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        focus_region: str = 'upper'
    ) -> np.ndarray:
        """
        Extract dominant color from player's jersey.

        Args:
            frame: Video frame
            bbox: Bounding box [x1, y1, x2, y2]
            focus_region: Which part of bbox to analyze ('upper' for jersey, 'full' for whole body)

        Returns:
            Dominant color as BGR array
        """
        # Extract crop from bounding box
        x1, y1, x2, y2 = map(int, bbox)

        # Ensure coordinates are within frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        crop = frame[y1:y2, x1:x2]

        # Focus on upper body (jersey area) if specified
        if focus_region == 'upper':
            height = crop.shape[0]
            # Take top 50% of the bounding box (jersey region)
            crop = crop[0:int(height * 0.5), :]

        # Resize crop for faster processing (optional)
        if crop.shape[0] > 100 or crop.shape[1] > 100:
            crop = cv2.resize(crop, (100, 100))

        # Reshape image to list of pixels
        pixels = crop.reshape(-1, 3)

        # Sample pixels for faster K-Means
        n_samples = int(len(pixels) * self.sampling_ratio)
        if n_samples > 100:  # Ensure we have enough samples
            sample_indices = np.random.choice(len(pixels), n_samples, replace=False)
            pixels = pixels[sample_indices]

        # Apply K-Means clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        kmeans.fit(pixels)

        # Get cluster centers (dominant colors)
        colors = kmeans.cluster_centers_

        # Count labels to find most dominant cluster
        labels = kmeans.labels_
        label_counts = np.bincount(labels)

        # Return the most dominant color (exclude very light colors - likely skin/white)
        sorted_indices = np.argsort(-label_counts)  # Sort by frequency (descending)

        for idx in sorted_indices:
            color = colors[idx]
            # Filter out very light colors (brightness > 200)
            brightness = np.mean(color)
            if brightness < 200:  # Not too bright (not white/skin)
                return color

        # If all colors are too bright, return the most frequent one anyway
        return colors[sorted_indices[0]]

    def assign_team_to_player(
        self,
        frame: np.ndarray,
        player_bbox: np.ndarray,
        tracker_id: int
    ) -> int:
        """
        Assign a team to a specific player based on jersey color.

        Args:
            frame: Video frame
            player_bbox: Player bounding box [x1, y1, x2, y2]
            tracker_id: Player's tracker ID

        Returns:
            Team ID (1 or 2)
        """
        # If player already assigned, return cached team
        if tracker_id in self.player_teams:
            return self.player_teams[tracker_id]

        # Get player's dominant color
        player_color = self.get_player_color(frame, player_bbox)

        # If we don't have team colors yet (first players), assign directly
        if len(self.team_colors) == 0:
            # First player is Team 1
            self.team_colors[1] = player_color
            self.player_teams[tracker_id] = 1
            self.team_stats[1]['players'].append(tracker_id)
            self.team_stats[1]['color'] = player_color
            return 1

        if len(self.team_colors) == 1:
            # Second player - check if similar to Team 1
            color_diff = np.linalg.norm(player_color - self.team_colors[1])

            # If similar (color difference < threshold), same team
            if color_diff < 50:  # Threshold for color similarity
                self.player_teams[tracker_id] = 1
                self.team_stats[1]['players'].append(tracker_id)
                return 1
            else:
                # Different color - assign to Team 2
                self.team_colors[2] = player_color
                self.player_teams[tracker_id] = 2
                self.team_stats[2]['players'].append(tracker_id)
                self.team_stats[2]['color'] = player_color
                return 2

        # Both teams have colors - assign to closest team
        diff_team1 = np.linalg.norm(player_color - self.team_colors[1])
        diff_team2 = np.linalg.norm(player_color - self.team_colors[2])

        if diff_team1 < diff_team2:
            team_id = 1
        else:
            team_id = 2

        self.player_teams[tracker_id] = team_id
        self.team_stats[team_id]['players'].append(tracker_id)

        return team_id

    def assign_teams_from_detections(
        self,
        frame: np.ndarray,
        detections: sv.Detections
    ) -> Dict[int, int]:
        """
        Assign teams to all players in detections.

        Args:
            frame: Video frame
            detections: Player detections with tracker_ids

        Returns:
            Dictionary mapping tracker_id to team_id
        """
        if detections.tracker_id is None:
            return {}

        assignments = {}

        for idx, tracker_id in enumerate(detections.tracker_id):
            bbox = detections.xyxy[idx]
            team_id = self.assign_team_to_player(frame, bbox, int(tracker_id))
            assignments[int(tracker_id)] = team_id

        return assignments

    def get_team_id(self, tracker_id: int) -> Optional[int]:
        """
        Get team ID for a specific player.

        Args:
            tracker_id: Player's tracker ID

        Returns:
            Team ID (1 or 2) or None if not assigned
        """
        return self.player_teams.get(tracker_id)

    def get_team_color(self, team_id: int) -> Optional[np.ndarray]:
        """
        Get representative color for a team.

        Args:
            team_id: Team ID (1 or 2)

        Returns:
            BGR color array or None if team not initialized
        """
        return self.team_colors.get(team_id)

    def get_team_color_rgb(self, team_id: int) -> Optional[Tuple[int, int, int]]:
        """
        Get representative color for a team in RGB format (for visualization).

        Args:
            team_id: Team ID (1 or 2)

        Returns:
            RGB color tuple or None
        """
        color_bgr = self.get_team_color(team_id)
        if color_bgr is not None:
            # Convert BGR to RGB
            return tuple(map(int, color_bgr[::-1]))
        return None

    def get_team_players(self, team_id: int) -> List[int]:
        """
        Get list of player IDs in a specific team.

        Args:
            team_id: Team ID (1 or 2)

        Returns:
            List of tracker IDs
        """
        return self.team_stats[team_id]['players']

    def get_statistics(self) -> Dict:
        """
        Get team assignment statistics.

        Returns:
            Dictionary with statistics for both teams
        """
        return {
            'team_1': {
                'count': len(self.team_stats[1]['players']),
                'players': self.team_stats[1]['players'],
                'color_bgr': self.team_colors.get(1)
            },
            'team_2': {
                'count': len(self.team_stats[2]['players']),
                'players': self.team_stats[2]['players'],
                'color_bgr': self.team_colors.get(2)
            },
            'total_assigned': len(self.player_teams)
        }

    def reset(self):
        """Reset all team assignments. Useful for processing new videos."""
        self.player_teams.clear()
        self.team_colors.clear()
        self.team_stats = {
            1: {'players': [], 'color': None},
            2: {'players': [], 'color': None}
        }

    @staticmethod
    def get_team_color_for_visualization(team_id: int) -> Tuple[int, int, int]:
        """
        Get predefined color for team visualization (BGR format for OpenCV).

        Args:
            team_id: Team ID (1 or 2)

        Returns:
            BGR color tuple
        """
        colors = {
            1: (255, 0, 0),    # Blue for Team 1
            2: (0, 0, 255),    # Red for Team 2
            0: (0, 255, 0)     # Green for unassigned/referee
        }
        return colors.get(team_id, (255, 255, 255))  # White as fallback

    def __repr__(self) -> str:
        stats = self.get_statistics()
        return (f"TeamAssigner(assigned_players={stats['total_assigned']}, "
                f"team_1={stats['team_1']['count']}, "
                f"team_2={stats['team_2']['count']})")


if __name__ == "__main__":
    # Example usage
    print("TeamAssigner Module - Test")
    print("=" * 50)

    # Initialize assigner
    assigner = TeamAssigner(n_clusters=3)

    print(f"Initialized: {assigner}")
    print("\nTo use this assigner in your pipeline:")
    print("1. Get player detections from PlayerTracker")
    print("2. Call assigner.assign_teams_from_detections(frame, detections)")
    print("3. Every ~30 frames to assign new player IDs")
    print("4. Use assigner.get_team_id(tracker_id) to get team for each player")
    print("\nNote: Team assignment works best with:")
    print("  - Clear view of player jerseys")
    print("  - Distinct team colors")
    print("  - Good lighting conditions")
