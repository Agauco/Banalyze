"""
Export Utilities

Utilities for exporting analysis statistics to various formats (CSV, JSON, etc.)
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class StatisticsExporter:
    """
    Exports basketball analysis statistics to various formats.
    """

    def __init__(self, output_dir: str = "output"):
        """
        Initialize the exporter.

        Args:
            output_dir: Directory for exported files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def export_to_json(
        self,
        data: Dict[str, Any],
        filename: str,
        pretty: bool = True
    ) -> str:
        """
        Export data to JSON file.

        Args:
            data: Data to export
            filename: Output filename (without extension)
            pretty: If True, format JSON with indentation

        Returns:
            Path to exported file
        """
        output_path = self.output_dir / f"{filename}.json"

        with open(output_path, 'w', encoding='utf-8') as f:
            if pretty:
                json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(data, f, ensure_ascii=False)

        return str(output_path)

    def export_to_csv(
        self,
        data: List[Dict[str, Any]],
        filename: str,
        fieldnames: Optional[List[str]] = None
    ) -> str:
        """
        Export data to CSV file.

        Args:
            data: List of dictionaries to export
            filename: Output filename (without extension)
            fieldnames: List of field names (if None, auto-detected from first row)

        Returns:
            Path to exported file
        """
        if not data:
            raise ValueError("Cannot export empty data to CSV")

        output_path = self.output_dir / f"{filename}.csv"

        # Auto-detect fieldnames if not provided
        if fieldnames is None:
            fieldnames = list(data[0].keys())

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

        return str(output_path)

    def export_player_stats(
        self,
        team_assigner,
        speed_estimator,
        filename: str = "player_stats"
    ) -> Dict[str, str]:
        """
        Export comprehensive player statistics.

        Args:
            team_assigner: TeamAssigner instance
            speed_estimator: SpeedAndDistanceEstimator instance
            filename: Base filename for exports

        Returns:
            Dictionary with paths to exported files
        """
        # Get team assignments
        team_stats = team_assigner.get_statistics()

        # Collect player data
        player_data = []

        all_player_ids = set(team_stats['team_1']['players'] + team_stats['team_2']['players'])

        for player_id in all_player_ids:
            team_id = team_assigner.get_team_id(player_id)

            player_info = {
                'player_id': player_id,
                'team_id': team_id,
            }

            # Add speed/distance stats if available
            if speed_estimator is not None:
                stats = speed_estimator.get_player_statistics(player_id)
                player_info.update({
                    'current_speed_kmh': round(stats['current_speed'], 2),
                    'avg_speed_kmh': round(stats['avg_speed'], 2),
                    'max_speed_kmh': round(stats['max_speed'], 2),
                    'total_distance_m': round(stats['total_distance'], 2),
                    'frames_tracked': stats['num_frames']
                })

            player_data.append(player_info)

        # Sort by team and player ID
        player_data.sort(key=lambda x: (x.get('team_id', 0), x['player_id']))

        # Export to both formats
        csv_path = self.export_to_csv(player_data, f"{filename}")
        json_path = self.export_to_json(player_data, f"{filename}")

        return {
            'csv': csv_path,
            'json': json_path
        }

    def export_possession_stats(
        self,
        ball_acquisition,
        filename: str = "possession_stats"
    ) -> Dict[str, str]:
        """
        Export ball possession statistics.

        Args:
            ball_acquisition: BallAcquisition instance
            filename: Base filename for exports

        Returns:
            Dictionary with paths to exported files
        """
        stats = ball_acquisition.get_possession_stats()
        events = ball_acquisition.get_events()

        # Overall stats
        overall_data = {
            'frames_with_possession': stats['frames_with_possession'],
            'possession_rate': round(stats['possession_rate'], 2),
            'total_passes': stats['passes'],
            'total_steals': stats['steals'],
            'team_possession': stats.get('team_possession', {})
        }

        # Passes data
        passes_data = []
        for frame, from_player, to_player in events['passes']:
            passes_data.append({
                'frame': frame,
                'from_player': from_player,
                'to_player': to_player,
                'type': 'pass'
            })

        # Steals data
        steals_data = []
        for frame, from_player, to_player in events['steals']:
            steals_data.append({
                'frame': frame,
                'from_player': from_player,
                'to_player': to_player,
                'type': 'steal'
            })

        # Combine events
        all_events = passes_data + steals_data
        all_events.sort(key=lambda x: x['frame'])

        # Export
        json_path = self.export_to_json(overall_data, f"{filename}_summary")

        paths = {'summary_json': json_path}

        if all_events:
            events_csv = self.export_to_csv(all_events, f"{filename}_events")
            events_json = self.export_to_json(all_events, f"{filename}_events")
            paths.update({
                'events_csv': events_csv,
                'events_json': events_json
            })

        return paths

    def export_complete_analysis(
        self,
        team_assigner,
        ball_tracker,
        ball_acquisition,
        speed_estimator=None,
        view_transformer=None,
        base_filename: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Export complete analysis results.

        Args:
            team_assigner: TeamAssigner instance
            ball_tracker: BallTracker instance
            ball_acquisition: BallAcquisition instance
            speed_estimator: SpeedAndDistanceEstimator instance (optional)
            view_transformer: ViewTransformer instance (optional)
            base_filename: Base filename for exports (default: timestamp-based)

        Returns:
            Dictionary with paths to all exported files
        """
        if base_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"analysis_{timestamp}"

        exported_files = {}

        # Export player stats
        print("Exporting player statistics...")
        player_files = self.export_player_stats(
            team_assigner,
            speed_estimator,
            f"{base_filename}_players"
        )
        exported_files.update(player_files)

        # Export possession stats
        print("Exporting possession statistics...")
        possession_files = self.export_possession_stats(
            ball_acquisition,
            f"{base_filename}_possession"
        )
        exported_files.update(possession_files)

        # Export overall summary
        print("Exporting overall summary...")
        summary = self._create_summary(
            team_assigner,
            ball_tracker,
            ball_acquisition,
            speed_estimator,
            view_transformer
        )
        summary_path = self.export_to_json(
            summary,
            f"{base_filename}_summary",
            pretty=True
        )
        exported_files['summary'] = summary_path

        return exported_files

    def _create_summary(
        self,
        team_assigner,
        ball_tracker,
        ball_acquisition,
        speed_estimator,
        view_transformer
    ) -> Dict[str, Any]:
        """Create comprehensive summary of analysis."""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'teams': team_assigner.get_statistics(),
            'ball_detection': ball_tracker.get_detection_statistics(),
            'possession': ball_acquisition.get_possession_stats()
        }

        if speed_estimator is not None:
            summary['speed_and_distance'] = speed_estimator.get_statistics()

        if view_transformer is not None:
            summary['calibration'] = view_transformer.get_calibration_status()

        return summary


# Convenience functions
def export_analysis_to_json(
    output_path: str,
    team_assigner,
    ball_tracker,
    ball_acquisition,
    speed_estimator=None
) -> str:
    """
    Quick function to export complete analysis to JSON.

    Args:
        output_path: Path for output JSON file
        team_assigner: TeamAssigner instance
        ball_tracker: BallTracker instance
        ball_acquisition: BallAcquisition instance
        speed_estimator: SpeedAndDistanceEstimator instance (optional)

    Returns:
        Path to exported file
    """
    exporter = StatisticsExporter()

    summary = {
        'timestamp': datetime.now().isoformat(),
        'teams': team_assigner.get_statistics(),
        'ball_detection': ball_tracker.get_detection_statistics(),
        'possession': ball_acquisition.get_possession_stats()
    }

    if speed_estimator is not None:
        summary['speed_and_distance'] = speed_estimator.get_statistics()

        # Add per-player data
        all_players = (
            summary['teams']['team_1']['players'] +
            summary['teams']['team_2']['players']
        )

        summary['players'] = {}
        for player_id in all_players:
            summary['players'][player_id] = speed_estimator.get_player_statistics(player_id)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return output_path


def export_players_to_csv(
    output_path: str,
    team_assigner,
    speed_estimator
) -> str:
    """
    Quick function to export player stats to CSV.

    Args:
        output_path: Path for output CSV file
        team_assigner: TeamAssigner instance
        speed_estimator: SpeedAndDistanceEstimator instance

    Returns:
        Path to exported file
    """
    exporter = StatisticsExporter()

    return exporter.export_player_stats(
        team_assigner,
        speed_estimator,
        Path(output_path).stem
    )['csv']


# Example usage
if __name__ == "__main__":
    """
    Test the export utilities.
    """
    print("Testing Export Utilities...")

    exporter = StatisticsExporter(output_dir="output")

    # Test JSON export
    test_data_json = {
        'name': 'Test Analysis',
        'timestamp': datetime.now().isoformat(),
        'stats': {
            'players': 10,
            'frames': 300
        }
    }

    json_path = exporter.export_to_json(test_data_json, "test_export")
    print(f"✓ JSON exported to: {json_path}")

    # Test CSV export
    test_data_csv = [
        {'player_id': 1, 'team_id': 1, 'speed': 15.5, 'distance': 100.0},
        {'player_id': 2, 'team_id': 1, 'speed': 12.3, 'distance': 85.5},
        {'player_id': 3, 'team_id': 2, 'speed': 18.2, 'distance': 120.3},
    ]

    csv_path = exporter.export_to_csv(test_data_csv, "test_export")
    print(f"✓ CSV exported to: {csv_path}")

    print("\n✓ Export utilities test complete!")
