"""
Visualization Utilities

Create charts and graphs from basketball analysis statistics.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Visualization features disabled.")
    print("Install with: pip install matplotlib")


class StatisticsVisualizer:
    """
    Create visualizations from basketball analysis statistics.
    """

    def __init__(self, output_dir: str = "output"):
        """
        Initialize the visualizer.

        Args:
            output_dir: Directory for output images
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Set style
        plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

    def plot_possession_pie(
        self,
        ball_acquisition,
        filename: str = "possession_pie.png",
        title: str = "Ball Possession Distribution"
    ) -> str:
        """
        Create a pie chart showing ball possession distribution.

        Args:
            ball_acquisition: BallAcquisition instance
            filename: Output filename
            title: Chart title

        Returns:
            Path to saved image
        """
        stats = ball_acquisition.get_possession_stats()
        team_poss = stats.get('team_possession', {})

        if not team_poss:
            print("No possession data available")
            return None

        # Prepare data
        labels = [f"Team {team_id}" for team_id in sorted(team_poss.keys())]
        sizes = [team_poss[team_id] for team_id in sorted(team_poss.keys())]
        colors = ['#FF6B6B', '#4ECDC4'][:len(sizes)]
        explode = [0.05] * len(sizes)

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))

        wedges, texts, autotexts = ax.pie(
            sizes,
            explode=explode,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            shadow=True,
            startangle=90
        )

        # Beautify
        for text in texts:
            text.set_fontsize(14)
            text.set_weight('bold')

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(12)
            autotext.set_weight('bold')

        ax.set_title(title, fontsize=16, weight='bold', pad=20)

        # Save
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(output_path)

    def plot_player_distances(
        self,
        speed_estimator,
        team_assigner,
        filename: str = "player_distances.png",
        title: str = "Distance Traveled by Player",
        top_n: int = 10
    ) -> str:
        """
        Create a bar chart showing distance traveled by players.

        Args:
            speed_estimator: SpeedAndDistanceEstimator instance
            team_assigner: TeamAssigner instance
            filename: Output filename
            title: Chart title
            top_n: Number of top players to show

        Returns:
            Path to saved image
        """
        all_distances = speed_estimator.get_all_distances()

        if not all_distances:
            print("No distance data available")
            return None

        # Sort and get top N
        sorted_players = sorted(all_distances.items(), key=lambda x: x[1], reverse=True)[:top_n]

        # Prepare data
        player_ids = [f"P{pid}" for pid, _ in sorted_players]
        distances = [dist for _, dist in sorted_players]

        # Get team colors
        colors = []
        for pid, _ in sorted_players:
            team_id = team_assigner.get_team_id(pid)
            if team_id == 1:
                colors.append('#FF6B6B')
            elif team_id == 2:
                colors.append('#4ECDC4')
            else:
                colors.append('#95A5A6')

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.barh(player_ids, distances, color=colors, edgecolor='black', linewidth=1.5)

        # Add value labels
        for i, (bar, dist) in enumerate(zip(bars, distances)):
            ax.text(
                dist + 2,
                i,
                f"{dist:.1f}m",
                va='center',
                fontsize=10,
                weight='bold'
            )

        ax.set_xlabel('Distance (meters)', fontsize=12, weight='bold')
        ax.set_ylabel('Player', fontsize=12, weight='bold')
        ax.set_title(title, fontsize=16, weight='bold', pad=20)

        # Add legend
        team1_patch = mpatches.Patch(color='#FF6B6B', label='Team 1')
        team2_patch = mpatches.Patch(color='#4ECDC4', label='Team 2')
        ax.legend(handles=[team1_patch, team2_patch], loc='lower right')

        ax.grid(axis='x', alpha=0.3)

        # Save
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(output_path)

    def plot_player_speeds(
        self,
        speed_estimator,
        team_assigner,
        filename: str = "player_speeds.png",
        title: str = "Average Speed by Player",
        top_n: int = 10
    ) -> str:
        """
        Create a bar chart showing average speed of players.

        Args:
            speed_estimator: SpeedAndDistanceEstimator instance
            team_assigner: TeamAssigner instance
            filename: Output filename
            title: Chart title
            top_n: Number of top players to show

        Returns:
            Path to saved image
        """
        # Get all player speeds
        all_speeds = {}
        all_players = list(speed_estimator.get_all_distances().keys())

        for player_id in all_players:
            stats = speed_estimator.get_player_statistics(player_id)
            all_speeds[player_id] = stats['avg_speed']

        if not all_speeds:
            print("No speed data available")
            return None

        # Sort and get top N
        sorted_players = sorted(all_speeds.items(), key=lambda x: x[1], reverse=True)[:top_n]

        # Prepare data
        player_ids = [f"P{pid}" for pid, _ in sorted_players]
        speeds = [spd for _, spd in sorted_players]

        # Get team colors
        colors = []
        for pid, _ in sorted_players:
            team_id = team_assigner.get_team_id(pid)
            if team_id == 1:
                colors.append('#FF6B6B')
            elif team_id == 2:
                colors.append('#4ECDC4')
            else:
                colors.append('#95A5A6')

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.barh(player_ids, speeds, color=colors, edgecolor='black', linewidth=1.5)

        # Add value labels
        for i, (bar, spd) in enumerate(zip(bars, speeds)):
            ax.text(
                spd + 0.2,
                i,
                f"{spd:.1f} km/h",
                va='center',
                fontsize=10,
                weight='bold'
            )

        ax.set_xlabel('Average Speed (km/h)', fontsize=12, weight='bold')
        ax.set_ylabel('Player', fontsize=12, weight='bold')
        ax.set_title(title, fontsize=16, weight='bold', pad=20)

        # Add legend
        team1_patch = mpatches.Patch(color='#FF6B6B', label='Team 1')
        team2_patch = mpatches.Patch(color='#4ECDC4', label='Team 2')
        ax.legend(handles=[team1_patch, team2_patch], loc='lower right')

        ax.grid(axis='x', alpha=0.3)

        # Save
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(output_path)

    def plot_events_timeline(
        self,
        ball_acquisition,
        filename: str = "events_timeline.png",
        title: str = "Possession Events Timeline"
    ) -> str:
        """
        Create a timeline visualization of passes and steals.

        Args:
            ball_acquisition: BallAcquisition instance
            filename: Output filename
            title: Chart title

        Returns:
            Path to saved image
        """
        events = ball_acquisition.get_events()
        passes = events['passes']
        steals = events['steals']

        if not passes and not steals:
            print("No events data available")
            return None

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))

        # Plot passes
        if passes:
            pass_frames = [frame for frame, _, _ in passes]
            ax.scatter(
                pass_frames,
                [1] * len(pass_frames),
                s=100,
                c='#4ECDC4',
                marker='o',
                label='Passes',
                edgecolors='black',
                linewidths=1.5,
                alpha=0.7
            )

        # Plot steals
        if steals:
            steal_frames = [frame for frame, _, _ in steals]
            ax.scatter(
                steal_frames,
                [0.5] * len(steal_frames),
                s=150,
                c='#FF6B6B',
                marker='^',
                label='Steals',
                edgecolors='black',
                linewidths=1.5,
                alpha=0.7
            )

        ax.set_xlabel('Frame Number', fontsize=12, weight='bold')
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels(['Steals', 'Passes'], fontsize=11)
        ax.set_title(title, fontsize=16, weight='bold', pad=20)
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(axis='x', alpha=0.3)

        # Save
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(output_path)

    def create_summary_dashboard(
        self,
        team_assigner,
        ball_tracker,
        ball_acquisition,
        speed_estimator=None,
        filename: str = "summary_dashboard.png"
    ) -> str:
        """
        Create a comprehensive dashboard with multiple charts.

        Args:
            team_assigner: TeamAssigner instance
            ball_tracker: BallTracker instance
            ball_acquisition: BallAcquisition instance
            speed_estimator: SpeedAndDistanceEstimator instance (optional)
            filename: Output filename

        Returns:
            Path to saved image
        """
        # Create subplots
        if speed_estimator is not None:
            fig = plt.figure(figsize=(16, 12))
            gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        else:
            fig = plt.figure(figsize=(12, 8))
            gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # 1. Possession pie chart
        ax1 = fig.add_subplot(gs[0, 0])
        stats = ball_acquisition.get_possession_stats()
        team_poss = stats.get('team_possession', {})

        if team_poss:
            labels = [f"Team {team_id}" for team_id in sorted(team_poss.keys())]
            sizes = [team_poss[team_id] for team_id in sorted(team_poss.keys())]
            colors = ['#FF6B6B', '#4ECDC4'][:len(sizes)]

            ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            ax1.set_title('Ball Possession', fontsize=14, weight='bold')

        # 2. Team composition
        ax2 = fig.add_subplot(gs[0, 1])
        team_stats = team_assigner.get_statistics()

        teams = ['Team 1', 'Team 2']
        counts = [team_stats['team_1']['count'], team_stats['team_2']['count']]
        colors = ['#FF6B6B', '#4ECDC4']

        bars = ax2.bar(teams, counts, color=colors, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Number of Players', fontsize=11, weight='bold')
        ax2.set_title('Team Composition', fontsize=14, weight='bold')
        ax2.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f'{int(count)}',
                ha='center',
                va='bottom',
                fontsize=12,
                weight='bold'
            )

        # 3. Events summary
        ax3 = fig.add_subplot(gs[1, :])
        events = ball_acquisition.get_possession_stats()

        categories = ['Passes', 'Steals']
        values = [events['passes'], events['steals']]
        colors = ['#4ECDC4', '#FF6B6B']

        bars = ax3.bar(categories, values, color=colors, edgecolor='black', linewidth=2, width=0.5)
        ax3.set_ylabel('Count', fontsize=11, weight='bold')
        ax3.set_title('Possession Events', fontsize=14, weight='bold')
        ax3.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f'{int(val)}',
                ha='center',
                va='bottom',
                fontsize=12,
                weight='bold'
            )

        # 4. Speed/Distance stats (if available)
        if speed_estimator is not None:
            # Distance chart
            ax4 = fig.add_subplot(gs[2, 0])
            all_distances = speed_estimator.get_all_distances()

            if all_distances:
                sorted_players = sorted(all_distances.items(), key=lambda x: x[1], reverse=True)[:5]
                player_ids = [f"P{pid}" for pid, _ in sorted_players]
                distances = [dist for _, dist in sorted_players]

                colors_dist = []
                for pid, _ in sorted_players:
                    team_id = team_assigner.get_team_id(pid)
                    colors_dist.append('#FF6B6B' if team_id == 1 else '#4ECDC4')

                ax4.barh(player_ids, distances, color=colors_dist, edgecolor='black', linewidth=1.5)
                ax4.set_xlabel('Distance (m)', fontsize=11, weight='bold')
                ax4.set_title('Top 5 Players - Distance', fontsize=14, weight='bold')
                ax4.grid(axis='x', alpha=0.3)

            # Speed chart
            ax5 = fig.add_subplot(gs[2, 1])
            all_speeds = {}
            for player_id in all_distances.keys():
                stats_pl = speed_estimator.get_player_statistics(player_id)
                all_speeds[player_id] = stats_pl['avg_speed']

            if all_speeds:
                sorted_players_spd = sorted(all_speeds.items(), key=lambda x: x[1], reverse=True)[:5]
                player_ids_spd = [f"P{pid}" for pid, _ in sorted_players_spd]
                speeds = [spd for _, spd in sorted_players_spd]

                colors_spd = []
                for pid, _ in sorted_players_spd:
                    team_id = team_assigner.get_team_id(pid)
                    colors_spd.append('#FF6B6B' if team_id == 1 else '#4ECDC4')

                ax5.barh(player_ids_spd, speeds, color=colors_spd, edgecolor='black', linewidth=1.5)
                ax5.set_xlabel('Speed (km/h)', fontsize=11, weight='bold')
                ax5.set_title('Top 5 Players - Avg Speed', fontsize=14, weight='bold')
                ax5.grid(axis='x', alpha=0.3)

        # Overall title
        fig.suptitle('Basketball Analysis Dashboard', fontsize=18, weight='bold', y=0.98)

        # Save
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(output_path)


# Example usage
if __name__ == "__main__":
    """
    Test visualization utilities.
    """
    print("Testing Visualization Utilities...")

    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib is not installed. Cannot test visualizations.")
        exit(1)

    print("✓ matplotlib is available")
    print("✓ Visualization utilities ready")
    print("\nTo use visualizations, integrate with main analysis pipeline")
