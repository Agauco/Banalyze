"""
AI Basketball Analysis System - Main Entry Point

This script processes basketball game video and generates output with:
- Player detection and tracking
- Team assignment (color-based)
- Ball possession tracking
- Speed and distance statistics
- Tactical visualizations
"""

import cv2
import numpy as np
import supervision as sv
from pathlib import Path
import argparse
from typing import Optional

from trackers.player_tracker import PlayerTracker
from trackers.ball_tracker import BallTracker
from team_assigner.team_assigner import TeamAssigner
from ball_acquisition.ball_acquisition import BallAcquisition
from court_detection.court_detector import CourtDetector
from view_transformer.view_transformer import ViewTransformer
from speed_and_distance.speed_and_distance_estimator import SpeedAndDistanceEstimator


class BasketballAnalyzer:
    """
    Main class orchestrating the basketball video analysis pipeline.
    """

    def __init__(
        self,
        player_model_path: str = 'models/yolov8x.pt',
        ball_model_path: str = 'models/yolov8x.pt',
        output_dir: str = 'output',
        player_confidence: float = 0.3,
        ball_confidence: float = 0.15
    ):
        """
        Initialize the basketball analyzer with all required modules.

        Args:
            player_model_path: Path to YOLO model for player detection
            ball_model_path: Path to YOLO model for ball detection
            output_dir: Directory for output videos and statistics
            player_confidence: Confidence threshold for player detection
            ball_confidence: Confidence threshold for ball detection
        """
        print("Initializing Basketball Analyzer...")

        # Create output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Initialize Player Tracker
        print(f"Loading player tracker model: {player_model_path}")
        self.player_tracker = PlayerTracker(
            model_path=player_model_path,
            confidence_threshold=player_confidence
        )

        # Initialize Ball Tracker
        print(f"Loading ball tracker model: {ball_model_path}")
        self.ball_tracker = BallTracker(
            model_path=ball_model_path,
            confidence_threshold=ball_confidence
        )

        # Initialize Team Assigner
        print("Initializing team assigner...")
        self.team_assigner = TeamAssigner(n_clusters=3)

        # Initialize Ball Acquisition
        print("Initializing ball acquisition...")
        self.ball_acquisition = BallAcquisition(
            proximity_threshold=100.0,
            min_possession_frames=5
        )

        # Initialize Court Detector
        print("Initializing court detector...")
        self.court_detector = CourtDetector(
            model_path='models/court_keypoints.pt',
            use_fallback=True
        )

        # Initialize View Transformer
        print("Initializing view transformer...")
        self.view_transformer = ViewTransformer(
            court_length=28.0,
            court_width=15.0,
            tactical_view_width=250,
            tactical_view_height=470
        )

        # Speed estimator will be initialized after view transformer is calibrated
        self.speed_estimator = None

        # Initialize annotators from supervision
        self.box_annotator = sv.BoxAnnotator(
            thickness=2,
            text_thickness=1,
            text_scale=0.5
        )

        self.label_annotator = sv.LabelAnnotator(
            text_thickness=1,
            text_scale=0.5,
            text_padding=5
        )

        self.ellipse_annotator = sv.EllipseAnnotator(
            thickness=2,
            start_angle=-45,
            end_angle=235
        )

        self.triangle_annotator = sv.TriangleAnnotator(
            color=sv.Color.from_hex("#FFFF00"),  # Yellow
            base=20,
            height=15
        )

        # Ball annotator (circle marker)
        self.ball_annotator = sv.CircleAnnotator(
            color=sv.Color.from_hex("#FF8C00"),  # Orange
            thickness=2
        )

        print("✓ Initialization complete!")

    def process_video(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ) -> str:
        """
        Process a basketball game video using TWO-PASS approach:
        Pass 1: Collect all data (detections, tracking, teams)
        Pass 2: Generate output video with finalized data

        Args:
            input_path: Path to input video file
            output_path: Path for output video (auto-generated if None)
            start_frame: Frame to start processing from
            end_frame: Frame to end processing (None = process all)

        Returns:
            Path to output video file
        """
        # Get video properties
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"\nVideo Info:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")

        # Determine frame range
        if end_frame is None:
            end_frame = total_frames
        else:
            end_frame = min(end_frame, total_frames)

        # Determine output path
        if output_path is None:
            input_name = Path(input_path).stem
            output_path = str(self.output_dir / f"{input_name}_analyzed.avi")

        print(f"\n{'='*60}")
        print(f"PASS 1/2: Collecting data from frames {start_frame} to {end_frame}")
        print(f"{'='*60}")

        # PASS 1: Collect data
        self._first_pass(input_path, start_frame, end_frame)

        print(f"\n{'='*60}")
        print(f"Finalizing data (interpolation, smoothing, event detection)")
        print(f"{'='*60}")

        # FINALIZE: Process collected data
        self._finalize_data()

        print(f"\n{'='*60}")
        print(f"PASS 2/2: Generating output video")
        print(f"{'='*60}")

        # PASS 2: Generate output video
        self._second_pass(input_path, output_path, start_frame, end_frame, fps, width, height)

        print(f"\n✓ Processing complete!")
        print(f"  Output saved to: {output_path}")

        # Print statistics
        self._print_statistics()

        return output_path

    def _first_pass(self, video_path: str, start_frame: int, end_frame: int):
        """
        First pass: Collect all detection and tracking data.
        """
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Detect court keypoints on first frame and calibrate view transformer
        ret, first_frame = cap.read()
        if ret:
            print("  Detecting court keypoints...")
            court_keypoints = self.court_detector.detect_keypoints(first_frame, frame_number=0, force_detection=True)

            if court_keypoints is not None:
                corners = self.court_detector.get_corner_points(court_keypoints)
                if corners is not None:
                    print("  Calibrating view transformer...")
                    if self.view_transformer.calibrate(corners):
                        # Initialize speed estimator after successful calibration
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        self.speed_estimator = SpeedAndDistanceEstimator(
                            view_transformer=self.view_transformer,
                            fps=fps,
                            smoothing_window=5
                        )
                        print("  ✓ Court detection and calibration successful")
                    else:
                        print("  ⚠ View transformer calibration failed")
                else:
                    print("  ⚠ Could not extract court corners")
            else:
                print("  ⚠ Court keypoints not detected - speed/distance features disabled")

        # Reset to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_count = start_frame
        while frame_count < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Track players
            player_detections = self.player_tracker.track_players(frame)

            # Track ball
            ball_detection = self.ball_tracker.track_ball(frame)

            # Assign teams (every 30 frames)
            if frame_count % 30 == 0:
                team_assignments = self.team_assigner.assign_teams_from_detections(frame, player_detections)
            else:
                team_assignments = {}

            # Get positions
            player_positions = self.player_tracker.get_player_positions(player_detections)
            ball_position = self.ball_tracker.get_ball_position(frame_count - start_frame)

            # Get current team assignments for all tracked players
            current_teams = {}
            if player_detections.tracker_id is not None:
                for tracker_id in player_detections.tracker_id:
                    team_id = self.team_assigner.get_team_id(int(tracker_id))
                    if team_id:
                        current_teams[int(tracker_id)] = team_id

            # Update ball acquisition
            self.ball_acquisition.update(
                player_detections,
                ball_position,
                player_positions,
                current_teams
            )

            # Update speed and distance (if calibrated)
            if self.speed_estimator is not None:
                self.speed_estimator.update(player_positions, frame_count - start_frame)

            # Progress update
            frame_count += 1
            if (frame_count - start_frame) % 30 == 0:
                progress = (frame_count - start_frame) / (end_frame - start_frame) * 100
                print(f"  Pass 1 Progress: {progress:.1f}% ({frame_count}/{end_frame} frames)")

        cap.release()

    def _finalize_data(self):
        """
        Finalize collected data: interpolation, smoothing, event detection.
        """
        # Apply ball interpolation
        print("  Applying ball position interpolation...")
        self.ball_tracker.apply_interpolation_to_history()

        # Finalize possession data
        print("  Finalizing ball possession...")
        self.ball_acquisition.finalize()

    def _second_pass(
        self,
        video_path: str,
        output_path: str,
        start_frame: int,
        end_frame: int,
        fps: int,
        width: int,
        height: int
    ):
        """
        Second pass: Generate output video with finalized data.
        """
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = start_frame
        frame_idx = 0

        while frame_count < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Track players (use cached tracking if available, or re-track)
            player_detections = self.player_tracker.track_players(frame)

            # Get ball position (from finalized data)
            ball_position = self.ball_tracker.get_ball_position(frame_idx)

            # Get possession
            possession_player_id = self.ball_acquisition.get_possession(frame_idx)

            # Annotate frame
            annotated_frame = self._annotate_frame(
                frame,
                player_detections,
                ball_position,
                possession_player_id,
                frame_count
            )

            # Write to output
            out.write(annotated_frame)

            # Progress update
            frame_count += 1
            frame_idx += 1
            if (frame_count - start_frame) % 30 == 0:
                progress = (frame_count - start_frame) / (end_frame - start_frame) * 100
                print(f"  Pass 2 Progress: {progress:.1f}% ({frame_count}/{end_frame} frames)")

        cap.release()
        out.release()

    def _annotate_frame(
        self,
        frame: np.ndarray,
        player_detections: sv.Detections,
        ball_position: Optional[np.ndarray],
        possession_player_id: Optional[int],
        frame_number: int
    ) -> np.ndarray:
        """
        Draw annotations on the frame.

        Args:
            frame: Input frame
            player_detections: Detected and tracked players
            ball_position: Ball position [x, y] or None
            possession_player_id: ID of player with possession or None
            frame_number: Current frame number

        Returns:
            Frame with annotations
        """
        annotated = frame.copy()

        # Prepare color map for players based on teams
        if player_detections.tracker_id is not None:
            colors = []
            for tracker_id in player_detections.tracker_id:
                team_id = self.team_assigner.get_team_id(int(tracker_id))
                if team_id is not None:
                    color = TeamAssigner.get_team_color_for_visualization(team_id)
                else:
                    color = (255, 255, 255)  # White for unassigned
                colors.append(color)

            # Convert colors to supervision Color objects
            color_lookup = sv.ColorLookup.INDEX
            player_detections_with_colors = player_detections.copy()

        # Draw ellipses under players (colored by team)
        if player_detections.tracker_id is not None and len(colors) > 0:
            for idx, (bbox, tracker_id) in enumerate(zip(player_detections.xyxy, player_detections.tracker_id)):
                x1, y1, x2, y2 = map(int, bbox)
                center_x = int((x1 + x2) / 2)
                bottom_y = int(y2)

                # Draw ellipse with team color
                color = colors[idx]
                cv2.ellipse(
                    annotated,
                    center=(center_x, bottom_y),
                    axes=(30, 15),
                    angle=0,
                    startAngle=-45,
                    endAngle=235,
                    color=color,
                    thickness=2,
                    lineType=cv2.LINE_AA
                )

        # Draw bounding boxes (colored by team)
        if player_detections.tracker_id is not None:
            for idx, bbox in enumerate(player_detections.xyxy):
                x1, y1, x2, y2 = map(int, bbox)
                color = colors[idx]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Create labels with tracker IDs, team info, and speed
        labels = []
        if player_detections.tracker_id is not None:
            for tracker_id in player_detections.tracker_id:
                team_id = self.team_assigner.get_team_id(int(tracker_id))
                label_parts = [f"P{tracker_id}"]

                if team_id is not None:
                    label_parts.append(f"T{team_id}")

                # Add speed if available
                if self.speed_estimator is not None:
                    speed = self.speed_estimator.get_speed(int(tracker_id))
                    if speed > 0.1:  # Only show if moving
                        label_parts.append(f"{speed:.1f}km/h")

                labels.append(" ".join(label_parts))

            # Draw labels
            annotated = self.label_annotator.annotate(
                scene=annotated,
                detections=player_detections,
                labels=labels
            )

        # Draw ball
        if ball_position is not None:
            center_x = int(ball_position[0])
            center_y = int(ball_position[1])

            # Draw orange circle for ball
            cv2.circle(annotated, (center_x, center_y), 15, (0, 140, 255), 2)
            cv2.circle(annotated, (center_x, center_y), 3, (0, 140, 255), -1)

            # Add ball label
            cv2.putText(
                annotated,
                "BALL",
                (center_x - 20, center_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 140, 255),
                2
            )

        # Draw possession indicator (triangle above player with ball)
        if possession_player_id is not None and player_detections.tracker_id is not None:
            for idx, tracker_id in enumerate(player_detections.tracker_id):
                if int(tracker_id) == possession_player_id:
                    # Draw yellow triangle above player
                    bbox = player_detections.xyxy[idx]
                    center_x = int((bbox[0] + bbox[2]) / 2)
                    top_y = int(bbox[1]) - 30

                    # Triangle points
                    pts = np.array([
                        [center_x, top_y],           # Top point
                        [center_x - 15, top_y + 25], # Bottom left
                        [center_x + 15, top_y + 25]  # Bottom right
                    ], np.int32)

                    cv2.fillPoly(annotated, [pts], (0, 255, 255))  # Yellow
                    cv2.polylines(annotated, [pts], True, (0, 200, 200), 2)
                    break

        # Draw info panel
        self._draw_info_panel(annotated, frame_number)

        # Draw mini-map (tactical view)
        if self.view_transformer.is_calibrated:
            annotated = self._draw_tactical_minimap(
                annotated,
                player_detections,
                ball_position
            )

        return annotated

    def _draw_info_panel(self, frame: np.ndarray, frame_number: int):
        """
        Draw information panel with statistics.

        Args:
            frame: Frame to draw on (modified in-place)
            frame_number: Current frame number
        """
        # Get statistics
        stats = self.team_assigner.get_statistics()
        ball_stats = self.ball_tracker.get_detection_statistics()
        possession_stats = self.ball_acquisition.get_possession_stats()

        # Draw semi-transparent background (larger for more info)
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 210), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Draw text
        y_offset = 35
        cv2.putText(frame, f"Frame: {frame_number}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 30
        cv2.putText(frame, f"Team 1: {stats['team_1']['count']} players",
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        y_offset += 30
        cv2.putText(frame, f"Team 2: {stats['team_2']['count']} players",
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        y_offset += 30
        cv2.putText(frame, f"Ball Detection: {ball_stats['detection_rate']:.1f}%",
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

        # Possession stats (if finalized)
        if self.ball_acquisition.is_finalized:
            y_offset += 30
            team_poss = possession_stats.get('team_possession', {})
            total_poss = sum(team_poss.values())

            if total_poss > 0:
                team1_poss = team_poss.get(1, 0) / total_poss * 100
                team2_poss = team_poss.get(2, 0) / total_poss * 100
                cv2.putText(frame, f"Possession T1: {team1_poss:.0f}%  T2: {team2_poss:.0f}%",
                           (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            y_offset += 30
            cv2.putText(frame, f"Passes: {possession_stats['passes']}  Steals: {possession_stats['steals']}",
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    def _draw_tactical_minimap(
        self,
        frame: np.ndarray,
        player_detections: sv.Detections,
        ball_position: Optional[np.ndarray]
    ) -> np.ndarray:
        """
        Draw tactical mini-map in the corner of the frame.

        Args:
            frame: Input frame
            player_detections: Player detections
            ball_position: Ball position

        Returns:
            Frame with mini-map overlay
        """
        # Create tactical view
        tactical_view = self.view_transformer.create_tactical_view()

        # Get player positions and colors
        player_positions = self.player_tracker.get_player_positions(player_detections)
        player_colors = {}

        if player_detections.tracker_id is not None:
            for tracker_id in player_detections.tracker_id:
                team_id = self.team_assigner.get_team_id(int(tracker_id))
                if team_id is not None:
                    player_colors[int(tracker_id)] = TeamAssigner.get_team_color_for_visualization(team_id)
                else:
                    player_colors[int(tracker_id)] = (255, 255, 255)

        # Add players to tactical view
        tactical_view = self.view_transformer.add_players_to_tactical_view(
            tactical_view,
            player_positions,
            player_colors,
            draw_labels=False
        )

        # Add ball to tactical view
        if ball_position is not None:
            tactical_view = self.view_transformer.add_ball_to_tactical_view(
                tactical_view,
                ball_position
            )

        # Position mini-map in bottom-right corner with margin
        map_height, map_width = tactical_view.shape[:2]
        frame_height, frame_width = frame.shape[:2]

        margin = 20
        x_start = frame_width - map_width - margin
        y_start = frame_height - map_height - margin

        # Add border around mini-map
        cv2.rectangle(
            frame,
            (x_start - 2, y_start - 2),
            (x_start + map_width + 2, y_start + map_height + 2),
            (255, 255, 255),
            2
        )

        # Overlay tactical view on frame
        frame[y_start:y_start + map_height, x_start:x_start + map_width] = tactical_view

        # Add label
        cv2.putText(
            frame,
            "Tactical View",
            (x_start, y_start - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        return frame

    def _print_statistics(self):
        """Print final statistics summary."""
        print(f"\n{'='*60}")
        print("FINAL STATISTICS")
        print(f"{'='*60}")

        # Team stats
        team_stats = self.team_assigner.get_statistics()
        print(f"\nTeam Composition:")
        print(f"  Team 1: {team_stats['team_1']['count']} players - {team_stats['team_1']['players']}")
        print(f"  Team 2: {team_stats['team_2']['count']} players - {team_stats['team_2']['players']}")

        # Ball detection stats
        ball_stats = self.ball_tracker.get_detection_statistics()
        print(f"\nBall Detection:")
        print(f"  Total frames: {ball_stats['total_frames']}")
        print(f"  Detected frames: {ball_stats['detected_frames']}")
        print(f"  Detection rate: {ball_stats['detection_rate']:.1f}%")

        # Possession stats
        poss_stats = self.ball_acquisition.get_possession_stats()
        print(f"\nBall Possession:")
        print(f"  Frames with possession: {poss_stats['frames_with_possession']}")
        print(f"  Possession rate: {poss_stats['possession_rate']:.1f}%")

        team_poss = poss_stats.get('team_possession', {})
        total_poss = sum(team_poss.values())
        if total_poss > 0:
            print(f"  Team 1 possession: {team_poss.get(1, 0)/total_poss*100:.1f}%")
            print(f"  Team 2 possession: {team_poss.get(2, 0)/total_poss*100:.1f}%")

        print(f"\nEvents:")
        print(f"  Passes: {poss_stats['passes']}")
        print(f"  Steals: {poss_stats['steals']}")

        events = self.ball_acquisition.get_events()
        if events['passes']:
            print(f"\n  Sample passes:")
            for frame, from_p, to_p in events['passes'][:5]:
                print(f"    Frame {frame}: Player {from_p} -> Player {to_p}")

        if events['steals']:
            print(f"\n  Sample steals:")
            for frame, from_p, to_p in events['steals'][:5]:
                print(f"    Frame {frame}: Player {from_p} -> Player {to_p}")

        # Speed and distance stats (if available)
        if self.speed_estimator is not None:
            speed_stats = self.speed_estimator.get_statistics()
            print(f"\nSpeed and Distance:")
            print(f"  Players tracked: {speed_stats['num_players']}")
            print(f"  Average speed: {speed_stats['avg_speed']:.2f} km/h")
            print(f"  Maximum speed: {speed_stats['max_speed']:.2f} km/h")
            print(f"  Total distance (all): {speed_stats['total_distance_all']:.1f} m")
            print(f"  Average distance per player: {speed_stats['avg_distance']:.1f} m")

            # Top 3 players by distance
            all_distances = self.speed_estimator.get_all_distances()
            if all_distances:
                sorted_players = sorted(all_distances.items(), key=lambda x: x[1], reverse=True)
                print(f"\n  Top players by distance:")
                for i, (player_id, distance) in enumerate(sorted_players[:3], 1):
                    team_id = self.team_assigner.get_team_id(player_id)
                    team_str = f"T{team_id}" if team_id else "T?"
                    print(f"    {i}. Player {player_id} ({team_str}): {distance:.1f} m")


def main():
    """Main entry point with command-line interface."""
    parser = argparse.ArgumentParser(
        description='AI Basketball Analysis System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main.py --input game.mp4

  # Custom output path
  python main.py --input game.mp4 --output analyzed_game.avi

  # Process specific frame range
  python main.py --input game.mp4 --start 0 --end 300

  # Custom model and confidence
  python main.py --input game.mp4 --player-model models/yolov8x.pt --confidence 0.4
        """
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input video file'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to output video file (auto-generated if not specified)'
    )

    parser.add_argument(
        '--player-model',
        type=str,
        default='models/yolov8x.pt',
        help='Path to YOLO model for player detection (default: models/yolov8x.pt)'
    )

    parser.add_argument(
        '--ball-model',
        type=str,
        default='models/yolov8x.pt',
        help='Path to YOLO model for ball detection (default: models/yolov8x.pt)'
    )

    parser.add_argument(
        '--confidence',
        type=float,
        default=0.3,
        help='Confidence threshold for player detection (default: 0.3)'
    )

    parser.add_argument(
        '--ball-confidence',
        type=float,
        default=0.15,
        help='Confidence threshold for ball detection (default: 0.15)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Directory for output files (default: output)'
    )

    parser.add_argument(
        '--start',
        type=int,
        default=0,
        help='Start frame number (default: 0)'
    )

    parser.add_argument(
        '--end',
        type=int,
        default=None,
        help='End frame number (default: process entire video)'
    )

    parser.add_argument(
        '--export-stats',
        action='store_true',
        help='Export statistics to CSV/JSON files'
    )

    args = parser.parse_args()

    # Validate input file
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    # Initialize analyzer
    try:
        analyzer = BasketballAnalyzer(
            player_model_path=args.player_model,
            ball_model_path=args.ball_model,
            output_dir=args.output_dir,
            player_confidence=args.confidence,
            ball_confidence=args.ball_confidence
        )

        # Process video
        output_path = analyzer.process_video(
            input_path=args.input,
            output_path=args.output,
            start_frame=args.start,
            end_frame=args.end
        )

        print(f"\n{'='*60}")
        print(f"SUCCESS! Analyzed video saved to:")
        print(f"  {output_path}")
        print(f"{'='*60}\n")

        # Export statistics if requested
        if args.export_stats:
            print(f"\n{'='*60}")
            print(f"Exporting statistics...")
            print(f"{'='*60}")

            from utils.export_utils import StatisticsExporter

            exporter = StatisticsExporter(output_dir=args.output_dir)

            input_name = Path(args.input).stem
            exported_files = exporter.export_complete_analysis(
                team_assigner=analyzer.team_assigner,
                ball_tracker=analyzer.ball_tracker,
                ball_acquisition=analyzer.ball_acquisition,
                speed_estimator=analyzer.speed_estimator,
                view_transformer=analyzer.view_transformer,
                base_filename=f"{input_name}_stats"
            )

            print(f"\n✓ Statistics exported:")
            for key, path in exported_files.items():
                print(f"  {key}: {path}")

        return 0

    except Exception as e:
        print(f"\n{'='*60}")
        print(f"ERROR: {str(e)}")
        print(f"{'='*60}\n")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
