"""
Example Usage - AI Basketball Analysis System

This file demonstrates how to use individual modules of the system.
"""

import cv2
import numpy as np

# Example 1: Using PlayerTracker
def example_player_tracker():
    """Example: Track players in a video."""
    from trackers.player_tracker import PlayerTracker

    print("=" * 60)
    print("Example 1: Player Tracker")
    print("=" * 60)

    # Initialize tracker
    tracker = PlayerTracker(
        model_path='models/yolov8x.pt',
        confidence_threshold=0.3
    )

    # Open video (replace with your video path)
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Process first 10 frames
    for frame_idx in range(10):
        ret, frame = cap.read()
        if not ret:
            break

        # Track players
        detections = tracker.track_players(frame)

        # Get player positions
        positions = tracker.get_player_positions(detections)

        print(f"Frame {frame_idx}: Detected {len(positions)} players")
        for player_id, pos in positions.items():
            print(f"  Player {player_id}: {pos}")

    cap.release()
    print()


# Example 2: Using BallTracker
def example_ball_tracker():
    """Example: Track basketball in a video."""
    from trackers.ball_tracker import BallTracker

    print("=" * 60)
    print("Example 2: Ball Tracker")
    print("=" * 60)

    # Initialize tracker
    tracker = BallTracker(
        model_path='models/yolov8x.pt',
        confidence_threshold=0.15
    )

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Process frames
    frame_idx = 0
    while frame_idx < 50:  # Process 50 frames
        ret, frame = cap.read()
        if not ret:
            break

        # Track ball
        detection = tracker.track_ball(frame)

        if detection is not None:
            position = tracker.get_ball_position(frame_idx)
            print(f"Frame {frame_idx}: Ball detected at {position}")
        else:
            print(f"Frame {frame_idx}: Ball not detected")

        frame_idx += 1

    # Apply interpolation
    tracker.apply_interpolation_to_history()

    # Get statistics
    stats = tracker.get_detection_statistics()
    print(f"\nBall Detection Stats:")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Detected frames: {stats['detected_frames']}")
    print(f"  Detection rate: {stats['detection_rate']:.1f}%")

    cap.release()
    print()


# Example 3: Using TeamAssigner
def example_team_assigner():
    """Example: Assign players to teams based on jersey colors."""
    from trackers.player_tracker import PlayerTracker
    from team_assigner.team_assigner import TeamAssigner

    print("=" * 60)
    print("Example 3: Team Assigner")
    print("=" * 60)

    # Initialize trackers
    player_tracker = PlayerTracker(model_path='models/yolov8x.pt')
    team_assigner = TeamAssigner(n_clusters=3)

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Process first frame
    ret, frame = cap.read()
    if ret:
        # Detect players
        detections = player_tracker.track_players(frame)

        # Assign teams
        assignments = team_assigner.assign_teams_from_detections(frame, detections)

        print(f"Assigned {len(assignments)} players to teams:")
        for player_id, team_id in assignments.items():
            print(f"  Player {player_id} -> Team {team_id}")

        # Get statistics
        stats = team_assigner.get_statistics()
        print(f"\nTeam Stats:")
        print(f"  Team 1: {stats['team_1']['count']} players")
        print(f"  Team 2: {stats['team_2']['count']} players")

    cap.release()
    print()


# Example 4: Using BBox Utils
def example_bbox_utils():
    """Example: Working with bounding boxes."""
    from utils.bbox_utils import (
        get_bbox_center,
        get_bbox_area,
        calculate_iou,
        calculate_distance
    )

    print("=" * 60)
    print("Example 4: BBox Utilities")
    print("=" * 60)

    # Define two bounding boxes
    bbox1 = np.array([100, 100, 200, 300])
    bbox2 = np.array([150, 150, 250, 350])

    print(f"BBox 1: {bbox1}")
    print(f"BBox 2: {bbox2}")

    # Calculate centers
    center1 = get_bbox_center(bbox1)
    center2 = get_bbox_center(bbox2)

    print(f"\nCenter 1: {center1}")
    print(f"Center 2: {center2}")

    # Calculate areas
    area1 = get_bbox_area(bbox1)
    area2 = get_bbox_area(bbox2)

    print(f"\nArea 1: {area1} sq. pixels")
    print(f"Area 2: {area2} sq. pixels")

    # Calculate IoU
    iou = calculate_iou(bbox1, bbox2)
    print(f"\nIoU: {iou:.3f}")

    # Calculate distance between centers
    distance = calculate_distance(center1, center2)
    print(f"Distance: {distance:.2f} pixels")

    print()


# Example 5: Using Video Utils
def example_video_utils():
    """Example: Reading and writing videos."""
    from utils.video_utils import VideoReader, get_video_info

    print("=" * 60)
    print("Example 5: Video Utilities")
    print("=" * 60)

    video_path = 'input_video.mp4'

    # Get video info
    try:
        info = get_video_info(video_path)
        print(f"Video Info:")
        print(f"  Resolution: {info['width']}x{info['height']}")
        print(f"  FPS: {info['fps']}")
        print(f"  Total frames: {info['total_frames']}")
        print(f"  Duration: {info['duration_seconds']:.2f} seconds")
    except Exception as e:
        print(f"Could not get video info: {e}")

    # Using VideoReader context manager
    try:
        with VideoReader(video_path) as reader:
            print(f"\nVideoReader: {reader}")

            # Read first frame
            frame = reader.read_frame()
            if frame is not None:
                print(f"Read frame with shape: {frame.shape}")
    except Exception as e:
        print(f"Could not read video: {e}")

    print()


# Example 6: Complete Pipeline
def example_complete_pipeline():
    """Example: Using multiple modules together."""
    from trackers.player_tracker import PlayerTracker
    from trackers.ball_tracker import BallTracker
    from team_assigner.team_assigner import TeamAssigner

    print("=" * 60)
    print("Example 6: Complete Pipeline")
    print("=" * 60)

    # Initialize all modules
    player_tracker = PlayerTracker(model_path='models/yolov8x.pt')
    ball_tracker = BallTracker(model_path='models/yolov8x.pt')
    team_assigner = TeamAssigner()

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Process first 5 frames
    for frame_idx in range(5):
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Track players
        player_detections = player_tracker.track_players(frame)

        # 2. Track ball
        ball_detection = ball_tracker.track_ball(frame)

        # 3. Assign teams (every 30 frames)
        if frame_idx % 30 == 0:
            team_assigner.assign_teams_from_detections(frame, player_detections)

        # 4. Get results
        player_positions = player_tracker.get_player_positions(player_detections)
        ball_position = ball_tracker.get_ball_position(frame_idx)

        print(f"\nFrame {frame_idx}:")
        print(f"  Players: {len(player_positions)}")
        print(f"  Ball detected: {ball_position is not None}")

        # Show player teams
        for player_id in player_positions.keys():
            team_id = team_assigner.get_team_id(player_id)
            print(f"    Player {player_id} -> Team {team_id}")

    cap.release()
    print()


if __name__ == "__main__":
    print("\n")
    print("*" * 60)
    print("AI BASKETBALL ANALYSIS SYSTEM - EXAMPLE USAGE")
    print("*" * 60)
    print("\nNote: These examples require an input video file.")
    print("Replace 'input_video.mp4' with your actual video path.\n")

    # Uncomment the examples you want to run:

    # example_player_tracker()
    # example_ball_tracker()
    # example_team_assigner()
    example_bbox_utils()
    # example_video_utils()
    # example_complete_pipeline()

    print("\nFor full analysis, use:")
    print("  python main.py --input your_video.mp4")
    print()
