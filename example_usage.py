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


# Example 7: Court Detection
def example_court_detection():
    """Example: Detect basketball court keypoints."""
    from court_detection.court_detector import CourtDetector

    print("=" * 60)
    print("Example 7: Court Detection")
    print("=" * 60)

    # Initialize detector with fallback
    detector = CourtDetector(
        model_path='models/court_keypoints.pt',
        use_fallback=True
    )

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Read first frame
    ret, frame = cap.read()
    if ret:
        # Detect keypoints
        keypoints = detector.detect_keypoints(frame, frame_number=0, force_detection=True)

        if keypoints is not None:
            print(f"Detected {len(keypoints)} court keypoints:")
            for name, point in keypoints.items():
                print(f"  {name}: ({point[0]:.1f}, {point[1]:.1f})")

            # Get corner points
            corners = detector.get_corner_points(keypoints)
            if corners is not None:
                print(f"\nCourt corners:")
                for i, corner in enumerate(corners):
                    print(f"  Corner {i}: ({corner[0]:.1f}, {corner[1]:.1f})")

            # Visualize
            annotated = detector.visualize_keypoints(frame, keypoints)
            cv2.imwrite('output/court_detection_example.jpg', annotated)
            print(f"\nVisualization saved to output/court_detection_example.jpg")
        else:
            print("No keypoints detected")

    cap.release()
    print()


# Example 8: View Transformation
def example_view_transformer():
    """Example: Transform perspective from camera to tactical view."""
    from court_detection.court_detector import CourtDetector
    from view_transformer.view_transformer import ViewTransformer

    print("=" * 60)
    print("Example 8: View Transformation")
    print("=" * 60)

    # Initialize modules
    court_detector = CourtDetector(use_fallback=True)
    transformer = ViewTransformer(
        court_length=28.0,
        court_width=15.0,
        tactical_view_width=250,
        tactical_view_height=470
    )

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Read first frame
    ret, frame = cap.read()
    if ret:
        # Detect court
        keypoints = court_detector.detect_keypoints(frame, force_detection=True)

        if keypoints is not None:
            corners = court_detector.get_corner_points(keypoints)

            if corners is not None:
                # Calibrate transformer
                success = transformer.calibrate(corners)

                if success:
                    print("✓ View transformer calibrated")

                    # Test point transformation
                    test_point = np.array([640, 360])  # Center of HD frame
                    tactical_point = transformer.transform_point(test_point, to_tactical=True)

                    print(f"\nTest transformation:")
                    print(f"  Camera view: {test_point}")
                    print(f"  Tactical view: {tactical_point}")

                    # Test distance calculation
                    point_a = np.array([400, 300])
                    point_b = np.array([600, 400])
                    distance = transformer.pixel_distance_to_meters(point_a, point_b)

                    print(f"\nDistance measurement:")
                    print(f"  Point A: {point_a}")
                    print(f"  Point B: {point_b}")
                    print(f"  Distance: {distance:.2f} meters")

                    # Create tactical view
                    tactical_view = transformer.create_tactical_view()
                    cv2.imwrite('output/tactical_view_example.jpg', tactical_view)
                    print(f"\nTactical view saved to output/tactical_view_example.jpg")
                else:
                    print("Calibration failed")
        else:
            print("Court keypoints not detected")

    cap.release()
    print()


# Example 9: Speed and Distance Estimation
def example_speed_distance():
    """Example: Calculate player speed and distance."""
    from trackers.player_tracker import PlayerTracker
    from court_detection.court_detector import CourtDetector
    from view_transformer.view_transformer import ViewTransformer
    from speed_and_distance.speed_and_distance_estimator import SpeedAndDistanceEstimator

    print("=" * 60)
    print("Example 9: Speed and Distance Estimation")
    print("=" * 60)

    # Initialize modules
    player_tracker = PlayerTracker(model_path='models/yolov8x.pt')
    court_detector = CourtDetector(use_fallback=True)
    transformer = ViewTransformer()

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Calibrate on first frame
    ret, first_frame = cap.read()
    if ret:
        keypoints = court_detector.detect_keypoints(first_frame, force_detection=True)
        if keypoints is not None:
            corners = court_detector.get_corner_points(keypoints)
            if corners is not None and transformer.calibrate(corners):
                print("✓ Calibrated view transformer")

                # Initialize speed estimator
                estimator = SpeedAndDistanceEstimator(
                    view_transformer=transformer,
                    fps=fps,
                    smoothing_window=5
                )

                # Reset video to beginning
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # Process 100 frames
                print("\nProcessing frames...")
                for frame_idx in range(100):
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Track players
                    detections = player_tracker.track_players(frame)
                    positions = player_tracker.get_player_positions(detections)

                    # Update estimator
                    estimator.update(positions, frame_idx)

                    if frame_idx % 25 == 0:
                        print(f"  Processed frame {frame_idx}...")

                # Get results
                print("\nResults:")
                stats = estimator.get_statistics()
                print(f"  Players tracked: {stats['num_players']}")
                print(f"  Average speed: {stats['avg_speed']:.2f} km/h")
                print(f"  Maximum speed: {stats['max_speed']:.2f} km/h")
                print(f"  Total distance (all): {stats['total_distance_all']:.1f} m")

                # Per-player stats
                all_distances = estimator.get_all_distances()
                if all_distances:
                    print("\n  Top players by distance:")
                    sorted_players = sorted(all_distances.items(), key=lambda x: x[1], reverse=True)
                    for i, (player_id, distance) in enumerate(sorted_players[:3], 1):
                        speed = estimator.get_speed(player_id)
                        print(f"    {i}. Player {player_id}: {distance:.1f}m @ {speed:.1f}km/h")
            else:
                print("Could not calibrate view transformer")
        else:
            print("Court keypoints not detected")

    cap.release()
    print()


# Example 10: Full Analysis Pipeline with New Features
def example_full_pipeline():
    """Example: Complete analysis with all features."""
    from trackers.player_tracker import PlayerTracker
    from trackers.ball_tracker import BallTracker
    from team_assigner.team_assigner import TeamAssigner
    from court_detection.court_detector import CourtDetector
    from view_transformer.view_transformer import ViewTransformer
    from speed_and_distance.speed_and_distance_estimator import SpeedAndDistanceEstimator

    print("=" * 60)
    print("Example 10: Full Analysis Pipeline")
    print("=" * 60)

    # Initialize all modules
    player_tracker = PlayerTracker(model_path='models/yolov8x.pt')
    ball_tracker = BallTracker(model_path='models/yolov8x.pt')
    team_assigner = TeamAssigner()
    court_detector = CourtDetector(use_fallback=True)
    transformer = ViewTransformer()

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Calibrate on first frame
    ret, first_frame = cap.read()
    if ret:
        print("Calibrating...")
        keypoints = court_detector.detect_keypoints(first_frame, force_detection=True)

        if keypoints is not None:
            corners = court_detector.get_corner_points(keypoints)
            if corners is not None and transformer.calibrate(corners):
                print("✓ Calibrated")
                speed_estimator = SpeedAndDistanceEstimator(transformer, fps)
            else:
                speed_estimator = None
        else:
            speed_estimator = None

        # Reset video
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Process frames
        print("\nProcessing...")
        for frame_idx in range(50):
            ret, frame = cap.read()
            if not ret:
                break

            # Track players and ball
            player_detections = player_tracker.track_players(frame)
            ball_detection = ball_tracker.track_ball(frame)

            # Assign teams
            if frame_idx % 30 == 0:
                team_assigner.assign_teams_from_detections(frame, player_detections)

            # Get positions
            player_positions = player_tracker.get_player_positions(player_detections)
            ball_position = ball_tracker.get_ball_position(frame_idx)

            # Update speed estimator
            if speed_estimator is not None:
                speed_estimator.update(player_positions, frame_idx)

            if frame_idx % 10 == 0:
                print(f"  Frame {frame_idx}: {len(player_positions)} players, ball={'✓' if ball_position is not None else '✗'}")

        # Print results
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)

        # Team stats
        team_stats = team_assigner.get_statistics()
        print(f"\nTeams:")
        print(f"  Team 1: {team_stats['team_1']['count']} players")
        print(f"  Team 2: {team_stats['team_2']['count']} players")

        # Ball stats
        ball_stats = ball_tracker.get_detection_statistics()
        print(f"\nBall:")
        print(f"  Detection rate: {ball_stats['detection_rate']:.1f}%")

        # Speed stats
        if speed_estimator is not None:
            speed_stats = speed_estimator.get_statistics()
            print(f"\nSpeed & Distance:")
            print(f"  Average speed: {speed_stats['avg_speed']:.2f} km/h")
            print(f"  Maximum speed: {speed_stats['max_speed']:.2f} km/h")
            print(f"  Total distance: {speed_stats['total_distance_all']:.1f} m")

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

    # Basic examples
    # example_player_tracker()
    # example_ball_tracker()
    # example_team_assigner()
    example_bbox_utils()
    # example_video_utils()
    # example_complete_pipeline()

    # Advanced examples
    # example_court_detection()
    # example_view_transformer()
    # example_speed_distance()
    # example_full_pipeline()

    print("\nAvailable examples:")
    print("  1-6: Basic module examples")
    print("  7: Court detection")
    print("  8: View transformation")
    print("  9: Speed and distance estimation")
    print("  10: Full analysis pipeline")
    print("\nFor full analysis, use:")
    print("  python main.py --input your_video.mp4")
    print()
