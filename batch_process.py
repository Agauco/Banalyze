"""
Batch Processing Script

Process multiple basketball videos at once.
"""

import argparse
import sys
from pathlib import Path
from typing import List
import time

from main import BasketballAnalyzer
from utils.export_utils import StatisticsExporter


def find_videos(directory: str, extensions: List[str] = None) -> List[Path]:
    """
    Find all video files in a directory.

    Args:
        directory: Directory to search
        extensions: List of video extensions (default: ['.mp4', '.avi', '.mov'])

    Returns:
        List of video file paths
    """
    if extensions is None:
        extensions = ['.mp4', '.avi', '.mov', '.MP4', '.AVI', '.MOV']

    video_files = []
    dir_path = Path(directory)

    if not dir_path.exists():
        return []

    for ext in extensions:
        video_files.extend(dir_path.glob(f'*{ext}'))

    return sorted(video_files)


def process_batch(
    video_files: List[Path],
    output_dir: str = 'output',
    player_model: str = 'models/yolov8x.pt',
    ball_model: str = 'models/yolov8x.pt',
    player_confidence: float = 0.3,
    ball_confidence: float = 0.15,
    export_stats: bool = True,
    skip_existing: bool = False
) -> dict:
    """
    Process multiple video files.

    Args:
        video_files: List of video files to process
        output_dir: Output directory
        player_model: Player detection model path
        ball_model: Ball detection model path
        player_confidence: Player detection confidence threshold
        ball_confidence: Ball detection confidence threshold
        export_stats: Whether to export statistics
        skip_existing: Skip files that have already been processed

    Returns:
        Dictionary with processing results
    """
    results = {
        'total': len(video_files),
        'successful': 0,
        'failed': 0,
        'skipped': 0,
        'errors': []
    }

    # Initialize analyzer once
    print("Initializing analyzer...")
    try:
        analyzer = BasketballAnalyzer(
            player_model_path=player_model,
            ball_model_path=ball_model,
            output_dir=output_dir,
            player_confidence=player_confidence,
            ball_confidence=ball_confidence
        )
    except Exception as e:
        print(f"Failed to initialize analyzer: {e}")
        return results

    # Initialize exporter if needed
    if export_stats:
        exporter = StatisticsExporter(output_dir=output_dir)

    # Process each video
    for idx, video_path in enumerate(video_files, 1):
        print(f"\n{'='*70}")
        print(f"Processing {idx}/{len(video_files)}: {video_path.name}")
        print(f"{'='*70}")

        # Determine output path
        output_video_path = Path(output_dir) / f"{video_path.stem}_analyzed.avi"

        # Skip if already processed
        if skip_existing and output_video_path.exists():
            print(f"⊗ Skipped (already processed)")
            results['skipped'] += 1
            continue

        # Process video
        start_time = time.time()

        try:
            # Process
            analyzer.process_video(
                input_path=str(video_path),
                output_path=str(output_video_path)
            )

            # Export stats
            if export_stats:
                print("\nExporting statistics...")
                exporter.export_complete_analysis(
                    team_assigner=analyzer.team_assigner,
                    ball_tracker=analyzer.ball_tracker,
                    ball_acquisition=analyzer.ball_acquisition,
                    speed_estimator=analyzer.speed_estimator,
                    view_transformer=analyzer.view_transformer,
                    base_filename=f"{video_path.stem}_stats"
                )

            elapsed = time.time() - start_time
            print(f"\n✓ Success ({elapsed:.1f}s)")
            results['successful'] += 1

        except KeyboardInterrupt:
            print("\n\n⊗ Interrupted by user")
            break

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"\n✗ Failed ({elapsed:.1f}s): {str(e)}")
            results['failed'] += 1
            results['errors'].append({
                'file': str(video_path),
                'error': str(e)
            })

    return results


def main():
    """Main entry point for batch processing."""
    parser = argparse.ArgumentParser(
        description='Batch process multiple basketball videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all videos in a directory
  python batch_process.py --input-dir videos/

  # Process with custom output directory
  python batch_process.py --input-dir videos/ --output-dir results/

  # Process without statistics export
  python batch_process.py --input-dir videos/ --no-export-stats

  # Skip already processed videos
  python batch_process.py --input-dir videos/ --skip-existing
        """
    )

    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing video files'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Output directory (default: output)'
    )

    parser.add_argument(
        '--player-model',
        type=str,
        default='models/yolov8x.pt',
        help='Player detection model (default: models/yolov8x.pt)'
    )

    parser.add_argument(
        '--ball-model',
        type=str,
        default='models/yolov8x.pt',
        help='Ball detection model (default: models/yolov8x.pt)'
    )

    parser.add_argument(
        '--confidence',
        type=float,
        default=0.3,
        help='Player detection confidence (default: 0.3)'
    )

    parser.add_argument(
        '--ball-confidence',
        type=float,
        default=0.15,
        help='Ball detection confidence (default: 0.15)'
    )

    parser.add_argument(
        '--no-export-stats',
        action='store_true',
        help='Do not export statistics'
    )

    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip videos that have already been processed'
    )

    parser.add_argument(
        '--extensions',
        type=str,
        nargs='+',
        default=['.mp4', '.avi', '.mov'],
        help='Video file extensions to process (default: .mp4 .avi .mov)'
    )

    args = parser.parse_args()

    # Find videos
    print(f"Searching for videos in: {args.input_dir}")
    video_files = find_videos(args.input_dir, args.extensions)

    if not video_files:
        print(f"No video files found in {args.input_dir}")
        return 1

    print(f"Found {len(video_files)} video(s):")
    for video in video_files:
        print(f"  - {video.name}")

    # Confirm
    print(f"\nOutput directory: {args.output_dir}")
    print(f"Export statistics: {not args.no_export_stats}")
    print(f"Skip existing: {args.skip_existing}")

    response = input("\nProceed with batch processing? [y/N]: ")
    if response.lower() not in ['y', 'yes']:
        print("Cancelled")
        return 0

    # Process
    print("\n" + "="*70)
    print("STARTING BATCH PROCESSING")
    print("="*70)

    start_time = time.time()

    results = process_batch(
        video_files=video_files,
        output_dir=args.output_dir,
        player_model=args.player_model,
        ball_model=args.ball_model,
        player_confidence=args.confidence,
        ball_confidence=args.ball_confidence,
        export_stats=not args.no_export_stats,
        skip_existing=args.skip_existing
    )

    total_time = time.time() - start_time

    # Print summary
    print("\n" + "="*70)
    print("BATCH PROCESSING SUMMARY")
    print("="*70)
    print(f"\nTotal videos: {results['total']}")
    print(f"  ✓ Successful: {results['successful']}")
    print(f"  ✗ Failed: {results['failed']}")
    print(f"  ⊗ Skipped: {results['skipped']}")
    print(f"\nTotal time: {total_time/60:.1f} minutes ({total_time:.1f} seconds)")

    if results['successful'] > 0:
        avg_time = total_time / results['successful']
        print(f"Average time per video: {avg_time:.1f} seconds")

    if results['errors']:
        print(f"\nErrors:")
        for error in results['errors']:
            print(f"  - {error['file']}: {error['error']}")

    print()

    return 0 if results['failed'] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
