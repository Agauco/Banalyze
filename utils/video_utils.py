"""
Video Utilities
Helper functions for video reading, writing, and processing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Generator


class VideoReader:
    """
    Convenient wrapper around cv2.VideoCapture for reading videos.
    """

    def __init__(self, video_path: str):
        """
        Initialize video reader.

        Args:
            video_path: Path to video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read next frame from video.

        Returns:
            Frame as numpy array or None if end of video
        """
        ret, frame = self.cap.read()
        return frame if ret else None

    def read_frame_at(self, frame_number: int) -> Optional[np.ndarray]:
        """
        Read frame at specific position.

        Args:
            frame_number: Frame number to read

        Returns:
            Frame or None if failed
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        return self.read_frame()

    def get_current_frame_number(self) -> int:
        """Get current frame position."""
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def iter_frames(self, start: int = 0, end: Optional[int] = None) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Iterate over frames in range.

        Args:
            start: Starting frame number
            end: Ending frame number (None = end of video)

        Yields:
            (frame_number, frame) tuples
        """
        if start > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        if end is None:
            end = self.total_frames

        frame_num = start
        while frame_num < end:
            frame = self.read_frame()
            if frame is None:
                break

            yield frame_num, frame
            frame_num += 1

    def release(self):
        """Release video capture."""
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __repr__(self) -> str:
        return (f"VideoReader(path={self.video_path}, "
                f"fps={self.fps}, frames={self.total_frames}, "
                f"size={self.width}x{self.height})")


class VideoWriter:
    """
    Convenient wrapper around cv2.VideoWriter.
    """

    def __init__(
        self,
        output_path: str,
        fps: int,
        width: int,
        height: int,
        fourcc: str = 'XVID'
    ):
        """
        Initialize video writer.

        Args:
            output_path: Output video file path
            fps: Frames per second
            width: Frame width
            height: Frame height
            fourcc: Video codec (XVID, mp4v, etc.)
        """
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height

        # Create output directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Initialize writer
        fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
        self.writer = cv2.VideoWriter(output_path, fourcc_code, fps, (width, height))

        if not self.writer.isOpened():
            raise ValueError(f"Could not create video writer for: {output_path}")

    def write_frame(self, frame: np.ndarray):
        """
        Write a frame to video.

        Args:
            frame: Frame to write
        """
        # Ensure frame has correct size
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))

        self.writer.write(frame)

    def release(self):
        """Release video writer."""
        if self.writer is not None:
            self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __repr__(self) -> str:
        return (f"VideoWriter(path={self.output_path}, "
                f"fps={self.fps}, size={self.width}x{self.height})")


def get_video_info(video_path: str) -> dict:
    """
    Get video information without reading frames.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    info = {
        'path': video_path,
        'fps': int(cap.get(cv2.CAP_PROP_FPS)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration_seconds': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / int(cap.get(cv2.CAP_PROP_FPS))
    }

    cap.release()
    return info


def save_frame_as_image(frame: np.ndarray, output_path: str):
    """
    Save a single frame as image file.

    Args:
        frame: Frame to save
        output_path: Output image path (e.g., 'frame_001.jpg')
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, frame)


def extract_frames(
    video_path: str,
    output_dir: str,
    step: int = 1,
    start: int = 0,
    end: Optional[int] = None
):
    """
    Extract frames from video and save as images.

    Args:
        video_path: Path to video file
        output_dir: Directory to save frames
        step: Extract every Nth frame
        start: Starting frame
        end: Ending frame (None = all)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with VideoReader(video_path) as reader:
        for frame_num, frame in reader.iter_frames(start, end):
            if frame_num % step == 0:
                output_file = output_path / f"frame_{frame_num:06d}.jpg"
                cv2.imwrite(str(output_file), frame)

    print(f"Extracted frames to: {output_dir}")


def resize_frame(
    frame: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale: Optional[float] = None
) -> np.ndarray:
    """
    Resize frame to specified dimensions or scale.

    Args:
        frame: Input frame
        width: Target width (None to auto-calculate from height)
        height: Target height (None to auto-calculate from width)
        scale: Scale factor (e.g., 0.5 = half size)

    Returns:
        Resized frame
    """
    if scale is not None:
        new_width = int(frame.shape[1] * scale)
        new_height = int(frame.shape[0] * scale)
        return cv2.resize(frame, (new_width, new_height))

    if width is None and height is None:
        raise ValueError("Must specify width, height, or scale")

    h, w = frame.shape[:2]

    if width is None:
        # Calculate width from height
        aspect = w / h
        width = int(height * aspect)
    elif height is None:
        # Calculate height from width
        aspect = h / w
        height = int(width * aspect)

    return cv2.resize(frame, (width, height))


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    thickness: int = 2,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    padding: int = 5
):
    """
    Draw text with background rectangle.

    Args:
        frame: Frame to draw on
        text: Text to draw
        position: (x, y) position
        font_scale: Font scale
        thickness: Text thickness
        text_color: Text color (BGR)
        bg_color: Background color (BGR)
        padding: Padding around text
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position

    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )

    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness)


if __name__ == "__main__":
    # Example usage
    print("Video Utilities - Test")
    print("=" * 50)

    print("\nAvailable functions:")
    print("- VideoReader: Read video frames efficiently")
    print("- VideoWriter: Write processed frames to video")
    print("- get_video_info(): Get video properties")
    print("- extract_frames(): Extract frames as images")
    print("- resize_frame(): Resize frames")
    print("- draw_text_with_background(): Draw text with background")

    print("\nExample usage:")
    print("""
    # Read video
    with VideoReader('input.mp4') as reader:
        print(reader)
        for frame_num, frame in reader.iter_frames(0, 100):
            # Process frame
            pass

    # Write video
    with VideoWriter('output.avi', fps=30, width=1920, height=1080) as writer:
        writer.write_frame(frame)
    """)
