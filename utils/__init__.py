"""
Utilities package for basketball analysis system.
"""

from .bbox_utils import (
    get_bbox_center,
    get_bbox_bottom_center,
    get_bbox_width,
    get_bbox_height,
    get_bbox_area,
    calculate_iou,
    is_point_in_bbox,
    calculate_distance,
    expand_bbox,
    clip_bbox_to_frame,
    bbox_to_xywh,
    xywh_to_bbox,
    get_closest_bbox
)

from .video_utils import (
    VideoReader,
    VideoWriter,
    get_video_info,
    save_frame_as_image,
    extract_frames,
    resize_frame,
    draw_text_with_background
)

from .export_utils import (
    StatisticsExporter,
    export_analysis_to_json,
    export_players_to_csv
)

__all__ = [
    # BBox utilities
    'get_bbox_center',
    'get_bbox_bottom_center',
    'get_bbox_width',
    'get_bbox_height',
    'get_bbox_area',
    'calculate_iou',
    'is_point_in_bbox',
    'calculate_distance',
    'expand_bbox',
    'clip_bbox_to_frame',
    'bbox_to_xywh',
    'xywh_to_bbox',
    'get_closest_bbox',
    # Video utilities
    'VideoReader',
    'VideoWriter',
    'get_video_info',
    'save_frame_as_image',
    'extract_frames',
    'resize_frame',
    'draw_text_with_background',
    # Export utilities
    'StatisticsExporter',
    'export_analysis_to_json',
    'export_players_to_csv'
]
