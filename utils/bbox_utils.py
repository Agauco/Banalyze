"""
Bounding Box Utilities
Helper functions for working with bounding boxes.
"""

import numpy as np
from typing import Tuple, List


def get_bbox_center(bbox: np.ndarray) -> np.ndarray:
    """
    Calculate the center point of a bounding box.

    Args:
        bbox: Bounding box in format [x1, y1, x2, y2]

    Returns:
        Center point as [x, y]
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return np.array([center_x, center_y])


def get_bbox_bottom_center(bbox: np.ndarray) -> np.ndarray:
    """
    Get the bottom center point of a bounding box (foot position).
    Useful for perspective transformation and distance calculation.

    Args:
        bbox: Bounding box in format [x1, y1, x2, y2]

    Returns:
        Bottom center point as [x, y]
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    bottom_y = y2
    return np.array([center_x, bottom_y])


def get_bbox_width(bbox: np.ndarray) -> float:
    """
    Get width of bounding box.

    Args:
        bbox: Bounding box in format [x1, y1, x2, y2]

    Returns:
        Width in pixels
    """
    x1, y1, x2, y2 = bbox
    return x2 - x1


def get_bbox_height(bbox: np.ndarray) -> float:
    """
    Get height of bounding box.

    Args:
        bbox: Bounding box in format [x1, y1, x2, y2]

    Returns:
        Height in pixels
    """
    x1, y1, x2, y2 = bbox
    return y2 - y1


def get_bbox_area(bbox: np.ndarray) -> float:
    """
    Calculate area of bounding box.

    Args:
        bbox: Bounding box in format [x1, y1, x2, y2]

    Returns:
        Area in square pixels
    """
    width = get_bbox_width(bbox)
    height = get_bbox_height(bbox)
    return width * height


def calculate_iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox1: First bounding box [x1, y1, x2, y2]
        bbox2: Second bounding box [x1, y1, x2, y2]

    Returns:
        IoU score (0-1)
    """
    # Get coordinates of intersection rectangle
    x1_inter = max(bbox1[0], bbox2[0])
    y1_inter = max(bbox1[1], bbox2[1])
    x2_inter = min(bbox1[2], bbox2[2])
    y2_inter = min(bbox1[3], bbox2[3])

    # Calculate intersection area
    if x2_inter < x1_inter or y2_inter < y1_inter:
        intersection = 0.0
    else:
        intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)

    # Calculate union area
    area1 = get_bbox_area(bbox1)
    area2 = get_bbox_area(bbox2)
    union = area1 + area2 - intersection

    # Calculate IoU
    if union == 0:
        return 0.0

    return intersection / union


def is_point_in_bbox(point: np.ndarray, bbox: np.ndarray) -> bool:
    """
    Check if a point is inside a bounding box.

    Args:
        point: Point coordinates [x, y]
        bbox: Bounding box [x1, y1, x2, y2]

    Returns:
        True if point is inside bbox
    """
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def calculate_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        point1: First point [x, y]
        point2: Second point [x, y]

    Returns:
        Distance in pixels
    """
    return np.linalg.norm(point1 - point2)


def expand_bbox(bbox: np.ndarray, factor: float) -> np.ndarray:
    """
    Expand bounding box by a factor around its center.

    Args:
        bbox: Bounding box [x1, y1, x2, y2]
        factor: Expansion factor (e.g., 1.2 = 20% larger)

    Returns:
        Expanded bounding box
    """
    center = get_bbox_center(bbox)
    width = get_bbox_width(bbox)
    height = get_bbox_height(bbox)

    new_width = width * factor
    new_height = height * factor

    x1 = center[0] - new_width / 2
    y1 = center[1] - new_height / 2
    x2 = center[0] + new_width / 2
    y2 = center[1] + new_height / 2

    return np.array([x1, y1, x2, y2])


def clip_bbox_to_frame(bbox: np.ndarray, frame_width: int, frame_height: int) -> np.ndarray:
    """
    Clip bounding box coordinates to frame boundaries.

    Args:
        bbox: Bounding box [x1, y1, x2, y2]
        frame_width: Frame width in pixels
        frame_height: Frame height in pixels

    Returns:
        Clipped bounding box
    """
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(x1, frame_width))
    y1 = max(0, min(y1, frame_height))
    x2 = max(0, min(x2, frame_width))
    y2 = max(0, min(y2, frame_height))

    return np.array([x1, y1, x2, y2])


def bbox_to_xywh(bbox: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Convert bounding box from [x1, y1, x2, y2] to [x, y, w, h] format.

    Args:
        bbox: Bounding box [x1, y1, x2, y2]

    Returns:
        (x, y, width, height) where x,y is top-left corner
    """
    x1, y1, x2, y2 = bbox
    return (x1, y1, x2 - x1, y2 - y1)


def xywh_to_bbox(x: float, y: float, w: float, h: float) -> np.ndarray:
    """
    Convert [x, y, w, h] format to [x1, y1, x2, y2] bounding box.

    Args:
        x: Top-left x coordinate
        y: Top-left y coordinate
        w: Width
        h: Height

    Returns:
        Bounding box [x1, y1, x2, y2]
    """
    return np.array([x, y, x + w, y + h])


def get_closest_bbox(point: np.ndarray, bboxes: List[np.ndarray]) -> Tuple[int, float]:
    """
    Find the closest bounding box to a point.

    Args:
        point: Point coordinates [x, y]
        bboxes: List of bounding boxes

    Returns:
        (index, distance) of closest bbox
    """
    if len(bboxes) == 0:
        return -1, float('inf')

    min_distance = float('inf')
    min_idx = -1

    for idx, bbox in enumerate(bboxes):
        bbox_center = get_bbox_center(bbox)
        distance = calculate_distance(point, bbox_center)

        if distance < min_distance:
            min_distance = distance
            min_idx = idx

    return min_idx, min_distance


if __name__ == "__main__":
    # Example usage
    print("BBox Utilities - Test")
    print("=" * 50)

    # Example bbox
    bbox = np.array([100, 100, 200, 300])

    print(f"BBox: {bbox}")
    print(f"Center: {get_bbox_center(bbox)}")
    print(f"Bottom Center: {get_bbox_bottom_center(bbox)}")
    print(f"Width: {get_bbox_width(bbox)}")
    print(f"Height: {get_bbox_height(bbox)}")
    print(f"Area: {get_bbox_area(bbox)}")

    # IoU example
    bbox2 = np.array([150, 150, 250, 350])
    print(f"\nBBox2: {bbox2}")
    print(f"IoU: {calculate_iou(bbox, bbox2):.3f}")

    # Point in bbox
    point = np.array([150, 200])
    print(f"\nPoint {point} in BBox1: {is_point_in_bbox(point, bbox)}")
