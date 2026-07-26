from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


Box = Tuple[int, float, float, float, float]


def box_iou(first: Box, second: Box) -> float:
    _, cx1, cy1, w1, h1 = first
    _, cx2, cy2, w2, h2 = second

    first_xyxy = (cx1 - w1 / 2, cy1 - h1 / 2, cx1 + w1 / 2, cy1 + h1 / 2)
    second_xyxy = (cx2 - w2 / 2, cy2 - h2 / 2, cx2 + w2 / 2, cy2 + h2 / 2)

    x1 = max(first_xyxy[0], second_xyxy[0])
    y1 = max(first_xyxy[1], second_xyxy[1])
    x2 = min(first_xyxy[2], second_xyxy[2])
    y2 = min(first_xyxy[3], second_xyxy[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, w1) * max(0.0, h1)
    area2 = max(0.0, w2) * max(0.0, h2)
    return intersection / (area1 + area2 - intersection + 1e-12)


def _distance(first: Box, second: Box):
    _, cx1, cy1, w1, h1 = first
    _, cx2, cy2, w2, h2 = second
    return (
        math.hypot(cx1 - cx2, cy1 - cy2),
        math.hypot(w1 - w2, h1 - h2),
    )


def match_boxes(
    left: Sequence[Box],
    right: Sequence[Box],
    iou_threshold: float,
    center_threshold: float,
    size_threshold: float,
):
    """Match boxes class-agnostically by location and size.

    Class priority is resolved after spatial matching. This supports the
    Spine-1 rule where fracture and metastasis may occupy the same vertebra.
    """
    if not left or not right:
        return [], list(range(len(left))), list(range(len(right)))

    cost = np.zeros((len(left), len(right)), dtype=np.float32)
    for row, first in enumerate(left):
        for column, second in enumerate(right):
            center, size = _distance(first, second)
            cost[row, column] = center + 0.5 * size

    if linear_sum_assignment is not None:
        rows, columns = linear_sum_assignment(cost)
    else:
        rows, columns = [], []
        unused = set(range(len(right)))
        for row in range(len(left)):
            if not unused:
                break
            column = min(unused, key=lambda index: cost[row, index])
            rows.append(row)
            columns.append(column)
            unused.remove(column)

    matched = []
    for left_index, right_index in zip(rows, columns):
        iou = box_iou(left[left_index], right[right_index])
        center, size = _distance(left[left_index], right[right_index])
        if iou >= iou_threshold or (
            center <= center_threshold and size <= size_threshold
        ):
            matched.append((int(left_index), int(right_index)))

    matched_left = {pair[0] for pair in matched}
    matched_right = {pair[1] for pair in matched}
    return (
        matched,
        [index for index in range(len(left)) if index not in matched_left],
        [index for index in range(len(right)) if index not in matched_right],
    )


def _interpolate_box(
    first: Box,
    second: Box,
    alpha: float,
    class_priority: Dict[int, int],
) -> Box:
    first_class, *first_coordinates = first
    second_class, *second_coordinates = second
    selected_class = max(
        (first_class, second_class),
        key=lambda class_id: class_priority.get(class_id, 0),
    )
    coordinates = [
        (1.0 - alpha) * left + alpha * right
        for left, right in zip(first_coordinates, second_coordinates)
    ]
    return (selected_class, *coordinates)


def interpolate_detection_labels(
    left: Sequence[Box],
    right: Sequence[Box],
    alpha: float = 0.5,
    iou_threshold: float = 0.05,
    center_threshold: float = 0.15,
    size_threshold: float = 0.20,
    keep_unmatched: bool = True,
    class_priority: Dict[int, int] | None = None,
) -> List[Box]:
    class_priority = class_priority or {}
    matched, unmatched_left, unmatched_right = match_boxes(
        left,
        right,
        iou_threshold,
        center_threshold,
        size_threshold,
    )
    output = [
        _interpolate_box(
            left[left_index],
            right[right_index],
            alpha,
            class_priority,
        )
        for left_index, right_index in matched
    ]

    if keep_unmatched:
        output.extend(left[index] for index in unmatched_left)
        output.extend(right[index] for index in unmatched_right)

    return output
