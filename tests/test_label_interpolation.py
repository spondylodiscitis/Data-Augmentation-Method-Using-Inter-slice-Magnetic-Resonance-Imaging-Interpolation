import numpy as np

from msi.labels.detection import interpolate_detection_labels
from msi.labels.segmentation import interpolate_segmentation_masks


def test_detection_priority_and_average():
    left = [(0, 0.4, 0.5, 0.2, 0.3)]
    right = [(1, 0.6, 0.5, 0.2, 0.3)]
    output = interpolate_detection_labels(
        left,
        right,
        class_priority={0: 10, 1: 100},
    )
    assert output[0][0] == 1
    assert abs(output[0][1] - 0.5) < 1e-6


def test_segmentation_interpolation_shape():
    left = np.zeros((4, 4), dtype=np.uint8)
    right = np.ones((4, 4), dtype=np.uint8)
    output = interpolate_segmentation_masks(left, right, 2)
    assert output.shape == left.shape
