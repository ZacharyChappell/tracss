from __future__ import annotations

import numpy as np
import pytest

from tracss.core.ordering import order_single_path_skeleton


def test_order_single_path_skeleton_orders_straight_line() -> None:
    skeleton = np.zeros((8, 5, 5), dtype=bool)
    skeleton[1:7, 2, 2] = True

    ordered = order_single_path_skeleton(skeleton)

    assert ordered.n_points == 6
    np.testing.assert_array_equal(ordered.coordinates[:, 0], np.arange(1, 7))
    assert ordered.endpoint_indices.tolist() == [0, 5]


def test_order_single_path_skeleton_orders_diagonal_path() -> None:
    skeleton = np.zeros((6, 6, 6), dtype=bool)
    coords = np.asarray([[1, 1, 1], [2, 2, 1], [3, 3, 1], [4, 4, 1]])
    skeleton[tuple(coords.T)] = True

    ordered = order_single_path_skeleton(skeleton, connectivity=26)

    np.testing.assert_array_equal(ordered.coordinates, coords)


def test_order_single_path_skeleton_rejects_branch() -> None:
    skeleton = np.zeros((7, 7, 7), dtype=bool)
    skeleton[1:6, 3, 3] = True
    skeleton[3, 4, 3] = True

    with pytest.raises(ValueError, match="branch|junction"):
        order_single_path_skeleton(skeleton)


def test_order_single_path_skeleton_rejects_disconnected_segments() -> None:
    skeleton = np.zeros((8, 8, 8), dtype=bool)
    skeleton[1:4, 2, 2] = True
    skeleton[5:7, 2, 2] = True

    with pytest.raises(ValueError, match="disconnected|unvisited|endpoints"):
        order_single_path_skeleton(skeleton)
