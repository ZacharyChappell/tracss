from __future__ import annotations

import numpy as np
import pytest

from tracss.core.edges import (
    detect_gradient_peak_edges,
    detect_profile_edges,
    detect_threshold_crossing_edges,
    detect_valid_extent_edges,
    edge_table_from_profiles,
    interpolate_profile_centre,
    valid_side_indices,
    validate_profile_edge_inputs,
)


def test_validate_profile_edge_inputs_requires_increasing_offsets() -> None:
    values = np.array([1.0, 2.0, 3.0])
    valid = np.array([True, True, True])
    offsets = np.array([-1.0, -1.0, 1.0])

    with pytest.raises(ValueError, match="strictly increasing"):
        validate_profile_edge_inputs(values, valid, offsets)


def test_valid_side_indices_splits_negative_and_positive_offsets() -> None:
    valid = np.array([True, True, True, False, True])
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    left, right = valid_side_indices(valid, offsets)

    np.testing.assert_array_equal(left, [0, 1])
    np.testing.assert_array_equal(right, [4])


def test_interpolate_profile_centre_uses_existing_zero_sample() -> None:
    value = interpolate_profile_centre(
        values=np.array([1.0, 2.0, 3.0]),
        valid=np.array([True, True, True]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    assert value == pytest.approx(2.0)


def test_interpolate_profile_centre_interpolates_when_zero_absent() -> None:
    value = interpolate_profile_centre(
        values=np.array([1.0, 3.0]),
        valid=np.array([True, True]),
        offsets_mm=np.array([-1.0, 1.0]),
    )

    assert value == pytest.approx(2.0)


def test_valid_extent_edges_select_outermost_valid_side_samples() -> None:
    edges = detect_valid_extent_edges(
        values=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        valid=np.array([True, True, True, True, True]),
        offsets_mm=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
    )

    assert edges.ok
    assert edges.strategy == "valid_extent"
    assert edges.left is not None
    assert edges.right is not None
    assert edges.left.offset_mm == pytest.approx(-2.0)
    assert edges.right.offset_mm == pytest.approx(2.0)
    assert edges.width_mm == pytest.approx(4.0)


def test_valid_extent_edges_fail_when_one_side_missing() -> None:
    edges = detect_valid_extent_edges(
        values=np.array([np.nan, np.nan, 2.0, 3.0, 4.0]),
        valid=np.array([False, False, True, True, True]),
        offsets_mm=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
    )

    assert not edges.ok
    assert edges.status == "missing_left_or_right_edge"


def test_gradient_peak_edges_select_strongest_side_transitions() -> None:
    edges = detect_gradient_peak_edges(
        values=np.array([0.0, 0.0, 1.0, 5.0, 5.0]),
        valid=np.array([True, True, True, True, True]),
        offsets_mm=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
    )

    assert edges.ok
    assert edges.left is not None
    assert edges.right is not None
    assert edges.left.offset_mm == pytest.approx(-1.0)
    assert edges.right.offset_mm == pytest.approx(1.0)


def test_threshold_crossing_edges_select_midpoint_like_samples() -> None:
    edges = detect_threshold_crossing_edges(
        values=np.array([0.2, 0.6, 1.0, 0.6, 0.2]),
        valid=np.array([True, True, True, True, True]),
        offsets_mm=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        threshold_fraction=0.5,
    )

    assert edges.ok
    assert edges.left is not None
    assert edges.right is not None
    assert edges.left.offset_mm == pytest.approx(-1.0)
    assert edges.right.offset_mm == pytest.approx(1.0)


def test_detect_profile_edges_dispatches_half_max() -> None:
    edges = detect_profile_edges(
        values=np.array([0.2, 0.6, 1.0, 0.6, 0.2]),
        valid=np.array([True, True, True, True, True]),
        offsets_mm=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        strategy="half_max",
    )

    assert edges.ok
    assert edges.strategy == "half_max"


def test_edge_table_from_profiles_returns_one_row_per_profile() -> None:
    values = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.2, 0.6, 1.0, 0.6, 0.2],
        ]
    )
    valid = np.ones_like(values, dtype=bool)
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    table = edge_table_from_profiles(
        values,
        valid,
        offsets,
        strategy="valid_extent",
    )

    assert len(table) == 2
    assert {"edge_strategy", "left_edge_offset_mm", "right_edge_offset_mm"}.issubset(
        table.columns
    )


def test_boundary_change_point_edges_detect_stable_step_boundaries() -> None:
    from tracss.core.edges import detect_boundary_change_point_edges

    values = np.array([0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    offsets = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    valid = np.ones_like(values, dtype=bool)

    edges = detect_boundary_change_point_edges(
        values=values,
        valid=valid,
        offsets_mm=offsets,
        min_window_samples=2,
    )

    assert edges.ok
    assert edges.left is not None
    assert edges.right is not None
    assert edges.left.offset_mm == pytest.approx(-2.0)
    assert edges.right.offset_mm == pytest.approx(2.0)
    assert edges.left.confidence > 0.5
    assert edges.right.confidence > 0.5


def test_detect_profile_edges_dispatches_boundary_change_point() -> None:
    values = np.array([0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    offsets = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    valid = np.ones_like(values, dtype=bool)

    edges = detect_profile_edges(
        values=values,
        valid=valid,
        offsets_mm=offsets,
        strategy="boundary_change_point",
    )

    assert edges.ok
    assert edges.strategy == "boundary_change_point"
