from __future__ import annotations

import numpy as np

from tracss.core.frames import (
    build_reference_guided_frame,
    compare_frames,
    estimate_ordered_tangents,
    frame_quality_summary,
)


def test_estimate_ordered_tangents_for_straight_x_axis() -> None:
    coords = np.column_stack(
        [
            np.arange(5, dtype=float),
            np.zeros(5, dtype=float),
            np.zeros(5, dtype=float),
        ]
    )

    tangents = estimate_ordered_tangents(coords)

    np.testing.assert_allclose(tangents, np.tile([1.0, 0.0, 0.0], (5, 1)))


def test_reference_guided_frame_uses_projected_reference_axis() -> None:
    coords = np.column_stack(
        [
            np.arange(6, dtype=float),
            np.zeros(6, dtype=float),
            np.zeros(6, dtype=float),
        ]
    )

    frame = build_reference_guided_frame(
        coords,
        reference_axes=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )

    assert frame.valid.all()
    np.testing.assert_allclose(
        frame.tangents,
        np.tile([1.0, 0.0, 0.0], (6, 1)),
    )
    np.testing.assert_allclose(
        frame.primary_axis,
        np.tile([0.0, 1.0, 0.0], (6, 1)),
    )
    np.testing.assert_allclose(
        frame.secondary_axis,
        np.tile([0.0, 0.0, 1.0], (6, 1)),
    )
    assert np.max(frame.twist_angle_degrees) == 0.0


def test_reference_guided_frame_falls_back_when_reference_parallel_to_tangent() -> None:
    coords = np.column_stack(
        [
            np.arange(6, dtype=float),
            np.zeros(6, dtype=float),
            np.zeros(6, dtype=float),
        ]
    )

    frame = build_reference_guided_frame(
        coords,
        reference_axes=((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )

    assert frame.valid.all()
    np.testing.assert_allclose(
        frame.primary_axis,
        np.tile([0.0, 0.0, 1.0], (6, 1)),
    )
    np.testing.assert_array_equal(frame.selected_reference_axis, np.ones(6, dtype=int))


def test_reference_guided_frame_sign_is_continuous_on_curved_path() -> None:
    x = np.linspace(0.0, 10.0, 30)
    y = 2.0 * np.sin(x / 10.0 * np.pi)
    z = np.zeros_like(x)
    coords = np.column_stack([x, y, z])

    frame = build_reference_guided_frame(
        coords,
        reference_axes=((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    )

    assert frame.valid.all()
    adjacent_dots = np.sum(frame.primary_axis[1:] * frame.primary_axis[:-1], axis=1)
    assert np.all(adjacent_dots > 0.0)

    summary = frame_quality_summary(frame)
    assert summary["valid_fraction"] == 1.0
    assert summary["p95_twist_angle_degrees"] < 45.0


def test_compare_frames_detects_matching_frames() -> None:
    coords = np.column_stack(
        [
            np.arange(6, dtype=float),
            np.zeros(6, dtype=float),
            np.zeros(6, dtype=float),
        ]
    )
    frame_a = build_reference_guided_frame(coords)
    frame_b = build_reference_guided_frame(coords)

    comparison = compare_frames(frame_a, frame_b)

    assert comparison["primary_axis_angle_degrees"].max() == 0.0
    assert comparison["secondary_axis_angle_degrees"].max() == 0.0
    assert comparison["tangent_angle_degrees"].max() == 0.0
