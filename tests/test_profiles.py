from __future__ import annotations

import numpy as np
import pytest

from tracss.core.profiles import (
    interpolate_profile_at_zero,
    profile_derivative,
    profile_valid_fraction,
    profiles_to_long_dataframe,
    sample_multiple_maps,
    sample_profiles,
    split_profile_sides,
)


def test_sample_profiles_samples_linear_image_along_normal_axis() -> None:
    grid = np.indices((5, 5, 5), dtype=float)
    image = grid[0]

    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
        spacing=(1.0, 1.0, 1.0),
    )

    assert profiles.values.shape == (1, 3)
    np.testing.assert_allclose(profiles.values[0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(profiles.valid[0], [True, True, True])


def test_sample_profiles_respects_anisotropic_spacing() -> None:
    grid = np.indices((5, 5, 5), dtype=float)
    image = grid[0]

    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-2.0, 0.0, 2.0]),
        spacing=(2.0, 1.0, 1.0),
    )

    np.testing.assert_allclose(profiles.values[0], [1.0, 2.0, 3.0])


def test_sample_profiles_marks_out_of_bounds_samples_invalid() -> None:
    image = np.ones((5, 5, 5), dtype=float)

    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[0, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    np.testing.assert_array_equal(profiles.valid[0], [False, True, True])
    assert np.isnan(profiles.values[0, 0])


def test_sample_profiles_respects_mask() -> None:
    image = np.ones((5, 5, 5), dtype=float)
    mask = np.ones_like(image, dtype=bool)
    mask[3, 2, 2] = False

    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
        mask=mask,
    )

    np.testing.assert_array_equal(profiles.valid[0], [True, True, False])


def test_sample_multiple_maps_returns_named_profiles() -> None:
    image_a = np.ones((5, 5, 5), dtype=float)
    image_b = np.full((5, 5, 5), 2.0, dtype=float)

    out = sample_multiple_maps(
        {"a": image_a, "b": image_b},
        skeleton_coordinates=np.array([[2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    assert set(out) == {"a", "b"}
    np.testing.assert_allclose(out["a"].values, [[1.0, 1.0, 1.0]])
    np.testing.assert_allclose(out["b"].values, [[2.0, 2.0, 2.0]])


def test_profiles_to_long_dataframe_has_expected_rows_and_columns() -> None:
    image = np.ones((5, 5, 5), dtype=float)
    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    df = profiles_to_long_dataframe(profiles, value_name="qsm")

    assert len(df) == 3
    assert {"skeleton_index", "offset_mm", "qsm", "valid"}.issubset(df.columns)


def test_profile_valid_fraction_computes_per_profile_fraction() -> None:
    image = np.ones((5, 5, 5), dtype=float)

    profiles = sample_profiles(
        image,
        skeleton_coordinates=np.array([[0, 2, 2], [2, 2, 2]]),
        normals=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    np.testing.assert_allclose(profile_valid_fraction(profiles), [2 / 3, 1.0])


def test_split_profile_sides_returns_left_centre_right() -> None:
    values = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    valid = np.array([True, True, True, False, True])
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    sides = split_profile_sides(values, valid, offsets)

    np.testing.assert_allclose(sides["left"][0], [10.0, 20.0])
    np.testing.assert_allclose(sides["centre"][0], [30.0])
    np.testing.assert_allclose(sides["right"][0], [40.0, 50.0])


def test_interpolate_profile_at_zero_uses_existing_valid_zero() -> None:
    value = interpolate_profile_at_zero(
        values=np.array([1.0, 2.0, 3.0]),
        valid=np.array([True, True, True]),
        offsets_mm=np.array([-1.0, 0.0, 1.0]),
    )

    assert value == pytest.approx(2.0)


def test_interpolate_profile_at_zero_interpolates_when_zero_absent() -> None:
    value = interpolate_profile_at_zero(
        values=np.array([1.0, 3.0]),
        valid=np.array([True, True]),
        offsets_mm=np.array([-1.0, 1.0]),
    )

    assert value == pytest.approx(2.0)


def test_profile_derivative_on_linear_profile() -> None:
    derivative = profile_derivative(
        values=np.array([0.0, 1.0, 2.0, 3.0]),
        offsets_mm=np.array([0.0, 1.0, 2.0, 3.0]),
    )

    np.testing.assert_allclose(derivative, [1.0, 1.0, 1.0, 1.0])
