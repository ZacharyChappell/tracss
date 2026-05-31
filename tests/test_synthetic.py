from __future__ import annotations

import numpy as np
import pytest

from tracss.synthetic import (
    PhantomConfig,
    ScalarProfile,
    add_gaussian_noise,
    add_partial_volume_shell,
    bias_field,
    make_crossing_cylinders,
    make_curved_cylinder,
    make_phantom,
    make_straight_cylinder,
    make_variable_width_cylinder,
    shift_image,
)


def test_make_straight_cylinder_has_expected_shapes_and_metadata() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(32, 32, 32), radius_mm=4.0))

    assert phantom.reference.shape == (32, 32, 32)
    assert phantom.scalar.shape == (32, 32, 32)
    assert phantom.mask.shape == (32, 32, 32)
    assert phantom.spacing == (1.0, 1.0, 1.0)
    assert phantom.ground_truth.skeleton_coordinates.shape[1] == 3
    assert phantom.ground_truth.metadata["kind"] == "straight_cylinder"
    assert np.all(phantom.scalar[phantom.mask] >= 0)


def test_straight_cylinder_centreline_has_high_centre_values() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(32, 32, 32), radius_mm=4.0))
    coords = phantom.ground_truth.skeleton_coordinates
    values = phantom.scalar[tuple(coords.T)]

    np.testing.assert_allclose(values, np.ones_like(values), atol=1e-12)


def test_curved_cylinder_has_nonconstant_y_coordinates() -> None:
    phantom = make_curved_cylinder(
        PhantomConfig(
            kind="curved_cylinder",
            shape=(48, 48, 48),
            radius_mm=3.0,
            curve_amplitude_mm=5.0,
        )
    )
    coords = phantom.ground_truth.skeleton_coordinates

    assert np.unique(coords[:, 1]).size > 1
    assert phantom.ground_truth.metadata["kind"] == "curved_cylinder"


def test_variable_width_cylinder_records_radius_range() -> None:
    phantom = make_variable_width_cylinder(
        PhantomConfig(
            kind="variable_width_cylinder",
            shape=(48, 48, 48),
            radius_mm=4.0,
            width_amplitude_fraction=0.5,
        )
    )

    metadata = phantom.ground_truth.metadata
    assert metadata["min_radius_mm"] < 4.0
    assert metadata["max_radius_mm"] > 4.0


def test_crossing_cylinders_contains_more_mask_than_single_cylinder() -> None:
    config = PhantomConfig(
        kind="crossing_cylinders",
        shape=(48, 48, 48),
        radius_mm=3.0,
    )
    crossing = make_crossing_cylinders(config)
    straight = make_straight_cylinder(PhantomConfig(shape=(48, 48, 48), radius_mm=3.0))

    assert np.sum(crossing.mask) > np.sum(straight.mask)
    assert crossing.ground_truth.metadata["kind"] == "crossing_cylinders"


def test_make_phantom_dispatches_by_kind() -> None:
    phantom = make_phantom(
        PhantomConfig(kind="straight_cylinder", shape=(24, 24, 24), radius_mm=3.0)
    )

    assert phantom.ground_truth.metadata["kind"] == "straight_cylinder"


def test_asymmetric_scalar_profile_requires_signed_axis() -> None:
    profile = ScalarProfile(kind="asymmetric_linear", radius_mm=3.0)

    with pytest.raises(ValueError, match="signed_axis_mm"):
        profile.evaluate(np.array([0.0, 1.0, 2.0]))


def test_asymmetric_profile_changes_opposite_sides() -> None:
    profile = ScalarProfile(
        kind="asymmetric_linear",
        radius_mm=4.0,
        centre_value=1.0,
        edge_value=0.0,
        asymmetry=0.5,
    )
    radial = np.array([2.0, 2.0])
    signed = np.array([-2.0, 2.0])

    values = profile.evaluate(radial, signed_axis_mm=signed)

    assert values[0] < values[1]


def test_gaussian_noise_is_reproducible() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(24, 24, 24), radius_mm=3.0))

    noisy_a = add_gaussian_noise(phantom, sigma=0.1, seed=123)
    noisy_b = add_gaussian_noise(phantom, sigma=0.1, seed=123)

    np.testing.assert_allclose(noisy_a.scalar, noisy_b.scalar)


def test_shift_image_scalar_only_preserves_reference() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(24, 24, 24), radius_mm=3.0))

    shifted = shift_image(phantom, shift_voxels=(0.5, 0.0, 0.0), scalar_only=True)

    np.testing.assert_allclose(shifted.reference, phantom.reference)
    assert not np.allclose(shifted.scalar, phantom.scalar)


def test_partial_volume_shell_changes_edge_values() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(32, 32, 32), radius_mm=5.0))

    modified = add_partial_volume_shell(
        phantom,
        shell_value=9.0,
        shell_width_mm=1.0,
    )

    changed = modified.scalar != phantom.scalar
    assert np.any(changed & phantom.mask)
    assert np.nanmax(modified.scalar) == pytest.approx(9.0)


def test_bias_field_preserves_shape_and_changes_scalar() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(32, 32, 32), radius_mm=4.0))

    biased = bias_field(phantom, coefficients=(0.1, 0.0, 0.0))

    assert biased.scalar.shape == phantom.scalar.shape
    assert not np.allclose(biased.scalar, phantom.scalar)


def test_ground_truth_profile_table_has_one_row_per_skeleton_point() -> None:
    phantom = make_straight_cylinder(PhantomConfig(shape=(24, 24, 24), radius_mm=3.0))

    table = phantom.ground_truth.to_profile_table()

    assert len(table) == phantom.ground_truth.skeleton_coordinates.shape[0]
    assert {"skeleton_index", "i", "j", "k", "normal_i"}.issubset(table.columns)


def test_invalid_phantom_config_rejected() -> None:
    with pytest.raises(ValueError):
        PhantomConfig(shape=(0, 32, 32))

    with pytest.raises(ValueError):
        PhantomConfig(radius_mm=0.0)

    with pytest.raises(ValueError):
        PhantomConfig(length_fraction=1.5)
