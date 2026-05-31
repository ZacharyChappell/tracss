from __future__ import annotations

import numpy as np
import pytest

from tracss.core.geometry import (
    ImageGrid,
    distance_to_background,
    gaussian_gradient,
    hessian_eigh,
    hessian_matrix,
    in_bounds,
    make_offsets_mm,
    normalise_vectors,
    physical_offsets_to_voxel_offsets,
    sample_image,
    validate_3d_array,
    validate_3d_mask,
    validate_spacing,
    voxel_sizes_from_affine,
    voxel_to_world,
    world_to_voxel,
)


def test_image_grid_validates_shape_spacing_and_affine() -> None:
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    grid = ImageGrid(shape=(5, 6, 7), spacing=(2.0, 3.0, 4.0), affine=affine)

    assert grid.shape == (5, 6, 7)
    assert grid.spacing == (2.0, 3.0, 4.0)
    np.testing.assert_allclose(grid.spacing_array, [2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "spacing",
    [
        (1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, np.nan, 1.0),
    ],
)
def test_validate_spacing_rejects_invalid_spacing(spacing: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        validate_spacing(spacing)


def test_validate_3d_array_rejects_non_finite_by_default() -> None:
    image = np.zeros((3, 3, 3), dtype=float)
    image[1, 1, 1] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        validate_3d_array(image)


def test_validate_3d_mask_casts_to_bool() -> None:
    mask = np.array([[[0, 1], [2, 0]]], dtype=int)
    out = validate_3d_mask(mask)

    assert out.dtype == bool
    assert out.shape == mask.shape
    assert bool(out[0, 0, 1])
    assert bool(out[0, 1, 0])
    assert not bool(out[0, 0, 0])


def test_voxel_sizes_from_affine_handles_rotation_and_scaling() -> None:
    theta = np.pi / 2.0
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    scales = np.diag([2.0, 3.0, 4.0])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ scales

    assert voxel_sizes_from_affine(affine) == (2.0, 3.0, 4.0)


def test_voxel_world_round_trip() -> None:
    affine = np.array(
        [
            [2.0, 0.0, 0.0, 10.0],
            [0.0, 3.0, 0.0, -5.0],
            [0.0, 0.0, 4.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    voxel = np.array([[0.0, 0.0, 0.0], [1.5, 2.0, 3.0]])
    world = voxel_to_world(voxel, affine)
    recovered = world_to_voxel(world, affine)

    np.testing.assert_allclose(recovered, voxel)


def test_normalise_vectors_handles_zero_vectors_safely() -> None:
    vectors = np.array(
        [
            [3.0, 0.0, 4.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    out = normalise_vectors(vectors)

    np.testing.assert_allclose(out[0], [0.6, 0.0, 0.8])
    np.testing.assert_allclose(out[1], [0.0, 0.0, 0.0])


def test_make_offsets_mm_returns_symmetric_offsets() -> None:
    offsets = make_offsets_mm(radius_mm=2.0, step_mm=0.5)

    np.testing.assert_allclose(offsets, -offsets[::-1])
    assert np.any(np.isclose(offsets, 0.0))
    assert offsets[0] == -2.0
    assert offsets[-1] == 2.0


def test_physical_offsets_to_voxel_offsets_respects_spacing() -> None:
    unit_vectors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    offsets = np.array([-2.0, 0.0, 2.0])

    voxel_offsets = physical_offsets_to_voxel_offsets(
        unit_vectors,
        offsets,
        spacing=(2.0, 1.0, 4.0),
    )

    assert voxel_offsets.shape == (2, 3, 3)
    np.testing.assert_allclose(voxel_offsets[0, :, 0], [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(voxel_offsets[1, :, 2], [-0.5, 0.0, 0.5])


def test_in_bounds_supports_batched_coordinates() -> None:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [-0.1, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ]
    )

    out = in_bounds(coords, shape=(3, 3, 3))

    np.testing.assert_array_equal(out, [True, True, False, False])


def test_sample_image_trilinear_interpolation_on_linear_ramp() -> None:
    grid = np.indices((5, 5, 5), dtype=float)
    image = 2.0 * grid[0] + 3.0 * grid[1] + 4.0 * grid[2]

    coords = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.5, 2.0, 3.0],
            [1.0, 2.5, 3.0],
        ]
    )
    values = sample_image(image, coords, order=1)

    np.testing.assert_allclose(values, [20.0, 21.0, 21.5])


def test_gaussian_gradient_returns_physical_derivatives_for_linear_field() -> None:
    grid = np.indices((7, 7, 7), dtype=float)
    image = 2.0 * grid[0] + 3.0 * grid[1] + 4.0 * grid[2]

    gradient = gaussian_gradient(
        image,
        spacing=(2.0, 3.0, 4.0),
        sigma_mm=0.0,
    )

    np.testing.assert_allclose(gradient[3, 3, 3], [1.0, 1.0, 1.0])


def test_hessian_matrix_detects_quadratic_curvature() -> None:
    grid = np.indices((9, 9, 9), dtype=float)
    x = grid[0] - 4.0
    image = x**2

    hessian = hessian_matrix(image, spacing=(1.0, 1.0, 1.0), sigma_mm=1.0)

    assert hessian.shape == image.shape + (3, 3)
    assert hessian[4, 4, 4, 0, 0] > 0
    assert abs(hessian[4, 4, 4, 1, 1]) < hessian[4, 4, 4, 0, 0]


def test_hessian_eigh_returns_sorted_eigenpairs_by_absolute_value() -> None:
    hessian = np.zeros((1, 1, 1, 3, 3), dtype=float)
    hessian[0, 0, 0] = np.diag([5.0, 1.0, 3.0])

    values, vectors = hessian_eigh(hessian, sort_by_abs=True)

    np.testing.assert_allclose(values[0, 0, 0], [1.0, 3.0, 5.0])
    assert vectors.shape == (1, 1, 1, 3, 3)


def test_distance_to_background_uses_physical_spacing() -> None:
    mask = np.ones((5, 5, 5), dtype=bool)
    mask[0, :, :] = False

    distance = distance_to_background(mask, spacing=(2.0, 1.0, 1.0))

    assert distance[1, 2, 2] == pytest.approx(2.0)
    assert distance[2, 2, 2] == pytest.approx(4.0)
