from __future__ import annotations

import numpy as np

from tracss.core.normals import (
    estimate_normals_from_gradient,
    estimate_normals_from_hessian,
    estimate_normals_from_reference,
    make_plane_basis_from_normal,
    normals_at_coordinates,
    regularise_normal_field,
)


def test_estimate_normals_from_gradient_on_linear_ramp() -> None:
    grid = np.indices((7, 7, 7), dtype=float)
    image = grid[0]
    mask = np.ones_like(image, dtype=bool)

    result = estimate_normals_from_gradient(
        image,
        mask=mask,
        sigma_mm=0.0,
        min_gradient=1e-10,
    )

    assert result.method == "gradient"
    assert bool(result.valid[3, 3, 3])
    np.testing.assert_allclose(result.normals[3, 3, 3], [1.0, 0.0, 0.0])


def test_estimate_normals_from_gradient_flags_low_confidence_constant_image() -> None:
    image = np.ones((5, 5, 5), dtype=float)

    result = estimate_normals_from_gradient(
        image,
        sigma_mm=0.0,
        min_gradient=1e-8,
    )

    assert not bool(result.valid[2, 2, 2])
    assert bool(result.low_confidence[2, 2, 2])
    np.testing.assert_allclose(result.normals[2, 2, 2], [0.0, 0.0, 0.0])


def test_estimate_normals_from_hessian_detects_principal_curvature_axis() -> None:
    grid = np.indices((9, 9, 9), dtype=float)
    x = grid[0] - 4.0
    image = x**2

    result = estimate_normals_from_hessian(
        image,
        sigma_mm=1.0,
        eigenvector="largest_abs",
        min_curvature=1e-12,
    )

    assert result.method == "hessian_largest_abs"
    assert bool(result.valid[4, 4, 4])
    assert abs(result.normals[4, 4, 4, 0]) > 0.9


def test_estimate_normals_from_reference_uses_gradient_fallback() -> None:
    grid = np.indices((7, 7, 7), dtype=float)
    image = grid[0]

    result = estimate_normals_from_reference(
        image,
        sigma_mm=0.0,
        min_curvature=1e-6,
        min_gradient=1e-10,
    )

    assert result.method == "gradient"
    assert bool(result.valid[3, 3, 3])
    assert abs(result.normals[3, 3, 3, 0]) > 0.9


def test_normals_at_coordinates_extracts_vectors() -> None:
    normals = np.zeros((4, 4, 4, 3), dtype=float)
    normals[..., 2] = 1.0

    coords = np.array([[1, 1, 1], [2, 2, 2]])

    out = normals_at_coordinates(normals, coords)

    np.testing.assert_allclose(out, [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])


def test_regularise_normal_field_preserves_unit_length_and_mask() -> None:
    normals = np.zeros((5, 5, 5, 3), dtype=float)
    normals[..., 0] = 1.0
    normals[2, 2, 2] = [-1.0, 0.0, 0.0]

    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1:4, 1:4, 1:4] = True

    out = regularise_normal_field(
        normals,
        mask=mask,
        iterations=1,
        preserve_sign_against=normals,
    )

    assert out.shape == normals.shape
    assert np.linalg.norm(out[2, 2, 2]) > 0.9
    np.testing.assert_allclose(out[0, 0, 0], [0.0, 0.0, 0.0])


def test_make_plane_basis_from_normal_returns_orthonormal_vectors_for_field() -> None:
    normal = np.zeros((2, 3), dtype=float)
    normal[:, 2] = 1.0

    basis1, basis2 = make_plane_basis_from_normal(normal)

    np.testing.assert_allclose(np.sum(basis1 * normal, axis=-1), [0.0, 0.0])
    np.testing.assert_allclose(np.sum(basis2 * normal, axis=-1), [0.0, 0.0])
    np.testing.assert_allclose(np.linalg.norm(basis1, axis=-1), [1.0, 1.0])
    np.testing.assert_allclose(np.linalg.norm(basis2, axis=-1), [1.0, 1.0])
    np.testing.assert_allclose(np.sum(basis1 * basis2, axis=-1), [0.0, 0.0])
