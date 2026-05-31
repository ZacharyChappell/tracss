# src/tracss/core/geometry.py
"""Geometry utilities for TraCSS.

This module contains low-level, dependency-light numerical geometry primitives
used by the TraCSS core. Coordinates are represented in NumPy voxel-index order:
``(i, j, k)`` corresponding to array axes ``0, 1, 2``.

Physical vectors are represented in millimetres along the same axis order.
For an image with voxel spacing ``(sx, sy, sz)``, stepping by ``d`` millimetres
along a physical unit vector ``u`` corresponds to voxel-index displacement
``d * u / spacing``.

The functions here deliberately avoid nibabel objects. Image I/O and header
handling belong in ``tracss.io``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ImageGrid:
    """Description of a 3D image grid.

    Parameters
    ----------
    shape:
        Three-dimensional array shape in voxel-index order.
    spacing:
        Positive voxel spacing in millimetres for each axis.
    affine:
        Optional 4x4 voxel-to-world affine. Core algorithms do not require it,
        but it is useful for coordinate conversion and provenance checks.
    """

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    affine: FloatArray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", validate_shape(self.shape))
        object.__setattr__(self, "spacing", validate_spacing(self.spacing))
        if self.affine is not None:
            affine = np.asarray(self.affine, dtype=float)
            if affine.shape != (4, 4):
                raise ValueError("affine must have shape (4, 4).")
            if not np.all(np.isfinite(affine)):
                raise ValueError("affine contains non-finite values.")
            object.__setattr__(self, "affine", affine)

    @property
    def ndim(self) -> int:
        """Number of image dimensions."""

        return 3

    @property
    def spacing_array(self) -> FloatArray:
        """Voxel spacing as a NumPy array."""

        return np.asarray(self.spacing, dtype=float)


def validate_shape(shape: Iterable[int]) -> tuple[int, int, int]:
    """Validate and normalise a 3D image shape."""

    shape_tuple = tuple(int(x) for x in shape)
    if len(shape_tuple) != 3:
        raise ValueError("shape must contain exactly three dimensions.")
    if any(x <= 0 for x in shape_tuple):
        raise ValueError("shape dimensions must be positive.")
    return shape_tuple


def validate_spacing(spacing: Iterable[float]) -> tuple[float, float, float]:
    """Validate and normalise voxel spacing in millimetres."""

    spacing_tuple = tuple(float(x) for x in spacing)
    if len(spacing_tuple) != 3:
        raise ValueError("spacing must contain exactly three values.")
    if any((not np.isfinite(x)) or x <= 0 for x in spacing_tuple):
        raise ValueError("spacing values must be finite and positive.")
    return spacing_tuple


def validate_3d_array(
    image: ArrayLike,
    *,
    name: str = "image",
    allow_nan: bool = False,
) -> FloatArray:
    """Return a validated 3D floating-point array."""

    arr = np.asarray(image, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array.")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def validate_3d_mask(mask: ArrayLike, *, name: str = "mask") -> BoolArray:
    """Return a validated 3D boolean mask."""

    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array.")
    return arr.astype(bool, copy=False)


def voxel_sizes_from_affine(affine: ArrayLike) -> tuple[float, float, float]:
    """Estimate voxel sizes from a 4x4 voxel-to-world affine.

    The returned values are the Euclidean norms of the first three affine
    columns and are therefore robust to rotations and shears in the affine
    representation.
    """

    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4).")
    sizes = np.linalg.norm(aff[:3, :3], axis=0)
    return validate_spacing(sizes)


def as_coordinate_array(
    coordinates: ArrayLike,
    *,
    name: str = "coordinates",
) -> FloatArray:
    """Validate an ``(n, 3)`` coordinate array."""

    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3).")
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"{name} contains non-finite values.")
    return coords


def voxel_to_world(
    coordinates: ArrayLike,
    affine: ArrayLike,
) -> FloatArray:
    """Convert voxel-index coordinates to world coordinates."""

    coords = as_coordinate_array(coordinates)
    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4).")

    hom = np.c_[coords, np.ones(coords.shape[0])]
    return hom @ aff.T[:, :3]


def world_to_voxel(
    coordinates: ArrayLike,
    affine: ArrayLike,
) -> FloatArray:
    """Convert world coordinates to floating voxel-index coordinates."""

    coords = as_coordinate_array(coordinates)
    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4).")

    inv = np.linalg.inv(aff)
    hom = np.c_[coords, np.ones(coords.shape[0])]
    return hom @ inv.T[:, :3]


def vector_norm(vectors: ArrayLike) -> FloatArray:
    """Compute Euclidean vector norms along the final axis."""

    arr = np.asarray(vectors, dtype=float)
    if arr.shape[-1] != 3:
        raise ValueError("vectors must have final dimension of length 3.")
    return np.linalg.norm(arr, axis=-1)


def normalise_vectors(
    vectors: ArrayLike,
    *,
    eps: float = 1e-12,
    invalid_value: float = 0.0,
) -> FloatArray:
    """Normalise 3D vectors along the final axis.

    Vectors with norm less than or equal to ``eps`` are set to
    ``invalid_value`` in every component.
    """

    arr = np.asarray(vectors, dtype=float)
    if arr.shape[-1] != 3:
        raise ValueError("vectors must have final dimension of length 3.")
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be finite and positive.")

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = np.full_like(arr, fill_value=invalid_value, dtype=float)
    valid = norms[..., 0] > eps
    out[valid] = arr[valid] / norms[valid]
    return out


def canonicalise_vector_sign(vectors: ArrayLike) -> FloatArray:
    """Orient vectors with a deterministic sign convention.

    Direction fields have sign ambiguity: ``v`` and ``-v`` describe the same
    axis. This function flips each vector so that the first component whose
    absolute value is maximal is positive. The convention is arbitrary but
    deterministic, which matters for reproducible sampling and tests.
    """

    arr = np.asarray(vectors, dtype=float).copy()
    if arr.shape[-1] != 3:
        raise ValueError("vectors must have final dimension of length 3.")

    flat = arr.reshape(-1, 3)
    max_axis = np.argmax(np.abs(flat), axis=1)
    signs = np.ones(flat.shape[0], dtype=float)
    rows = np.arange(flat.shape[0])
    signs[flat[rows, max_axis] < 0] = -1.0
    flat *= signs[:, None]
    return flat.reshape(arr.shape)


def align_vector_signs(
    vectors: ArrayLike,
    reference: ArrayLike,
) -> FloatArray:
    """Flip vectors so that they align with a reference direction field."""

    vec = np.asarray(vectors, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if vec.shape != ref.shape or vec.shape[-1] != 3:
        raise ValueError("vectors and reference must have matching (..., 3) shape.")

    out = vec.copy()
    dot = np.sum(out * ref, axis=-1)
    out[dot < 0] *= -1.0
    return out


def gaussian_gradient(
    image: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    sigma_mm: float = 0.0,
    mask: ArrayLike | None = None,
) -> FloatArray:
    """Compute the spatial gradient of a 3D image in physical units.

    Parameters
    ----------
    image:
        Input 3D scalar image.
    spacing:
        Voxel spacing in millimetres.
    sigma_mm:
        Optional Gaussian smoothing scale in millimetres before taking the
        gradient. A value of zero disables smoothing.
    mask:
        Optional mask. Gradients outside the mask are zeroed.
    """

    arr = validate_3d_array(image)
    sp = validate_spacing(spacing)

    if sigma_mm < 0 or not np.isfinite(sigma_mm):
        raise ValueError("sigma_mm must be finite and non-negative.")

    work = arr
    if sigma_mm > 0:
        sigma_vox = tuple(sigma_mm / s for s in sp)
        work = ndimage.gaussian_filter(arr, sigma=sigma_vox, mode="nearest")

    grads = np.gradient(work, *sp, edge_order=2)
    grad = np.stack(grads, axis=-1)

    if mask is not None:
        m = validate_3d_mask(mask)
        if m.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")
        grad = np.where(m[..., None], grad, 0.0)

    return grad


def hessian_matrix(
    image: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    sigma_mm: float = 1.0,
    mask: ArrayLike | None = None,
) -> FloatArray:
    """Compute a smoothed 3D Hessian matrix field.

    The Hessian is returned with shape ``image.shape + (3, 3)`` in physical
    units. Smoothing is strongly recommended before second derivatives; this
    function therefore defaults to ``sigma_mm=1``.
    """

    arr = validate_3d_array(image)
    sp = np.asarray(validate_spacing(spacing), dtype=float)

    if sigma_mm <= 0 or not np.isfinite(sigma_mm):
        raise ValueError("sigma_mm must be finite and positive.")

    sigma_vox = tuple(sigma_mm / s for s in sp)
    hess = np.zeros(arr.shape + (3, 3), dtype=float)

    for a in range(3):
        for b in range(a, 3):
            order = [0, 0, 0]
            order[a] += 1
            order[b] += 1
            deriv = ndimage.gaussian_filter(
                arr,
                sigma=sigma_vox,
                order=tuple(order),
                mode="nearest",
            )
            deriv /= sp[a] * sp[b]
            hess[..., a, b] = deriv
            hess[..., b, a] = deriv

    if mask is not None:
        m = validate_3d_mask(mask)
        if m.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")
        hess = np.where(m[..., None, None], hess, 0.0)

    return hess


def hessian_eigh(
    hessian: ArrayLike,
    *,
    sort_by_abs: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Eigen-decompose a Hessian field.

    Returns
    -------
    eigenvalues:
        Array with shape ``image.shape + (3,)``.
    eigenvectors:
        Array with shape ``image.shape + (3, 3)``. The final axis indexes the
        vector components. ``eigenvectors[..., i, :]`` corresponds to
        ``eigenvalues[..., i]``.
    """

    hess = np.asarray(hessian, dtype=float)
    if hess.ndim < 2 or hess.shape[-2:] != (3, 3):
        raise ValueError("hessian must have shape (..., 3, 3).")
    if not np.all(np.isfinite(hess)):
        raise ValueError("hessian contains non-finite values.")

    values, vectors_col = np.linalg.eigh(hess)
    vectors = np.swapaxes(vectors_col, -1, -2)

    if not sort_by_abs:
        return values, vectors

    order = np.argsort(np.abs(values), axis=-1)
    values_sorted = np.take_along_axis(values, order, axis=-1)
    vectors_sorted = np.take_along_axis(
        vectors,
        order[..., None],
        axis=-2,
    )
    return values_sorted, vectors_sorted


def make_offsets_mm(
    radius_mm: float,
    step_mm: float,
    *,
    include_zero: bool = True,
) -> FloatArray:
    """Create symmetric signed sampling offsets in millimetres."""

    radius = float(radius_mm)
    step = float(step_mm)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius_mm must be finite and non-negative.")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step_mm must be finite and positive.")

    n_steps = int(np.floor(radius / step))
    offsets = np.arange(-n_steps, n_steps + 1, dtype=float) * step

    if include_zero and not np.any(np.isclose(offsets, 0.0)):
        offsets = np.sort(np.r_[offsets, 0.0])
    if not include_zero:
        offsets = offsets[~np.isclose(offsets, 0.0)]

    return offsets


def physical_offsets_to_voxel_offsets(
    unit_vectors: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """Convert physical vector offsets to voxel-index displacements.

    Parameters
    ----------
    unit_vectors:
        ``(n, 3)`` physical unit vectors.
    offsets_mm:
        ``(m,)`` signed physical offsets.
    spacing:
        Voxel spacing in millimetres.

    Returns
    -------
    voxel_offsets:
        Array with shape ``(n, m, 3)``.
    """

    vec = as_coordinate_array(unit_vectors, name="unit_vectors")
    offsets = np.asarray(offsets_mm, dtype=float)
    if offsets.ndim != 1:
        raise ValueError("offsets_mm must be one-dimensional.")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("offsets_mm contains non-finite values.")

    sp = np.asarray(validate_spacing(spacing), dtype=float)
    return vec[:, None, :] * offsets[None, :, None] / sp[None, None, :]


def in_bounds(
    coordinates: ArrayLike,
    shape: Iterable[int],
    *,
    margin: float = 0.0,
) -> BoolArray:
    """Return whether coordinates are inside an array shape."""

    coords = np.asarray(coordinates, dtype=float)
    if coords.shape[-1] != 3:
        raise ValueError("coordinates must have final dimension of length 3.")
    shp = np.asarray(validate_shape(shape), dtype=float)
    return np.all((coords >= margin) & (coords <= (shp - 1 - margin)), axis=-1)


def sample_image(
    image: ArrayLike,
    coordinates: ArrayLike,
    *,
    order: int = 1,
    mode: str = "constant",
    cval: float = np.nan,
) -> FloatArray:
    """Sample a 3D image at floating voxel-index coordinates.

    Parameters
    ----------
    order:
        Interpolation order passed to ``scipy.ndimage.map_coordinates``.
        ``0`` is nearest-neighbour; ``1`` is trilinear.
    """

    arr = validate_3d_array(image, allow_nan=True)
    coords = np.asarray(coordinates, dtype=float)
    if coords.shape[-1] != 3:
        raise ValueError("coordinates must have final dimension of length 3.")
    if order < 0 or order > 5:
        raise ValueError("order must be between 0 and 5.")

    flat = coords.reshape(-1, 3)
    values = ndimage.map_coordinates(
        arr,
        flat.T,
        order=order,
        mode=mode,
        cval=float(cval),
        prefilter=order > 1,
    )
    return values.reshape(coords.shape[:-1])


def distance_to_background(
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """Euclidean distance from each in-mask voxel to nearest background."""

    m = validate_3d_mask(mask)
    sp = validate_spacing(spacing)
    return ndimage.distance_transform_edt(m, sampling=sp)


def distance_to_foreground(
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """Euclidean distance from each background voxel to nearest foreground."""

    m = validate_3d_mask(mask)
    sp = validate_spacing(spacing)
    return ndimage.distance_transform_edt(~m, sampling=sp)
