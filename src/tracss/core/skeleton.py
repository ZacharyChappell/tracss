"""Skeleton and ridge utilities for TraCSS.

TraCSS treats the skeleton as a compact tract-centred sampling support. This
module provides conservative, explicit skeletonisation/ridge tools rather than
attempting to reproduce any external package implementation.


1. define a white-matter/reference mask;
2. compute a ridge support either by morphological skeletonisation of the mask
   or non-maximum suppression of a reference scalar image;
3. attach QC metadata such as local neighbour count, endpoints, junctions, and
   distance-to-background.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from tracss.core.geometry import (
    BoolArray,
    FloatArray,
    as_coordinate_array,
    distance_to_background,
    gaussian_gradient,
    in_bounds,
    normalise_vectors,
    physical_offsets_to_voxel_offsets,
    sample_image,
    validate_3d_array,
    validate_3d_mask,
    validate_spacing,
)


@dataclass(frozen=True)
class SkeletonResult:
    """Skeleton/ridge result with QC metadata."""

    skeleton: BoolArray
    coordinates: NDArray[np.integer]
    ridge_values: FloatArray
    distance_to_background_mm: FloatArray
    neighbour_count: NDArray[np.integer]
    endpoints: BoolArray
    junctions: BoolArray

    @property
    def n_voxels(self) -> int:
        """Number of skeleton voxels."""
        return int(self.coordinates.shape[0])


def _full_26_connectivity_kernel() -> NDArray[np.integer]:
    kernel = np.ones((3, 3, 3), dtype=int)
    kernel[1, 1, 1] = 0
    return kernel


def skeleton_neighbour_count(skeleton: ArrayLike) -> NDArray[np.integer]:
    """Count 26-neighbour skeleton voxels around each voxel."""
    skel = validate_3d_mask(skeleton, name="skeleton")
    counts = ndimage.convolve(
        skel.astype(int),
        _full_26_connectivity_kernel(),
        mode="constant",
        cval=0,
    )
    return counts.astype(int)


def classify_skeleton_topology(
    skeleton: ArrayLike,
    *,
    endpoint_max_neighbours: int = 1,
    junction_min_neighbours: int = 4,
) -> tuple[NDArray[np.integer], BoolArray, BoolArray]:
    """Classify endpoints and junctions using 26-neighbour counts.

    This is a local topological diagnostic, not a full graph decomposition.
    It is intentionally conservative and should be used as a QC flag.
    """
    if endpoint_max_neighbours < 0:
        raise ValueError("endpoint_max_neighbours must be non-negative.")
    if junction_min_neighbours <= endpoint_max_neighbours:
        raise ValueError("junction_min_neighbours must exceed endpoint threshold.")

    skel = validate_3d_mask(skeleton, name="skeleton")
    counts = skeleton_neighbour_count(skel)
    endpoints = skel & (counts <= endpoint_max_neighbours)
    junctions = skel & (counts >= junction_min_neighbours)
    return counts, endpoints, junctions


def skeletonise_mask(mask: ArrayLike) -> BoolArray:
    """Skeletonise a binary 3D mask.

    Uses scikit-image's 3D skeletonisation when available. If unavailable,
    falls back to a distance-ridge approximation. The fallback is less
    topologically faithful but deterministic and useful for environments where
    ``skeletonize_3d`` is not present.
    """

    m = validate_3d_mask(mask)
    if not np.any(m):
        raise ValueError("mask contains no foreground voxels.")

    try:
        from skimage.morphology import skeletonize_3d
    except ImportError:
        dist = ndimage.distance_transform_edt(m)
        max_filtered = ndimage.maximum_filter(dist, size=3, mode="constant")
        return m & (dist > 0) & np.isclose(dist, max_filtered)

    return skeletonize_3d(m).astype(bool)


def non_maximum_suppression_along_vectors(
    image: ArrayLike,
    vectors: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    step_mm: float | None = None,
    mask: ArrayLike | None = None,
    threshold: float | None = None,
    strict: bool = False,
) -> BoolArray:
    """Find local maxima along a supplied physical vector field.

    Parameters
    ----------
    image:
        Scalar image from which ridge voxels are estimated.
    vectors:
        Vector field with shape ``image.shape + (3,)``. Vectors are interpreted
        as physical axes in millimetres, not voxel-index displacement.
    spacing:
        Voxel spacing in millimetres.
    step_mm:
        Physical sampling step on either side of the candidate voxel. Defaults
        to the minimum voxel spacing.
    mask:
        Optional candidate mask.
    threshold:
        Optional minimum image value required for skeleton inclusion.
    strict:
        If ``True``, requires centre value to be strictly greater than both
        sampled neighbours. If ``False``, equality is allowed, which is useful
        for plateau-like synthetic phantoms.
    """

    arr = validate_3d_array(image)
    sp = validate_spacing(spacing)
    vec = np.asarray(vectors, dtype=float)
    if vec.shape != arr.shape + (3,):
        raise ValueError("vectors must have shape image.shape + (3,).")

    if step_mm is None:
        step = min(sp)
    else:
        step = float(step_mm)
        if not np.isfinite(step) or step <= 0:
            raise ValueError("step_mm must be finite and positive.")

    candidate = np.ones(arr.shape, dtype=bool)
    if mask is not None:
        candidate &= validate_3d_mask(mask)
        if candidate.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")

    if threshold is not None:
        threshold = float(threshold)
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite.")
        candidate &= arr >= threshold

    unit = normalise_vectors(vec)
    valid_vec = np.linalg.norm(unit, axis=-1) > 0
    candidate &= valid_vec
    coords = np.argwhere(candidate)
    if coords.size == 0:
        return np.zeros(arr.shape, dtype=bool)

    local_vec = unit[tuple(coords.T)]
    delta = physical_offsets_to_voxel_offsets(
        local_vec,
        np.asarray([-step, step], dtype=float),
        spacing=sp,
    )
    sample_coords = coords[:, None, :].astype(float) + delta
    neighbours = sample_image(arr, sample_coords, order=1, cval=-np.inf)
    centre = arr[tuple(coords.T)]
    if strict:
        keep = (centre > neighbours[:, 0]) & (centre > neighbours[:, 1])
    else:
        keep = (centre >= neighbours[:, 0]) & (centre >= neighbours[:, 1])

    skeleton = np.zeros(arr.shape, dtype=bool)
    skeleton[tuple(coords[keep].T)] = True
    return skeleton


def skeleton_from_scalar_ridge(
    reference: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    mask: ArrayLike | None = None,
    threshold: float | None = None,
    vectors: ArrayLike | None = None,
    sigma_mm: float = 1.0,
    step_mm: float | None = None,
    strict: bool = False,
) -> SkeletonResult:
    """Create a ridge skeleton from a scalar reference image.

    If ``vectors`` are not supplied, the image gradient is used as the local
    suppression axis. For tube-like structures, Hessian-derived axes may be
    preferable and can be supplied from ``tracss.core.normals``.
    """

    arr = validate_3d_array(reference)
    sp = validate_spacing(spacing)
    if mask is not None:
        m = validate_3d_mask(mask)
        if m.shape != arr.shape:
            raise ValueError("mask shape does not match reference shape.")
    else:
        m = np.ones(arr.shape, dtype=bool)

    if vectors is None:
        grad = gaussian_gradient(arr, spacing=sp, sigma_mm=sigma_mm, mask=m)
        vectors = normalise_vectors(grad)

    skeleton = non_maximum_suppression_along_vectors(
        arr,
        vectors,
        spacing=sp,
        step_mm=step_mm,
        mask=m,
        threshold=threshold,
        strict=strict,
    )

    return describe_skeleton(skeleton, reference=arr, mask=m, spacing=sp)


def skeleton_from_mask(
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    reference: ArrayLike | None = None,
) -> SkeletonResult:
    """Create and describe a binary skeleton from a mask."""

    m = validate_3d_mask(mask)
    skel = skeletonise_mask(m)
    if reference is None:
        ref = distance_to_background(m, spacing=spacing)
    else:
        ref = validate_3d_array(reference)
        if ref.shape != m.shape:
            raise ValueError("reference shape does not match mask shape.")

    return describe_skeleton(skel, reference=ref, mask=m, spacing=spacing)


def describe_skeleton(
    skeleton: ArrayLike,
    *,
    reference: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> SkeletonResult:
    """Attach coordinates and QC fields to a skeleton mask."""

    skel = validate_3d_mask(skeleton, name="skeleton")
    sp = validate_spacing(spacing)
    if not np.any(skel):
        raise ValueError("skeleton contains no voxels.")

    if reference is None:
        ridge_values = skel.astype(float)
    else:
        ref = validate_3d_array(reference)
        if ref.shape != skel.shape:
            raise ValueError("reference shape does not match skeleton shape.")
        ridge_values = np.where(skel, ref, np.nan)

    if mask is None:
        mask_arr = skel
    else:
        mask_arr = validate_3d_mask(mask)
        if mask_arr.shape != skel.shape:
            raise ValueError("mask shape does not match skeleton shape.")

    dist = distance_to_background(mask_arr, spacing=sp)
    counts, endpoints, junctions = classify_skeleton_topology(skel)
    coords = np.argwhere(skel).astype(int)

    return SkeletonResult(
        skeleton=skel,
        coordinates=coords,
        ridge_values=ridge_values,
        distance_to_background_mm=dist,
        neighbour_count=counts,
        endpoints=endpoints,
        junctions=junctions,
    )


def coordinates_from_skeleton(skeleton: ArrayLike) -> NDArray[np.integer]:
    """Return integer coordinates of skeleton voxels."""

    skel = validate_3d_mask(skeleton, name="skeleton")
    return np.argwhere(skel).astype(int)


def prune_skeleton_by_distance(
    skeleton: ArrayLike,
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    min_distance_mm: float = 0.0,
) -> BoolArray:
    """Remove skeleton voxels too close to the mask boundary."""

    if min_distance_mm < 0 or not np.isfinite(min_distance_mm):
        raise ValueError("min_distance_mm must be finite and non-negative.")

    skel = validate_3d_mask(skeleton, name="skeleton")
    m = validate_3d_mask(mask)
    if skel.shape != m.shape:
        raise ValueError("skeleton and mask shapes do not match.")

    dist = distance_to_background(m, spacing=spacing)
    return skel & (dist >= min_distance_mm)


def nearest_skeleton_indices(
    coordinates: ArrayLike,
    skeleton_coordinates: ArrayLike,
) -> NDArray[np.integer]:
    """Return nearest skeleton-coordinate index for each coordinate.

    This is intended for small/medium arrays and tests. Large datasets should
    use a KD-tree wrapper in a higher-level module if needed.
    """

    coords = as_coordinate_array(coordinates)
    skel_coords = as_coordinate_array(skeleton_coordinates, name="skeleton_coordinates")
    if skel_coords.shape[0] == 0:
        raise ValueError("skeleton_coordinates is empty.")

    diff = coords[:, None, :] - skel_coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    return np.argmin(dist2, axis=1).astype(int)


def project_to_skeleton_support(
    image: ArrayLike,
    skeleton_coordinates: ArrayLike,
    *,
    fill_value: float = np.nan,
) -> FloatArray:
    """Create an image containing values only at skeleton coordinates."""

    arr = validate_3d_array(image, allow_nan=True)
    coords = np.asarray(skeleton_coordinates, dtype=int)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("skeleton_coordinates must have shape (n, 3).")
    if not np.all(in_bounds(coords, arr.shape)):
        raise ValueError("skeleton_coordinates contain out-of-bounds values.")

    out = np.full(arr.shape, fill_value, dtype=float)
    out[tuple(coords.T)] = arr[tuple(coords.T)]
    return out
