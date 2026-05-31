"""Mask utilities for TraCSS quality control."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from tracss.core.geometry import (
    distance_to_background,
    validate_3d_array,
    validate_3d_mask,
    validate_shape,
)

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.floating]
MaskCombineMode = Literal["and", "or"]


@dataclass(frozen=True)
class MaskSummary:
    """Compact summary of a binary mask."""

    name: str
    shape: tuple[int, int, int]
    n_voxels: int
    n_true: int
    fraction_true: float

    @property
    def is_empty(self) -> bool:
        """Return whether the mask has no true voxels."""

        return self.n_true == 0

    @property
    def is_full(self) -> bool:
        """Return whether the mask is true everywhere."""

        return self.n_true == self.n_voxels


def summarise_mask(mask: ArrayLike, *, name: str = "mask") -> MaskSummary:
    """Summarise a 3D boolean mask."""

    m = validate_3d_mask(mask, name=name)
    n_voxels = int(m.size)
    n_true = int(np.sum(m))
    return MaskSummary(
        name=name,
        shape=tuple(int(x) for x in m.shape),
        n_voxels=n_voxels,
        n_true=n_true,
        fraction_true=float(n_true / n_voxels),
    )


def require_non_empty_mask(mask: ArrayLike, *, name: str = "mask") -> BoolArray:
    """Validate a 3D mask and reject empty masks."""

    m = validate_3d_mask(mask, name=name)
    if not np.any(m):
        raise ValueError(f"{name} contains no true voxels.")
    return m


def require_matching_shape(
    arrays: Mapping[str, ArrayLike] | Iterable[ArrayLike],
) -> tuple[int, int, int]:
    """Validate that all supplied 3D arrays share the same shape."""

    if isinstance(arrays, Mapping):
        items = list(arrays.items())
    else:
        items = [(f"array_{idx}", value) for idx, value in enumerate(arrays)]

    if not items:
        raise ValueError("No arrays were supplied.")

    shapes = []
    for name, value in items:
        arr = np.asarray(value)
        if arr.ndim < 3:
            raise ValueError(f"{name} must have at least three dimensions.")
        shapes.append(tuple(int(x) for x in arr.shape[:3]))

    reference = shapes[0]
    mismatched = [
        (name, shape)
        for (name, _), shape in zip(items, shapes, strict=True)
        if shape != reference
    ]
    if mismatched:
        details = ", ".join(f"{name}: {shape}" for name, shape in mismatched)
        raise ValueError(f"Array shape mismatch relative to {reference}: {details}")
    return validate_shape(reference)


def finite_data_mask(
    images: Mapping[str, ArrayLike] | Iterable[ArrayLike],
    *,
    base_mask: ArrayLike | None = None,
) -> BoolArray:
    """Return voxels finite across all supplied images."""

    if isinstance(images, Mapping):
        items = list(images.items())
    else:
        items = [(f"image_{idx}", value) for idx, value in enumerate(images)]

    if not items:
        raise ValueError("At least one image is required.")

    shape = require_matching_shape(dict(items))
    mask = np.ones(shape, dtype=bool)

    if base_mask is not None:
        base = validate_3d_mask(base_mask, name="base_mask")
        if base.shape != shape:
            raise ValueError("base_mask shape does not match image shape.")
        mask &= base

    for name, image in items:
        arr = validate_3d_array(image, name=name, allow_nan=True)
        mask &= np.isfinite(arr)

    return mask


def threshold_mask(
    image: ArrayLike,
    *,
    threshold: float,
    mode: Literal["ge", "gt", "le", "lt"] = "ge",
    base_mask: ArrayLike | None = None,
) -> BoolArray:
    """Create a binary mask by thresholding a scalar image."""

    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    arr = validate_3d_array(image, allow_nan=True)

    if mode == "ge":
        mask = arr >= threshold
    elif mode == "gt":
        mask = arr > threshold
    elif mode == "le":
        mask = arr <= threshold
    elif mode == "lt":
        mask = arr < threshold
    else:
        raise ValueError("mode must be one of 'ge', 'gt', 'le', or 'lt'.")

    mask &= np.isfinite(arr)

    if base_mask is not None:
        base = validate_3d_mask(base_mask, name="base_mask")
        if base.shape != arr.shape:
            raise ValueError("base_mask shape does not match image shape.")
        mask &= base

    return mask


def combine_masks(
    masks: Mapping[str, ArrayLike] | Iterable[ArrayLike],
    *,
    mode: MaskCombineMode = "and",
    allow_empty: bool = False,
) -> BoolArray:
    """Combine multiple masks using logical AND or OR."""

    if isinstance(masks, Mapping):
        items = list(masks.items())
    else:
        items = [(f"mask_{idx}", value) for idx, value in enumerate(masks)]

    if not items:
        raise ValueError("At least one mask is required.")
    if mode not in {"and", "or"}:
        raise ValueError("mode must be 'and' or 'or'.")

    shape = require_matching_shape(dict(items))
    out = np.ones(shape, dtype=bool) if mode == "and" else np.zeros(shape, dtype=bool)

    for name, mask in items:
        m = validate_3d_mask(mask, name=name)
        out = out & m if mode == "and" else out | m

    if not allow_empty and not np.any(out):
        raise ValueError("Combined mask contains no true voxels.")

    return out


def erode_mask(
    mask: ArrayLike,
    *,
    iterations: int = 1,
    connectivity: int = 1,
) -> BoolArray:
    """Binary erosion with explicit connectivity."""

    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    m = validate_3d_mask(mask)
    structure = _connectivity_structure(connectivity)
    return ndimage.binary_erosion(
        m,
        structure=structure,
        iterations=iterations,
        border_value=0,
    )


def dilate_mask(
    mask: ArrayLike,
    *,
    iterations: int = 1,
    connectivity: int = 1,
) -> BoolArray:
    """Binary dilation with explicit connectivity."""

    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    m = validate_3d_mask(mask)
    structure = _connectivity_structure(connectivity)
    return ndimage.binary_dilation(
        m,
        structure=structure,
        iterations=iterations,
        border_value=0,
    )


def boundary_distance_mask(
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    min_distance_mm: float = 1.0,
) -> BoolArray:
    """Return in-mask voxels at least a distance from the background."""

    if not np.isfinite(min_distance_mm) or min_distance_mm < 0:
        raise ValueError("min_distance_mm must be finite and non-negative.")
    m = validate_3d_mask(mask)
    dist = distance_to_background(m, spacing=spacing)
    return m & (dist >= min_distance_mm)


def boundary_band_mask(
    mask: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    width_mm: float = 1.0,
) -> BoolArray:
    """Return in-mask voxels within a specified distance of the boundary."""

    if not np.isfinite(width_mm) or width_mm < 0:
        raise ValueError("width_mm must be finite and non-negative.")
    m = validate_3d_mask(mask)
    dist = distance_to_background(m, spacing=spacing)
    return m & (dist <= width_mm)


def skeleton_coordinates_to_mask(
    coordinates: ArrayLike,
    shape: Iterable[int],
) -> BoolArray:
    """Convert skeleton coordinates into a 3D boolean mask."""

    shp = validate_shape(shape)
    coords = np.asarray(coordinates, dtype=int)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coordinates must have shape (n, 3).")
    if coords.shape[0] == 0:
        raise ValueError("coordinates is empty.")
    if np.any(coords < 0) or np.any(coords >= np.asarray(shp)):
        raise ValueError("coordinates contain out-of-bounds indices.")

    out = np.zeros(shp, dtype=bool)
    out[tuple(coords.T)] = True
    return out


def _connectivity_structure(connectivity: int) -> BoolArray:
    if connectivity not in {1, 2, 3}:
        raise ValueError("connectivity must be 1, 2, or 3.")
    return ndimage.generate_binary_structure(rank=3, connectivity=connectivity)
