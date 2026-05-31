"""Cross-sectional profile sampling for TraCSS."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import (
    BoolArray,
    FloatArray,
    as_coordinate_array,
    in_bounds,
    physical_offsets_to_voxel_offsets,
    sample_image,
    validate_3d_array,
    validate_3d_mask,
    validate_spacing,
)


@dataclass(frozen=True)
class ProfileSamples:
    """Sampled cross-sectional profiles at skeleton coordinates."""

    values: FloatArray
    valid: BoolArray
    offsets_mm: FloatArray
    skeleton_coordinates: NDArray[np.integer]
    normals: FloatArray
    sample_coordinates: FloatArray
    skeleton_index: NDArray[np.integer]

    @property
    def n_profiles(self) -> int:
        """Number of skeleton profiles."""

        return int(self.values.shape[0])

    @property
    def n_offsets(self) -> int:
        """Number of sampled offsets per profile."""

        return int(self.values.shape[1])


def sample_profiles(
    image: ArrayLike,
    skeleton_coordinates: ArrayLike,
    normals: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    mask: ArrayLike | None = None,
    order: int = 1,
    cval: float = np.nan,
    skeleton_index: ArrayLike | None = None,
) -> ProfileSamples:
    """Sample scalar image profiles along local normal axes.

    Parameters
    ----------
    image:
        3D scalar image.
    skeleton_coordinates:
        Integer or floating voxel-index coordinates with shape ``(n, 3)``.
    normals:
        Physical unit vectors with shape ``(n, 3)``.
    offsets_mm:
        Signed offsets in millimetres. Negative and positive signs represent
        opposite directions along the same local axis.
    spacing:
        Voxel spacing in millimetres.
    mask:
        Optional valid-data mask. Samples outside the mask are marked invalid.
    order:
        Interpolation order for the scalar image.
    cval:
        Constant value used outside the image bounds.
    skeleton_index:
        Optional persistent integer index for each skeleton coordinate.
    """

    arr = validate_3d_array(image, allow_nan=True)
    coords = as_coordinate_array(skeleton_coordinates, name="skeleton_coordinates")
    vec = as_coordinate_array(normals, name="normals")
    sp = validate_spacing(spacing)
    if coords.shape[0] != vec.shape[0]:
        raise ValueError("skeleton_coordinates and normals have different lengths.")

    offsets = np.asarray(offsets_mm, dtype=float)
    if offsets.ndim != 1:
        raise ValueError("offsets_mm must be one-dimensional.")

    if offsets.size == 0:
        raise ValueError("offsets_mm must contain at least one offset.")

    if not np.all(np.isfinite(offsets)):
        raise ValueError("offsets_mm contains non-finite values.")

    if np.any(np.diff(offsets) < 0):
        raise ValueError("offsets_mm must be sorted in ascending order.")

    if skeleton_index is None:
        skel_idx = np.arange(coords.shape[0], dtype=int)
    else:
        skel_idx = np.asarray(skeleton_index, dtype=int)
        if skel_idx.shape != (coords.shape[0],):
            raise ValueError("skeleton_index must have shape (n_profiles,).")

    voxel_offsets = physical_offsets_to_voxel_offsets(vec, offsets, spacing=sp)
    sample_coords = coords[:, None, :] + voxel_offsets
    valid = in_bounds(sample_coords, arr.shape)
    values = sample_image(arr, sample_coords, order=order, cval=cval)
    if mask is not None:
        valid_mask = validate_3d_mask(mask)
        if valid_mask.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")

        mask_values = sample_image(
            valid_mask.astype(float), sample_coords, order=0, cval=0.0
        )
        valid &= mask_values >= 0.5

    valid &= np.isfinite(values)
    values = np.where(valid, values, np.nan)
    return ProfileSamples(
        values=values,
        valid=valid,
        offsets_mm=offsets,
        skeleton_coordinates=np.rint(coords).astype(int),
        normals=vec.astype(float),
        sample_coordinates=sample_coords,
        skeleton_index=skel_idx,
    )


def sample_multiple_maps(
    images: dict[str, ArrayLike],
    skeleton_coordinates: ArrayLike,
    normals: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    masks: dict[str, ArrayLike] | ArrayLike | None = None,
    order: int = 1,
    cval: float = np.nan,
) -> dict[str, ProfileSamples]:
    """Sample profiles for multiple scalar maps using shared geometry."""

    if not images:
        raise ValueError("images dictionary is empty.")

    out: dict[str, ProfileSamples] = {}
    for name, image in images.items():
        if not isinstance(name, str) or not name:
            raise ValueError("image names must be non-empty strings.")

        if isinstance(masks, dict):
            mask = masks.get(name)
        else:
            mask = masks

        out[name] = sample_profiles(
            image,
            skeleton_coordinates,
            normals,
            offsets_mm,
            spacing=spacing,
            mask=mask,
            order=order,
            cval=cval,
        )

    return out


def profiles_to_long_dataframe(
    profiles: ProfileSamples,
    *,
    value_name: str = "value",
) -> pd.DataFrame:
    """Convert sampled profiles to a long-form DataFrame."""

    rows = []
    coords = profiles.skeleton_coordinates
    normals = profiles.normals
    for profile_row in range(profiles.n_profiles):
        for offset_col, offset in enumerate(profiles.offsets_mm):
            rows.append(
                {
                    "skeleton_index": int(profiles.skeleton_index[profile_row]),
                    "profile_row": int(profile_row),
                    "offset_index": int(offset_col),
                    "offset_mm": float(offset),
                    value_name: float(profiles.values[profile_row, offset_col])
                    if profiles.valid[profile_row, offset_col]
                    else np.nan,
                    "valid": bool(profiles.valid[profile_row, offset_col]),
                    "i": int(coords[profile_row, 0]),
                    "j": int(coords[profile_row, 1]),
                    "k": int(coords[profile_row, 2]),
                    "normal_i": float(normals[profile_row, 0]),
                    "normal_j": float(normals[profile_row, 1]),
                    "normal_k": float(normals[profile_row, 2]),
                }
            )

    return pd.DataFrame.from_records(rows)


def profile_valid_fraction(profiles: ProfileSamples) -> FloatArray:
    """Return valid-sample fraction for each profile."""

    return np.mean(profiles.valid, axis=1)


def require_profile_compatibility(
    profiles: ProfileSamples,
    *,
    require_symmetric_offsets: bool = True,
) -> None:
    """Validate profile object assumptions used by feature extraction."""

    if profiles.values.shape != profiles.valid.shape:
        raise ValueError("values and valid masks have different shapes.")

    if profiles.values.ndim != 2:
        raise ValueError("profile values must be two-dimensional.")

    if profiles.offsets_mm.shape != (profiles.values.shape[1],):
        raise ValueError("offset length does not match profile width.")

    if require_symmetric_offsets:
        offsets = profiles.offsets_mm
        if not np.any(np.isclose(offsets, 0.0)):
            raise ValueError("offsets must include zero.")

        if not np.allclose(offsets, -offsets[::-1]):
            raise ValueError("offsets must be symmetric around zero.")


def split_profile_sides(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> dict[str, tuple[FloatArray, BoolArray, FloatArray]]:
    """Split a single profile into left, centre, and right parts."""

    vals = np.asarray(values, dtype=float)
    valids = np.asarray(valid, dtype=bool)
    offsets = np.asarray(offsets_mm, dtype=float)
    if vals.ndim != 1 or valids.shape != vals.shape or offsets.shape != vals.shape:
        raise ValueError("values, valid and offsets must be matching 1D arrays.")

    return {
        "left": (vals[offsets < 0], valids[offsets < 0], offsets[offsets < 0]),
        "centre": (
            vals[np.isclose(offsets, 0.0)],
            valids[np.isclose(offsets, 0.0)],
            offsets[np.isclose(offsets, 0.0)],
        ),
        "right": (vals[offsets > 0], valids[offsets > 0], offsets[offsets > 0]),
    }


def interpolate_profile_at_zero(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> float:
    """Return the centre value, interpolating at zero if needed."""

    vals = np.asarray(values, dtype=float)
    valids = np.asarray(valid, dtype=bool) & np.isfinite(vals)
    offsets = np.asarray(offsets_mm, dtype=float)
    if vals.ndim != 1 or valids.shape != vals.shape or offsets.shape != vals.shape:
        raise ValueError("values, valid and offsets must be matching 1D arrays.")

    centre_mask = np.isclose(offsets, 0.0) & valids
    if np.any(centre_mask):
        return float(vals[np.where(centre_mask)[0][0]])

    if np.sum(valids) < 2:
        return np.nan

    order = np.argsort(offsets[valids])
    return float(np.interp(0.0, offsets[valids][order], vals[valids][order]))


def profile_derivative(
    values: ArrayLike,
    offsets_mm: ArrayLike,
    valid: ArrayLike | None = None,
) -> FloatArray:
    """Finite-difference derivative of a profile with respect to offset."""

    vals = np.asarray(values, dtype=float)
    offsets = np.asarray(offsets_mm, dtype=float)
    if vals.ndim != 1 or offsets.shape != vals.shape:
        raise ValueError("values and offsets_mm must be matching 1D arrays.")

    if np.any(np.diff(offsets) <= 0):
        raise ValueError("offsets_mm must be strictly increasing.")

    if valid is not None:
        valids = np.asarray(valid, dtype=bool)
        if valids.shape != vals.shape:
            raise ValueError("valid must match values shape.")
        vals = np.where(valids, vals, np.nan)

    deriv = np.full(vals.shape, np.nan, dtype=float)
    finite = np.isfinite(vals)
    if np.sum(finite) < 2:
        return deriv

    deriv[finite] = np.gradient(vals[finite], offsets[finite], edge_order=1)
    return deriv
