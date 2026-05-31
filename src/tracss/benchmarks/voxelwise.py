"""Voxelwise benchmark comparators for TraCSS.

These functions provide simple voxelwise baselines: masked image summaries,
Gaussian-smoothed summaries, and vectorised voxel matrices. They are not a full
replacement for randomise/PALM/SPM/FSL workflows, but they provide transparent
baselines for synthetic validation and small demonstrations.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, stats

from tracss.core.geometry import validate_3d_array, validate_3d_mask, validate_spacing

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


def smooth_image_mm(
    image: ArrayLike,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sigma_mm: float = 0.0,
    mask: ArrayLike | None = None,
) -> FloatArray:
    """Gaussian-smooth an image in physical units."""

    arr = validate_3d_array(image, allow_nan=True)
    sp = validate_spacing(spacing)

    if not np.isfinite(sigma_mm) or sigma_mm < 0:
        raise ValueError("sigma_mm must be finite and non-negative.")

    work = arr.copy()
    if mask is not None:
        m = validate_3d_mask(mask)
        if m.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")
        work = np.where(m, work, 0.0)

    if sigma_mm == 0:
        return work

    sigma_vox = tuple(sigma_mm / s for s in sp)
    return ndimage.gaussian_filter(work, sigma=sigma_vox, mode="nearest")


def vectorise_masked_image(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    require_finite: bool = False,
) -> FloatArray:
    """Return vectorised image values inside a mask."""

    arr = validate_3d_array(image, allow_nan=True)
    m = validate_3d_mask(mask)
    if arr.shape != m.shape:
        raise ValueError("image and mask shapes do not match.")

    values = arr[m]
    if require_finite:
        values = values[np.isfinite(values)]
    return values.astype(float)


def voxelwise_summary(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    smoothing_sigma_mm: float = 0.0,
    case: str | None = None,
    map_name: str | None = None,
    method_name: str = "voxelwise_summary",
) -> dict[str, float | int | str | None]:
    """Summarise voxelwise values inside a mask."""

    smoothed = smooth_image_mm(
        image,
        spacing=spacing,
        sigma_mm=smoothing_sigma_mm,
        mask=mask,
    )
    values = vectorise_masked_image(smoothed, mask, require_finite=True)

    if values.size == 0:
        raise ValueError("mask contains no finite voxels.")

    return {
        "method": method_name,
        "case": case,
        "map_name": map_name,
        "smoothing_sigma_mm": float(smoothing_sigma_mm),
        "n_voxels": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "benchmark_feature": "voxelwise_masked_mean",
        "benchmark_estimate": float(np.mean(values)),
    }


def voxelwise_benchmark_for_maps(
    images: Mapping[str, ArrayLike],
    mask: ArrayLike,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    smoothing_sigma_mm: float = 0.0,
    case: str | None = None,
    method_name: str = "voxelwise_summary",
) -> pd.DataFrame:
    """Compute voxelwise summaries for multiple maps."""

    if not images:
        raise ValueError("images mapping is empty.")

    rows = [
        voxelwise_summary(
            image,
            mask,
            spacing=spacing,
            smoothing_sigma_mm=smoothing_sigma_mm,
            case=case,
            map_name=map_name,
            method_name=method_name,
        )
        for map_name, image in images.items()
    ]
    return pd.DataFrame.from_records(rows)


def voxelwise_one_sample_test(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    null_value: float = 0.0,
    smoothing_sigma_mm: float = 0.0,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, float | int | str]:
    """Simple one-sample voxelwise baseline test over masked voxels.

    This intentionally ignores spatial autocorrelation and is therefore a
    descriptive comparator only. Use randomise/PALM/FSL workflows for formal
    voxelwise inference.
    """

    values = vectorise_masked_image(
        smooth_image_mm(
            image,
            spacing=spacing,
            sigma_mm=smoothing_sigma_mm,
            mask=mask,
        ),
        mask,
        require_finite=True,
    )
    if values.size < 2:
        raise ValueError("At least two finite voxels are required.")

    t_stat, p_value = stats.ttest_1samp(values, popmean=float(null_value))
    return {
        "method": "voxelwise_masked_one_sample_t",
        "n_voxels": int(values.size),
        "null_value": float(null_value),
        "mean": float(np.mean(values)),
        "t": float(t_stat),
        "p": float(p_value),
        "smoothing_sigma_mm": float(smoothing_sigma_mm),
    }


def voxelwise_matrix_for_subjects(
    images: Mapping[str, ArrayLike],
    mask: ArrayLike,
    *,
    require_finite: bool = False,
) -> tuple[pd.DataFrame, NDArray[np.integer]]:
    """Vectorise subject images into a subject-by-voxel matrix.

    Parameters
    ----------
    images:
        Mapping from subject IDs to aligned 3D images.
    mask:
        Common analysis mask.

    Returns
    -------
    matrix:
        DataFrame with one row per subject and one column per masked voxel.
    coordinates:
        Integer voxel coordinates corresponding to matrix columns.
    """

    if not images:
        raise ValueError("images mapping is empty.")

    m = validate_3d_mask(mask)
    coords = np.argwhere(m).astype(int)

    rows = {}
    for subject_id, image in images.items():
        arr = validate_3d_array(image, allow_nan=True)
        if arr.shape != m.shape:
            raise ValueError(f"Image for subject {subject_id!r} has mismatched shape.")
        values = arr[m].astype(float)
        if require_finite and not np.all(np.isfinite(values)):
            raise ValueError(
                f"Image for subject {subject_id!r} contains non-finite values."
            )
        rows[str(subject_id)] = values

    matrix = pd.DataFrame.from_dict(rows, orient="index")
    matrix.index.name = "subject_id"
    matrix.columns = [f"voxel_{idx}" for idx in range(matrix.shape[1])]
    return matrix.reset_index(), coords
