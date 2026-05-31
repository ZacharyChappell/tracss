"""Centreline-only benchmark comparators for TraCSS.

The centreline comparator asks what would be obtained by sampling only the
skeleton/centre point. It is the closest simple baseline to skeleton projection
without cross-sectional profiling.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from tracss.core.geometry import (
    as_coordinate_array,
    sample_image,
    validate_3d_array,
    validate_3d_mask,
)


def sample_centreline_values(
    image: ArrayLike,
    skeleton_coordinates: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    order: int = 1,
) -> pd.DataFrame:
    """Sample image values at skeleton coordinates."""

    arr = validate_3d_array(image, allow_nan=True)
    coords = as_coordinate_array(
        skeleton_coordinates,
        name="skeleton_coordinates",
    )

    values = sample_image(arr, coords, order=order, cval=np.nan)
    valid = np.isfinite(values)

    if mask is not None:
        m = validate_3d_mask(mask)
        if m.shape != arr.shape:
            raise ValueError("mask shape does not match image shape.")
        mask_values = sample_image(m.astype(float), coords, order=0, cval=0.0)
        valid &= mask_values >= 0.5

    return pd.DataFrame(
        {
            "skeleton_index": np.arange(coords.shape[0], dtype=int),
            "i": coords[:, 0],
            "j": coords[:, 1],
            "k": coords[:, 2],
            "centreline_value": np.where(valid, values, np.nan),
            "valid": valid,
        }
    )


def centreline_benchmark_for_maps(
    images: Mapping[str, ArrayLike],
    skeleton_coordinates: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    case: str | None = None,
    order: int = 1,
    method_name: str = "centreline_only",
) -> pd.DataFrame:
    """Compute centreline-only benchmark tables for multiple maps."""

    if not images:
        raise ValueError("images mapping is empty.")

    frames = []
    for map_name, image in images.items():
        table = sample_centreline_values(
            image,
            skeleton_coordinates,
            mask=mask,
            order=order,
        )
        table.insert(0, "method", method_name)
        table.insert(1, "case", case)
        table.insert(2, "map_name", map_name)
        table["benchmark_feature"] = "centreline_value"
        table["benchmark_estimate"] = table["centreline_value"]
        frames.append(table)

    return pd.concat(frames, axis=0, ignore_index=True)


def summarise_centreline_benchmark(
    centreline_table: pd.DataFrame,
    *,
    groupby: tuple[str, ...] = ("case", "map_name"),
) -> pd.DataFrame:
    """Summarise centreline-only values."""

    required = {"centreline_value", "valid"}
    missing = sorted(required.difference(centreline_table.columns))
    if missing:
        raise ValueError(f"centreline_table is missing columns: {missing}")

    present_groupby = [col for col in groupby if col in centreline_table.columns]
    if not present_groupby:
        present_groupby = ["method"] if "method" in centreline_table.columns else []

    work = centreline_table.copy()
    work["centreline_value"] = pd.to_numeric(
        work["centreline_value"],
        errors="coerce",
    )
    work["valid"] = work["valid"].astype(bool)

    grouped = (
        work.groupby(present_groupby, dropna=False) if present_groupby else [((), work)]
    )

    rows = []
    for key, sub in grouped:
        values = sub.loc[sub["valid"], "centreline_value"].dropna()
        row = _key_to_row(present_groupby, key)
        row.update(
            {
                "method": "centreline_only_summary",
                "n_points": int(len(sub)),
                "n_valid": int(values.size),
                "valid_fraction": float(values.size / len(sub)) if len(sub) else np.nan,
                "mean": float(values.mean()) if values.size else np.nan,
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "median": float(values.median()) if values.size else np.nan,
                "min": float(values.min()) if values.size else np.nan,
                "max": float(values.max()) if values.size else np.nan,
                "benchmark_feature": "centreline_mean",
                "benchmark_estimate": float(values.mean()) if values.size else np.nan,
            }
        )
        rows.append(row)

    return pd.DataFrame.from_records(rows)


def centreline_from_tracss_profiles(
    profile_table: pd.DataFrame,
    *,
    offset_column: str = "offset_mm",
    value_column: str = "value",
) -> pd.DataFrame:
    """Extract centreline-only values from a long-form TraCSS profile table."""

    required = {offset_column, value_column, "skeleton_index"}
    missing = sorted(required.difference(profile_table.columns))
    if missing:
        raise ValueError(f"profile_table is missing columns: {missing}")

    centre = profile_table.loc[np.isclose(profile_table[offset_column], 0.0)].copy()
    centre = centre.rename(columns={value_column: "centreline_value"})
    centre["benchmark_feature"] = "centreline_value"
    centre["benchmark_estimate"] = centre["centreline_value"]
    centre["method"] = "centreline_from_tracss_profiles"
    return centre


def _key_to_row(columns: list[str], key: object) -> dict[str, object]:
    if not columns:
        return {}
    if len(columns) == 1:
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        return {columns[0]: key}
    if not isinstance(key, tuple):
        key = (key,)
    return dict(zip(columns, key, strict=True))
