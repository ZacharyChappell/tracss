"""Failure-mode detection for TraCSS QC."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import distance_to_background, validate_3d_mask, vector_norm
from tracss.core.skeleton import classify_skeleton_topology
from tracss.qc.masks import skeleton_coordinates_to_mask

BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class QCThresholds:
    """Thresholds used by TraCSS QC routines."""

    min_valid_fraction: float = 0.80
    min_profile_width_mm: float = 0.0
    min_boundary_distance_mm: float = 1.0
    min_normal_norm: float = 0.50
    max_unit_normal_deviation: float = 0.25
    warn_endpoint_fraction: float = 0.10
    warn_junction_fraction: float = 0.05
    warn_feature_failure_fraction: float = 0.10

    def __post_init__(self) -> None:
        _validate_fraction(self.min_valid_fraction, "min_valid_fraction")
        _validate_fraction(self.warn_endpoint_fraction, "warn_endpoint_fraction")
        _validate_fraction(self.warn_junction_fraction, "warn_junction_fraction")
        _validate_fraction(
            self.warn_feature_failure_fraction,
            "warn_feature_failure_fraction",
        )
        if self.min_profile_width_mm < 0 or not np.isfinite(self.min_profile_width_mm):
            raise ValueError("min_profile_width_mm must be finite and non-negative.")
        if self.min_boundary_distance_mm < 0 or not np.isfinite(
            self.min_boundary_distance_mm
        ):
            raise ValueError(
                "min_boundary_distance_mm must be finite and non-negative."
            )
        if self.min_normal_norm < 0 or not np.isfinite(self.min_normal_norm):
            raise ValueError("min_normal_norm must be finite and non-negative.")
        if self.max_unit_normal_deviation < 0 or not np.isfinite(
            self.max_unit_normal_deviation
        ):
            raise ValueError(
                "max_unit_normal_deviation must be finite and non-negative."
            )


@dataclass(frozen=True)
class QCFlagMaps:
    """Voxelwise skeleton QC flags."""

    skeleton: BoolArray
    endpoint: BoolArray
    junction: BoolArray
    boundary_proximity: BoolArray
    invalid_normal: BoolArray
    any_failure: BoolArray

    def as_dict(self) -> dict[str, BoolArray]:
        """Return flags as a dictionary."""

        return {
            "skeleton": self.skeleton,
            "endpoint": self.endpoint,
            "junction": self.junction,
            "boundary_proximity": self.boundary_proximity,
            "invalid_normal": self.invalid_normal,
            "any_failure": self.any_failure,
        }


def make_skeleton_qc_flags(
    skeleton: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    normals: ArrayLike | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    thresholds: QCThresholds | None = None,
) -> QCFlagMaps:
    """Create voxelwise QC flags on a skeleton support."""

    cfg = QCThresholds() if thresholds is None else thresholds
    skel = validate_3d_mask(skeleton, name="skeleton")

    _, endpoints, junctions = classify_skeleton_topology(skel)

    if mask is None:
        boundary = np.zeros_like(skel, dtype=bool)
    else:
        m = validate_3d_mask(mask)
        if m.shape != skel.shape:
            raise ValueError("mask shape does not match skeleton shape.")
        distance = distance_to_background(m, spacing=spacing)
        boundary = skel & (distance < cfg.min_boundary_distance_mm)

    if normals is None:
        invalid_normal = np.zeros_like(skel, dtype=bool)
    else:
        invalid_normal = flag_invalid_normals(
            normals,
            skeleton=skel,
            min_normal_norm=cfg.min_normal_norm,
            max_unit_deviation=cfg.max_unit_normal_deviation,
        )

    any_failure = skel & (endpoints | junctions | boundary | invalid_normal)

    return QCFlagMaps(
        skeleton=skel,
        endpoint=endpoints,
        junction=junctions,
        boundary_proximity=boundary,
        invalid_normal=invalid_normal,
        any_failure=any_failure,
    )


def make_skeleton_qc_flags_from_coordinates(
    coordinates: ArrayLike,
    *,
    shape: tuple[int, int, int],
    mask: ArrayLike | None = None,
    normals: ArrayLike | None = None,
    thresholds: QCThresholds | None = None,
) -> QCFlagMaps:
    """Create skeleton QC flags from coordinate rows."""

    skeleton = skeleton_coordinates_to_mask(coordinates, shape)
    return make_skeleton_qc_flags(
        skeleton,
        mask=mask,
        normals=normals,
        thresholds=thresholds,
    )


def flag_invalid_normals(
    normals: ArrayLike,
    *,
    skeleton: ArrayLike | None = None,
    min_normal_norm: float = 0.50,
    max_unit_deviation: float = 0.25,
) -> BoolArray:
    """Flag non-finite, zero, or non-unit normal vectors."""

    if min_normal_norm < 0 or not np.isfinite(min_normal_norm):
        raise ValueError("min_normal_norm must be finite and non-negative.")
    if max_unit_deviation < 0 or not np.isfinite(max_unit_deviation):
        raise ValueError("max_unit_deviation must be finite and non-negative.")

    arr = np.asarray(normals, dtype=float)
    if arr.shape[-1] != 3:
        raise ValueError("normals must have final dimension length 3.")

    norms = vector_norm(arr)
    finite = np.all(np.isfinite(arr), axis=-1)
    invalid = (~finite) | (norms < min_normal_norm)
    invalid |= np.abs(norms - 1.0) > max_unit_deviation

    if skeleton is not None:
        skel = validate_3d_mask(skeleton, name="skeleton")
        if invalid.shape != skel.shape:
            raise ValueError("skeleton shape does not match normal field shape.")
        invalid &= skel

    return invalid.astype(bool)


def add_feature_qc_flags(
    feature_table: pd.DataFrame,
    *,
    thresholds: QCThresholds | None = None,
) -> pd.DataFrame:
    """Return a copy of a feature table with explicit QC failure columns."""

    if not isinstance(feature_table, pd.DataFrame):
        raise TypeError("feature_table must be a pandas DataFrame.")

    cfg = QCThresholds() if thresholds is None else thresholds
    out = feature_table.copy()

    out["qc_low_valid_fraction"] = (
        _numeric_column(
            out,
            "valid_fraction",
            default=0.0,
        )
        < cfg.min_valid_fraction
    )

    if "qc_pass" in out.columns:
        out["qc_failed_feature_extraction"] = ~out["qc_pass"].astype(bool)
    else:
        out["qc_failed_feature_extraction"] = False

    required_core = [
        "centre_value",
        "left_edge_value",
        "right_edge_value",
        "profile_width_mm",
        "signed_gradient",
        "absolute_gradient",
        "asymmetry",
    ]
    out["qc_nonfinite_core_feature"] = False
    for column in required_core:
        if column not in out.columns:
            out["qc_nonfinite_core_feature"] = True
        else:
            out["qc_nonfinite_core_feature"] |= ~np.isfinite(
                pd.to_numeric(out[column], errors="coerce")
            )

    out["qc_invalid_profile_width"] = (
        _numeric_column(
            out,
            "profile_width_mm",
            default=np.nan,
        )
        <= cfg.min_profile_width_mm
    )

    edge_columns = ["left_edge_value", "right_edge_value"]
    out["qc_missing_edge"] = False
    for column in edge_columns:
        if column not in out.columns:
            out["qc_missing_edge"] = True
        else:
            out["qc_missing_edge"] |= ~np.isfinite(
                pd.to_numeric(out[column], errors="coerce")
            )

    flag_cols = [
        "qc_low_valid_fraction",
        "qc_failed_feature_extraction",
        "qc_nonfinite_core_feature",
        "qc_invalid_profile_width",
        "qc_missing_edge",
    ]
    out["qc_any_failure"] = out[flag_cols].any(axis=1)

    return out


def add_profile_qc_flags(
    profile_table: pd.DataFrame,
    *,
    thresholds: QCThresholds | None = None,
    group_columns: tuple[str, ...] = ("subject_id", "map_name", "skeleton_index"),
) -> pd.DataFrame:
    """Summarise long-form profile samples into per-profile QC rows."""

    if not isinstance(profile_table, pd.DataFrame):
        raise TypeError("profile_table must be a pandas DataFrame.")
    if "valid" not in profile_table.columns:
        raise ValueError("profile_table must contain a 'valid' column.")

    cfg = QCThresholds() if thresholds is None else thresholds
    present_group_cols = [col for col in group_columns if col in profile_table.columns]
    if "skeleton_index" not in present_group_cols:
        raise ValueError("profile_table must contain 'skeleton_index'.")

    work = profile_table.copy()
    work["valid"] = work["valid"].astype(bool)
    if "value" in work.columns:
        work["finite_value"] = np.isfinite(pd.to_numeric(work["value"]))
    else:
        work["finite_value"] = work["valid"]

    summary = (
        work.groupby(present_group_cols, dropna=False)
        .agg(
            n_samples=("valid", "size"),
            n_valid=("valid", "sum"),
            n_finite=("finite_value", "sum"),
        )
        .reset_index()
    )
    summary["valid_fraction"] = summary["n_valid"] / summary["n_samples"]
    summary["finite_fraction"] = summary["n_finite"] / summary["n_samples"]
    summary["qc_low_valid_fraction"] = (
        summary["valid_fraction"] < cfg.min_valid_fraction
    )
    summary["qc_any_failure"] = summary["qc_low_valid_fraction"]

    return summary


def summarise_qc_flags(
    flags: Mapping[str, ArrayLike],
    *,
    denominator_mask: ArrayLike | None = None,
) -> pd.DataFrame:
    """Summarise boolean QC flags into counts and fractions."""

    if not flags:
        raise ValueError("At least one flag array is required.")

    first = validate_3d_mask(next(iter(flags.values())))
    if denominator_mask is None:
        denom = np.ones_like(first, dtype=bool)
    else:
        denom = validate_3d_mask(denominator_mask)
        if denom.shape != first.shape:
            raise ValueError("denominator_mask shape does not match flag shape.")

    n_total = int(np.sum(denom))
    if n_total == 0:
        raise ValueError("denominator_mask contains no true voxels.")

    rows = []
    for name, flag in flags.items():
        arr = validate_3d_mask(flag, name=name)
        if arr.shape != first.shape:
            raise ValueError(f"Flag {name!r} has a mismatched shape.")
        n_flag = int(np.sum(arr & denom))
        rows.append(
            {
                "flag": name,
                "n_total": n_total,
                "n_flag": n_flag,
                "fraction": float(n_flag / n_total),
            }
        )

    return pd.DataFrame.from_records(rows)


def feature_qc_summary(feature_qc_table: pd.DataFrame) -> dict[str, float | int]:
    """Return compact summary metrics from a feature QC table."""

    if not isinstance(feature_qc_table, pd.DataFrame):
        raise TypeError("feature_qc_table must be a pandas DataFrame.")
    if feature_qc_table.empty:
        return {
            "n_feature_rows": 0,
            "feature_failure_fraction": np.nan,
            "mean_valid_fraction": np.nan,
        }

    if "qc_any_failure" not in feature_qc_table.columns:
        feature_qc_table = add_feature_qc_flags(feature_qc_table)

    summary: dict[str, float | int] = {
        "n_feature_rows": int(len(feature_qc_table)),
        "feature_failure_fraction": float(feature_qc_table["qc_any_failure"].mean()),
    }

    if "valid_fraction" in feature_qc_table.columns:
        summary["mean_valid_fraction"] = float(
            pd.to_numeric(feature_qc_table["valid_fraction"]).mean()
        )
    else:
        summary["mean_valid_fraction"] = np.nan

    for column in feature_qc_table.columns:
        if column.startswith("qc_") and feature_qc_table[column].dtype == bool:
            summary[f"{column}_fraction"] = float(feature_qc_table[column].mean())

    return summary


def _numeric_column(
    table: pd.DataFrame,
    column: str,
    *,
    default: float,
) -> pd.Series:
    if column not in table.columns:
        return pd.Series(default, index=table.index, dtype=float)
    return pd.to_numeric(table[column], errors="coerce")


def _validate_fraction(value: float, name: str) -> None:
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and lie in [0, 1].")
