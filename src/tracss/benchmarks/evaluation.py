"""Benchmark evaluation and table harmonisation for TraCSS."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tracss.synthetic import ScalarProfile


@dataclass(frozen=True)
class BenchmarkExpectedValues:
    """Expected scalar values used for benchmark error calculations."""

    centre_value: float
    left_edge_value: float
    right_edge_value: float
    roi_mean: float = np.nan


def expected_values_from_profile(
    profile: ScalarProfile,
    *,
    radius_mm: float,
) -> BenchmarkExpectedValues:
    """Compute expected centre and edge values from a scalar profile."""

    centre = _evaluate_profile(profile, radial_distance_mm=0.0, signed_axis_mm=0.0)
    left = _evaluate_profile(
        profile,
        radial_distance_mm=radius_mm,
        signed_axis_mm=-radius_mm,
    )
    right = _evaluate_profile(
        profile,
        radial_distance_mm=radius_mm,
        signed_axis_mm=radius_mm,
    )
    return BenchmarkExpectedValues(
        centre_value=centre,
        left_edge_value=left,
        right_edge_value=right,
    )


def benchmark_expected_table(
    cases: Mapping[str, BenchmarkExpectedValues],
) -> pd.DataFrame:
    """Convert expected benchmark values to a table."""

    rows = []
    for case, expected in cases.items():
        rows.append({"case": case, **expected.__dict__})
    return pd.DataFrame.from_records(rows)


def harmonise_benchmark_tables(
    tables: Sequence[pd.DataFrame],
    *,
    required_columns: Sequence[str] = (
        "method",
        "case",
        "map_name",
        "benchmark_feature",
        "benchmark_estimate",
    ),
) -> pd.DataFrame:
    """Concatenate benchmark tables with required-column validation."""

    if not tables:
        raise ValueError("At least one benchmark table is required.")

    frames = []
    for idx, table in enumerate(tables):
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"Benchmark table {idx} is not a DataFrame.")
        missing = [col for col in required_columns if col not in table.columns]
        if missing:
            raise ValueError(f"Benchmark table {idx} is missing columns: {missing}")
        frames.append(table.copy())

    return pd.concat(frames, axis=0, ignore_index=True)


def add_benchmark_errors(
    benchmark_table: pd.DataFrame,
    expected_table: pd.DataFrame,
    *,
    expected_column_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Join expected values and compute benchmark absolute errors.

    ``expected_column_map`` maps ``benchmark_feature`` to the expected-value
    column in ``expected_table``.
    """

    required_benchmark = {"case", "benchmark_feature", "benchmark_estimate"}
    required_expected = {"case"}
    missing_benchmark = sorted(required_benchmark.difference(benchmark_table.columns))
    missing_expected = sorted(required_expected.difference(expected_table.columns))
    if missing_benchmark:
        raise ValueError(f"benchmark_table missing columns: {missing_benchmark}")
    if missing_expected:
        raise ValueError(f"expected_table missing columns: {missing_expected}")

    if expected_column_map is None:
        expected_column_map = {
            "centreline_value": "centre_value",
            "centreline_mean": "centre_value",
            "tbss_skeleton_value": "centre_value",
            "tbss_skeleton_mean": "centre_value",
            "roi_mean": "roi_mean",
            "labelled_roi_mean": "roi_mean",
            "voxelwise_masked_mean": "roi_mean",
        }

    out = benchmark_table.merge(
        expected_table,
        on="case",
        how="left",
        suffixes=("", "_expected"),
    )
    out["expected_feature_column"] = out["benchmark_feature"].map(expected_column_map)
    out["expected_value"] = np.nan

    for feature, expected_col in expected_column_map.items():
        mask = out["benchmark_feature"] == feature
        if expected_col in out.columns:
            out.loc[mask, "expected_value"] = pd.to_numeric(
                out.loc[mask, expected_col],
                errors="coerce",
            ).to_numpy(dtype=float)

    estimate = pd.to_numeric(out["benchmark_estimate"], errors="coerce")
    expected = pd.to_numeric(out["expected_value"], errors="coerce")
    out["error"] = estimate - expected
    out["absolute_error"] = np.abs(out["error"])

    return out


def summarise_benchmark_errors(
    error_table: pd.DataFrame,
    *,
    groupby: Sequence[str] = ("method", "benchmark_feature"),
) -> pd.DataFrame:
    """Summarise benchmark error table."""

    required = {"absolute_error", "error"}
    missing = sorted(required.difference(error_table.columns))
    if missing:
        raise ValueError(f"error_table missing columns: {missing}")

    group_cols = [col for col in groupby if col in error_table.columns]
    if not group_cols:
        group_cols = ["method"] if "method" in error_table.columns else []

    work = error_table.copy()
    work["absolute_error"] = pd.to_numeric(work["absolute_error"], errors="coerce")
    work["error"] = pd.to_numeric(work["error"], errors="coerce")

    if group_cols:
        grouped = work.groupby(group_cols, dropna=False)
    else:
        grouped = [((), work)]

    rows = []
    for key, sub in grouped:
        valid = sub.dropna(subset=["absolute_error", "error"])
        row = _key_to_row(group_cols, key)
        row.update(
            {
                "n": int(len(valid)),
                "mean_error": float(valid["error"].mean()) if len(valid) else np.nan,
                "mean_absolute_error": float(valid["absolute_error"].mean())
                if len(valid)
                else np.nan,
                "median_absolute_error": float(valid["absolute_error"].median())
                if len(valid)
                else np.nan,
                "max_absolute_error": float(valid["absolute_error"].max())
                if len(valid)
                else np.nan,
            }
        )
        rows.append(row)

    return pd.DataFrame.from_records(rows)


def tracss_feature_benchmark_table(
    feature_table: pd.DataFrame,
    *,
    features: Sequence[str] = (
        "centre_value",
        "left_edge_value",
        "right_edge_value",
        "profile_width_mm",
        "signed_gradient",
        "absolute_gradient",
        "asymmetry",
    ),
    method_name: str = "tracss",
) -> pd.DataFrame:
    """Convert a TraCSS feature table into benchmark-table format."""

    required = {"case", "map_name", "skeleton_index"}
    missing = sorted(required.difference(feature_table.columns))
    if missing:
        raise ValueError(f"feature_table missing columns: {missing}")

    present_features = [
        feature for feature in features if feature in feature_table.columns
    ]
    if not present_features:
        raise ValueError("None of the requested features are present.")

    id_cols = [
        col
        for col in ("case", "phantom_kind", "map_name", "subject_id", "skeleton_index")
        if col in feature_table.columns
    ]
    rows = []
    for _, row in feature_table.iterrows():
        base = {col: row[col] for col in id_cols}
        for feature in present_features:
            rows.append(
                {
                    **base,
                    "method": method_name,
                    "benchmark_feature": feature,
                    "benchmark_estimate": row[feature],
                }
            )

    return pd.DataFrame.from_records(rows)


def _evaluate_profile(
    profile: ScalarProfile,
    *,
    radial_distance_mm: float,
    signed_axis_mm: float,
) -> float:
    if profile.kind == "asymmetric_linear":
        value = profile.evaluate(
            np.asarray([radial_distance_mm]),
            signed_axis_mm=np.asarray([signed_axis_mm]),
        )
    else:
        value = profile.evaluate(np.asarray([radial_distance_mm]))
    return float(value[0])


def _key_to_row(columns: Sequence[str], key: object) -> dict[str, object]:
    if not columns:
        return {}
    if len(columns) == 1:
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        return {columns[0]: key}
    if not isinstance(key, tuple):
        key = (key,)
    return dict(zip(columns, key, strict=True))
