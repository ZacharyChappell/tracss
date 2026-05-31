"""Summary statistics and effect sizes for TraCSS feature tables."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from tracss.core.features import feature_columns

Alternative = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True)
class EffectSize:
    """Container for a scalar effect size."""

    name: str
    estimate: float
    n_a: int
    n_b: int | None = None


def select_numeric_features(
    table: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    exclude_qc: bool = True,
) -> list[str]:
    """Select numeric feature columns for statistics."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    if columns is not None:
        missing = [col for col in columns if col not in table.columns]
        if missing:
            raise ValueError(f"Missing requested columns: {missing}")
        return list(columns)
    return feature_columns(table, exclude_qc=exclude_qc)


def summarise_features(
    table: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    groupby: Sequence[str] | None = None,
    require_qc_pass: bool = True,
) -> pd.DataFrame:
    """Summarise TraCSS feature columns globally or by group."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")

    work = _filter_qc(table, require_qc_pass=require_qc_pass)
    cols = select_numeric_features(work, columns=columns)

    if not cols:
        raise ValueError("No feature columns selected.")

    group_cols = list(groupby) if groupby is not None else []
    _require_columns(work, group_cols)

    if group_cols:
        summary = (
            work.groupby(group_cols, dropna=False)[cols]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        summary.columns = [
            "_".join(str(part) for part in col if str(part))
            if isinstance(col, tuple)
            else str(col)
            for col in summary.columns
        ]
        return summary

    rows = []
    for col in cols:
        values = pd.to_numeric(work[col], errors="coerce").dropna()
        rows.append(_summary_row(col, values))
    return pd.DataFrame.from_records(rows)


def summarise_sensitivity(
    table: pd.DataFrame,
    *,
    parameter_columns: Sequence[str],
    metric_columns: Sequence[str],
    groupby: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarise validation metrics over sensitivity-analysis parameters."""

    _require_columns(table, [*parameter_columns, *metric_columns])
    grouping = list(parameter_columns)
    if groupby is not None:
        _require_columns(table, groupby)
        grouping = [*groupby, *grouping]

    summary = (
        table.groupby(grouping, dropna=False)[list(metric_columns)]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple)
        else str(col)
        for col in summary.columns
    ]
    return summary


def compare_two_groups(
    table: pd.DataFrame,
    *,
    group_column: str,
    group_a: str | int | float | bool,
    group_b: str | int | float | bool,
    columns: Sequence[str] | None = None,
    groupby: Sequence[str] | None = None,
    require_qc_pass: bool = True,
) -> pd.DataFrame:
    """Compute descriptive two-group contrasts and effect sizes."""

    _require_columns(table, [group_column])
    work = _filter_qc(table, require_qc_pass=require_qc_pass)
    cols = select_numeric_features(work, columns=columns)

    if not cols:
        raise ValueError("No feature columns selected.")

    group_cols = list(groupby) if groupby is not None else []
    _require_columns(work, group_cols)

    rows = []
    grouped = work.groupby(group_cols, dropna=False) if group_cols else [((), work)]
    for group_key, sub in grouped:
        key_dict = _group_key_dict(group_cols, group_key)
        for col in cols:
            values_a = pd.to_numeric(
                sub.loc[sub[group_column] == group_a, col],
                errors="coerce",
            ).dropna()
            values_b = pd.to_numeric(
                sub.loc[sub[group_column] == group_b, col],
                errors="coerce",
            ).dropna()

            if values_a.empty or values_b.empty:
                row = _empty_comparison_row(col, group_a, group_b)
            else:
                diff = float(values_b.mean() - values_a.mean())
                row = {
                    "feature": col,
                    "group_a": group_a,
                    "group_b": group_b,
                    "n_a": int(values_a.size),
                    "n_b": int(values_b.size),
                    "mean_a": float(values_a.mean()),
                    "mean_b": float(values_b.mean()),
                    "mean_difference_b_minus_a": diff,
                    "cohens_d": cohens_d_independent(values_a, values_b).estimate,
                    "hedges_g": hedges_g_independent(values_a, values_b).estimate,
                }
            rows.append({**key_dict, **row})

    return pd.DataFrame.from_records(rows)


def cohens_d_independent(
    group_a: ArrayLike,
    group_b: ArrayLike,
) -> EffectSize:
    """Cohen's d for two independent groups, defined as B minus A."""

    a = _finite_vector(group_a, name="group_a")
    b = _finite_vector(group_b, name="group_b")
    if a.size < 2 or b.size < 2:
        return EffectSize("cohens_d_independent", np.nan, int(a.size), int(b.size))

    pooled = pooled_sd(a, b)
    estimate = (np.mean(b) - np.mean(a)) / pooled if pooled > 0 else np.nan
    return EffectSize("cohens_d_independent", float(estimate), int(a.size), int(b.size))


def hedges_g_independent(
    group_a: ArrayLike,
    group_b: ArrayLike,
) -> EffectSize:
    """Hedges' g for two independent groups, defined as B minus A."""

    d = cohens_d_independent(group_a, group_b)
    if not np.isfinite(d.estimate) or d.n_b is None:
        return EffectSize("hedges_g_independent", np.nan, d.n_a, d.n_b)

    df = d.n_a + d.n_b - 2
    correction = 1.0 - 3.0 / (4.0 * df - 1.0) if df > 1 else np.nan
    return EffectSize(
        "hedges_g_independent",
        float(d.estimate * correction),
        d.n_a,
        d.n_b,
    )


def cohens_d_paired(
    before: ArrayLike,
    after: ArrayLike,
) -> EffectSize:
    """Paired Cohen's dz, defined as after minus before."""

    a = _finite_vector(before, name="before")
    b = _finite_vector(after, name="after")
    if a.shape != b.shape:
        raise ValueError("before and after must have the same finite-vector shape.")
    diff = b - a
    if diff.size < 2:
        return EffectSize("cohens_d_paired", np.nan, int(diff.size), None)
    sd = np.std(diff, ddof=1)
    estimate = np.mean(diff) / sd if sd > 0 else np.nan
    return EffectSize("cohens_d_paired", float(estimate), int(diff.size), None)


def pooled_sd(group_a: ArrayLike, group_b: ArrayLike) -> float:
    """Pooled standard deviation for two independent groups."""

    a = _finite_vector(group_a, name="group_a")
    b = _finite_vector(group_b, name="group_b")
    if a.size < 2 or b.size < 2:
        return np.nan

    numerator = (a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)
    denominator = a.size + b.size - 2
    if denominator <= 0:
        return np.nan
    return float(np.sqrt(numerator / denominator))


def bootstrap_mean_ci(
    values: ArrayLike,
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""

    vals = _finite_vector(values, name="values")
    if vals.size == 0:
        return np.nan, np.nan
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1).")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, vals.size, size=(n_bootstrap, vals.size))
    means = np.mean(vals[indices], axis=1)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper)


def _summary_row(feature: str, values: pd.Series) -> dict[str, float | int | str]:
    if values.empty:
        return {
            "feature": feature,
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "sem": np.nan,
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "q25": np.nan,
            "q75": np.nan,
        }

    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return {
        "feature": feature,
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": std,
        "sem": float(std / np.sqrt(values.size)),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
    }


def _empty_comparison_row(
    feature: str,
    group_a: object,
    group_b: object,
) -> dict[str, object]:
    return {
        "feature": feature,
        "group_a": group_a,
        "group_b": group_b,
        "n_a": 0,
        "n_b": 0,
        "mean_a": np.nan,
        "mean_b": np.nan,
        "mean_difference_b_minus_a": np.nan,
        "cohens_d": np.nan,
        "hedges_g": np.nan,
    }


def _finite_vector(values: ArrayLike, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional after flattening.")
    return arr


def _filter_qc(table: pd.DataFrame, *, require_qc_pass: bool) -> pd.DataFrame:
    if require_qc_pass and "qc_pass" in table.columns:
        return table.loc[table["qc_pass"].astype(bool)].copy()
    return table.copy()


def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in table.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _group_key_dict(
    columns: Sequence[str],
    key: object,
) -> dict[str, object]:
    if not columns:
        return {}
    if len(columns) == 1:
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        return {columns[0]: key}
    if not isinstance(key, tuple):
        key = (key,)
    return dict(zip(columns, key, strict=True))
