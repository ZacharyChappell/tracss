"""Feature compression utilities for TraCSS.

Compression here means converting profile-derived feature tables into compact,
analysis-ready matrices or lower-dimensional summaries. The functions are
deliberately transparent: they use NumPy/Pandas primitives rather than hidden
model state or complex estimators.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from tracss.core.features import feature_columns


@dataclass(frozen=True)
class FeatureMatrix:
    """Matrix representation of a TraCSS feature table."""

    values: np.ndarray
    feature_names: tuple[str, ...]
    row_index: pd.Index
    centre: np.ndarray | None = None
    scale: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Matrix shape."""

        return self.values.shape


@dataclass(frozen=True)
class PCACompression:
    """Principal-component compression fitted by SVD."""

    components: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    mean: np.ndarray
    feature_names: tuple[str, ...]


def table_to_feature_matrix(
    table: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    require_qc_pass: bool = True,
    impute: str | float = "column_mean",
    standardise: bool = True,
    robust: bool = False,
) -> FeatureMatrix:
    """Convert a TraCSS feature table into an analysis matrix."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")

    work = table.copy()
    if require_qc_pass and "qc_pass" in work.columns:
        work = work.loc[work["qc_pass"].astype(bool)].copy()

    if columns is None:
        cols = feature_columns(work)
    else:
        cols = list(columns)

    if not cols:
        raise ValueError("no feature columns selected.")

    missing = [c for c in cols if c not in work.columns]
    if missing:
        raise ValueError(f"feature columns missing from table: {missing}")

    values = work.loc[:, cols].to_numpy(dtype=float)
    values = _impute_missing(values, strategy=impute)

    centre = None
    scale = None
    if standardise:
        values, centre, scale = standardise_matrix(values, robust=robust)

    return FeatureMatrix(
        values=values,
        feature_names=tuple(cols),
        row_index=work.index.copy(),
        centre=centre,
        scale=scale,
    )


def _impute_missing(values: np.ndarray, *, strategy: str | float) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()

    if np.all(np.isfinite(out)):
        return out

    if isinstance(strategy, (int, float)):
        fill = float(strategy)
        if not np.isfinite(fill):
            raise ValueError("numeric imputation value must be finite.")
        out[~np.isfinite(out)] = fill
        return out

    if strategy == "raise":
        if np.any(~np.isfinite(out)):
            raise ValueError("feature matrix contains non-finite values.")
        return out

    if strategy == "zero":
        out[~np.isfinite(out)] = 0.0
        return out

    if strategy == "column_mean":
        for col in range(out.shape[1]):
            finite = np.isfinite(out[:, col])
            fill = float(np.mean(out[finite, col])) if np.any(finite) else 0.0
            out[~finite, col] = fill
        return out

    if strategy == "column_median":
        for col in range(out.shape[1]):
            finite = np.isfinite(out[:, col])
            fill = float(np.median(out[finite, col])) if np.any(finite) else 0.0
            out[~finite, col] = fill
        return out

    raise ValueError(
        "impute must be 'raise', 'zero', 'column_mean', 'column_median', "
        "or a finite numeric value."
    )


def standardise_matrix(
    values: ArrayLike,
    *,
    robust: bool = False,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and scale a matrix column-wise."""

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError("values must be two-dimensional.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contain non-finite entries.")
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be finite and positive.")

    if robust:
        centre = np.median(arr, axis=0)
        q75, q25 = np.percentile(arr, [75, 25], axis=0)
        scale = q75 - q25
    else:
        centre = np.mean(arr, axis=0)
        scale = np.std(arr, axis=0, ddof=1)

    scale = np.where(scale > eps, scale, 1.0)
    return (arr - centre) / scale, centre, scale


def fit_pca(
    matrix: FeatureMatrix | ArrayLike,
    *,
    n_components: int | None = None,
) -> PCACompression:
    """Fit PCA compression using singular value decomposition."""

    if isinstance(matrix, FeatureMatrix):
        values = matrix.values
        names = matrix.feature_names
    else:
        values = np.asarray(matrix, dtype=float)
        names = tuple(f"feature_{i}" for i in range(values.shape[1]))

    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional.")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix contains non-finite values.")

    n_samples, n_features = values.shape
    if n_samples < 2:
        raise ValueError("at least two samples are required for PCA.")

    max_components = min(n_samples, n_features)
    if n_components is None:
        n_components = max_components
    if n_components < 1 or n_components > max_components:
        raise ValueError("n_components must lie between 1 and min(n, p).")

    mean = np.mean(values, axis=0)
    centred = values - mean
    _, singular_values, vt = np.linalg.svd(centred, full_matrices=False)

    components = vt[:n_components]
    explained_variance_all = singular_values**2 / (n_samples - 1)
    total_variance = np.sum(explained_variance_all)

    explained = explained_variance_all[:n_components]
    ratio = (
        explained / total_variance if total_variance > 0 else np.zeros_like(explained)
    )

    return PCACompression(
        components=components,
        explained_variance=explained,
        explained_variance_ratio=ratio,
        mean=mean,
        feature_names=names,
    )


def transform_pca(
    matrix: FeatureMatrix | ArrayLike,
    model: PCACompression,
) -> np.ndarray:
    """Project a feature matrix into a fitted PCA space."""

    values = (
        matrix.values
        if isinstance(matrix, FeatureMatrix)
        else np.asarray(
            matrix,
            dtype=float,
        )
    )

    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional.")
    if values.shape[1] != model.mean.shape[0]:
        raise ValueError("matrix feature dimension does not match PCA model.")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix contains non-finite values.")

    return (values - model.mean) @ model.components.T


def aggregate_features(
    table: pd.DataFrame,
    *,
    groupby: Sequence[str],
    columns: Sequence[str] | None = None,
    functions: Iterable[str] = ("mean", "std", "median"),
    require_qc_pass: bool = True,
) -> pd.DataFrame:
    """Aggregate feature table by tract/region/map/group columns."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    if not groupby:
        raise ValueError("groupby must contain at least one column.")

    missing_group = [c for c in groupby if c not in table.columns]
    if missing_group:
        raise ValueError(f"groupby columns missing from table: {missing_group}")

    work = table.copy()
    if require_qc_pass and "qc_pass" in work.columns:
        work = work.loc[work["qc_pass"].astype(bool)].copy()

    cols = feature_columns(work) if columns is None else list(columns)
    if not cols:
        raise ValueError("no feature columns selected.")

    missing_features = [c for c in cols if c not in work.columns]
    if missing_features:
        raise ValueError(f"feature columns missing from table: {missing_features}")

    grouped = work.groupby(list(groupby), dropna=False)[cols].agg(list(functions))
    grouped.columns = [
        f"{feature}_{function}" for feature, function in grouped.columns.to_flat_index()
    ]
    return grouped.reset_index()


def add_feature_zscores(
    table: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    robust: bool = False,
    suffix: str = "_z",
) -> pd.DataFrame:
    """Return a copy of the table with z-scored feature columns."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")

    cols = feature_columns(table) if columns is None else list(columns)
    if not cols:
        raise ValueError("no feature columns selected.")

    out = table.copy()
    values = out.loc[:, cols].to_numpy(dtype=float)
    imputed = _impute_missing(values, strategy="column_mean")
    z, _, _ = standardise_matrix(imputed, robust=robust)

    for idx, col in enumerate(cols):
        out[f"{col}{suffix}"] = z[:, idx]

    return out


def reconstruct_feature_table(
    matrix: FeatureMatrix,
    *,
    index_columns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert a FeatureMatrix back to a DataFrame."""

    df = pd.DataFrame(
        matrix.values,
        index=matrix.row_index,
        columns=list(matrix.feature_names),
    )
    if index_columns is not None:
        if len(index_columns) != len(df):
            raise ValueError("index_columns length does not match matrix rows.")
        df = pd.concat(
            [index_columns.reset_index(drop=True), df.reset_index(drop=True)],
            axis=1,
        )
    return df
