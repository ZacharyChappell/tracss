"""Multiple-comparison correction utilities for TraCSS statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

CorrectionMethod = Literal["none", "bonferroni", "sidak", "fdr_bh", "fdr_by"]
Tail = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True)
class MultipleComparisonResult:
    """Adjusted p-values and rejection decisions."""

    p_raw: np.ndarray
    p_adjusted: np.ndarray
    rejected: np.ndarray
    method: str
    alpha: float


def adjust_pvalues(
    pvalues: ArrayLike,
    *,
    method: CorrectionMethod = "fdr_bh",
    alpha: float = 0.05,
) -> MultipleComparisonResult:
    """Adjust p-values using standard multiple-comparison procedures."""

    p = _validate_pvalues(pvalues)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1).")

    if method == "none":
        adjusted = p.copy()
    elif method == "bonferroni":
        adjusted = np.minimum(p * p.size, 1.0)
    elif method == "sidak":
        adjusted = 1.0 - (1.0 - p) ** p.size
        adjusted = np.minimum(adjusted, 1.0)
    elif method == "fdr_bh":
        adjusted = fdr_bh(p)
    elif method == "fdr_by":
        adjusted = fdr_by(p)
    else:
        raise ValueError(
            "method must be one of 'none', 'bonferroni', 'sidak', "
            "'fdr_bh', or 'fdr_by'."
        )

    return MultipleComparisonResult(
        p_raw=p,
        p_adjusted=adjusted,
        rejected=adjusted <= alpha,
        method=method,
        alpha=float(alpha),
    )


def fdr_bh(pvalues: ArrayLike) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""

    p = _validate_pvalues(pvalues)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * n / np.arange(1, n + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def fdr_by(pvalues: ArrayLike) -> np.ndarray:
    """Benjamini-Yekutieli adjusted p-values."""

    p = _validate_pvalues(pvalues)
    n = p.size
    harmonic = np.sum(1.0 / np.arange(1, n + 1))
    return fdr_bh(np.minimum(p * harmonic, 1.0))


def add_pvalue_correction(
    table: pd.DataFrame,
    *,
    p_column: str = "p",
    method: CorrectionMethod = "fdr_bh",
    alpha: float = 0.05,
    output_column: str | None = None,
    reject_column: str | None = None,
    within: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Add adjusted p-values and rejection flags to a result table."""

    if p_column not in table.columns:
        raise ValueError(f"p_column {p_column!r} is missing from table.")

    out = table.copy()
    output = output_column or f"{p_column}_{method}"
    reject = reject_column or f"reject_{method}"

    out[output] = np.nan
    out[reject] = False

    if within:
        missing = [col for col in within if col not in out.columns]
        if missing:
            raise ValueError(f"within columns missing from table: {missing}")
        groups = out.groupby(list(within), dropna=False)
    else:
        groups = [(None, out)]

    for _, sub in groups:
        index = sub.index
        p = pd.to_numeric(sub[p_column], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(p)
        if not np.any(finite):
            continue
        result = adjust_pvalues(p[finite], method=method, alpha=alpha)
        finite_index = index[finite]
        out.loc[finite_index, output] = result.p_adjusted
        out.loc[finite_index, reject] = result.rejected

    return out


def empirical_pvalues(
    observed: ArrayLike,
    null_distribution: ArrayLike,
    *,
    tail: Tail = "two-sided",
    plus_one: bool = True,
) -> np.ndarray:
    """Empirical p-values for observed statistics against a null distribution."""

    obs = np.asarray(observed, dtype=float).reshape(-1)
    null = np.asarray(null_distribution, dtype=float)

    if null.ndim == 1:
        null = null[:, None]
    if null.ndim != 2:
        raise ValueError("null_distribution must be one- or two-dimensional.")
    if null.shape[1] not in {1, obs.size}:
        raise ValueError(
            "null_distribution must have one column or one column per observed "
            "statistic."
        )
    if null.shape[1] == 1 and obs.size > 1:
        null = np.repeat(null, obs.size, axis=1)
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(null)):
        raise ValueError("observed and null_distribution must be finite.")

    if tail == "two-sided":
        exceed = np.abs(null) >= np.abs(obs)[None, :]
    elif tail == "greater":
        exceed = null >= obs[None, :]
    elif tail == "less":
        exceed = null <= obs[None, :]
    else:
        raise ValueError("tail must be 'two-sided', 'greater', or 'less'.")

    count = np.sum(exceed, axis=0)
    denom = null.shape[0]
    if plus_one:
        return (count + 1.0) / (denom + 1.0)
    return count / denom


def max_stat_pvalues(
    observed: ArrayLike,
    null_statistics: ArrayLike,
    *,
    tail: Tail = "two-sided",
    plus_one: bool = True,
) -> np.ndarray:
    """Family-wise empirical p-values using a max-statistic null."""

    obs = np.asarray(observed, dtype=float).reshape(-1)
    null = np.asarray(null_statistics, dtype=float)
    if null.ndim != 2:
        raise ValueError("null_statistics must have shape (n_perm, n_tests).")
    if null.shape[1] != obs.size:
        raise ValueError("null_statistics width must match observed size.")
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(null)):
        raise ValueError("observed and null_statistics must be finite.")

    if tail == "two-sided":
        max_null = np.max(np.abs(null), axis=1)
        exceed = max_null[:, None] >= np.abs(obs)[None, :]
    elif tail == "greater":
        max_null = np.max(null, axis=1)
        exceed = max_null[:, None] >= obs[None, :]
    elif tail == "less":
        min_null = np.min(null, axis=1)
        exceed = min_null[:, None] <= obs[None, :]
    else:
        raise ValueError("tail must be 'two-sided', 'greater', or 'less'.")

    count = np.sum(exceed, axis=0)
    denom = null.shape[0]
    if plus_one:
        return (count + 1.0) / (denom + 1.0)
    return count / denom


def max_stat_threshold(
    null_statistics: ArrayLike,
    *,
    alpha: float = 0.05,
    tail: Tail = "two-sided",
) -> float:
    """Max-statistic threshold at a family-wise alpha level."""

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1).")
    null = np.asarray(null_statistics, dtype=float)
    if null.ndim != 2:
        raise ValueError("null_statistics must have shape (n_perm, n_tests).")
    if not np.all(np.isfinite(null)):
        raise ValueError("null_statistics contains non-finite values.")

    if tail == "two-sided":
        values = np.max(np.abs(null), axis=1)
        return float(np.quantile(values, 1.0 - alpha))
    if tail == "greater":
        values = np.max(null, axis=1)
        return float(np.quantile(values, 1.0 - alpha))
    if tail == "less":
        values = np.min(null, axis=1)
        return float(np.quantile(values, alpha))
    raise ValueError("tail must be 'two-sided', 'greater', or 'less'.")


def _validate_pvalues(pvalues: ArrayLike) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float).reshape(-1)
    if p.size == 0:
        raise ValueError("pvalues is empty.")
    if not np.all(np.isfinite(p)):
        raise ValueError("pvalues contains non-finite values.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must lie in [0, 1].")
    return p
