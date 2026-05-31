"""Permutation and sign-flip tests for TraCSS feature tables."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.stats.glm import build_design_matrix, contrast_table, fit_ols
from tracss.stats.multiple_comparisons import (
    Tail,
    empirical_pvalues,
    max_stat_pvalues,
)


@dataclass(frozen=True)
class PermutationResult:
    """Permutation-test result."""

    observed: NDArray[np.floating]
    null_statistics: NDArray[np.floating]
    p_values: NDArray[np.floating]
    method: str
    tail: str
    n_permutations: int


def permutation_indices(
    n_observations: int,
    *,
    n_permutations: int,
    seed: int | None = None,
    blocks: ArrayLike | None = None,
) -> NDArray[np.integer]:
    """Generate row-permutation indices, optionally within blocks."""

    if n_observations <= 1:
        raise ValueError("n_observations must be greater than 1.")
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive.")

    rng = np.random.default_rng(seed)
    indices = np.empty((n_permutations, n_observations), dtype=int)

    if blocks is None:
        for perm in range(n_permutations):
            indices[perm] = rng.permutation(n_observations)
        return indices

    block_arr = np.asarray(blocks)
    if block_arr.shape != (n_observations,):
        raise ValueError("blocks must have shape (n_observations,).")

    base = np.arange(n_observations)
    unique_blocks = pd.unique(block_arr)
    for perm in range(n_permutations):
        permuted = base.copy()
        for block in unique_blocks:
            block_idx = np.where(block_arr == block)[0]
            permuted[block_idx] = rng.permutation(block_idx)
        indices[perm] = permuted
    return indices


def sign_flip_matrix(
    n_observations: int,
    *,
    n_permutations: int,
    seed: int | None = None,
) -> NDArray[np.integer]:
    """Generate random +/-1 sign-flip matrix."""

    if n_observations <= 0:
        raise ValueError("n_observations must be positive.")
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive.")

    rng = np.random.default_rng(seed)
    return rng.choice(
        np.asarray([-1, 1], dtype=int),
        size=(n_permutations, n_observations),
        replace=True,
    )


def permutation_test_difference(
    values: ArrayLike,
    groups: ArrayLike,
    *,
    group_a: object,
    group_b: object,
    n_permutations: int = 1000,
    seed: int | None = None,
    tail: Tail = "two-sided",
) -> PermutationResult:
    """Permutation test for difference in means, defined as B minus A."""

    vals = np.asarray(values, dtype=float).reshape(-1)
    group_arr = np.asarray(groups)
    if vals.shape != group_arr.shape:
        raise ValueError("values and groups must have matching one-dimensional shape.")

    valid = np.isfinite(vals)
    vals = vals[valid]
    group_arr = group_arr[valid]

    mask_a = group_arr == group_a
    mask_b = group_arr == group_b
    if np.sum(mask_a) == 0 or np.sum(mask_b) == 0:
        raise ValueError("Both groups must contain at least one finite observation.")

    included = mask_a | mask_b
    vals = vals[included]
    group_arr = group_arr[included]
    mask_a = group_arr == group_a
    mask_b = group_arr == group_b

    observed = np.asarray([np.mean(vals[mask_b]) - np.mean(vals[mask_a])])
    perms = permutation_indices(
        vals.size,
        n_permutations=n_permutations,
        seed=seed,
    )

    null = np.empty((n_permutations, 1), dtype=float)
    for idx, perm in enumerate(perms):
        perm_groups = group_arr[perm]
        perm_a = perm_groups == group_a
        perm_b = perm_groups == group_b
        null[idx, 0] = np.mean(vals[perm_b]) - np.mean(vals[perm_a])

    p_values = empirical_pvalues(observed, null, tail=tail)
    return PermutationResult(
        observed=observed,
        null_statistics=null,
        p_values=p_values,
        method="difference_in_means_label_permutation",
        tail=tail,
        n_permutations=n_permutations,
    )


def sign_flip_test_mean(
    values: ArrayLike,
    *,
    null_mean: float = 0.0,
    n_permutations: int = 1000,
    seed: int | None = None,
    tail: Tail = "two-sided",
) -> PermutationResult:
    """One-sample sign-flip test for a mean difference from ``null_mean``."""

    vals = np.asarray(values, dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)] - float(null_mean)
    if vals.size == 0:
        raise ValueError("values contains no finite observations.")

    observed = np.asarray([np.mean(vals)], dtype=float)
    flips = sign_flip_matrix(
        vals.size,
        n_permutations=n_permutations,
        seed=seed,
    )
    null = np.mean(flips * vals[None, :], axis=1)[:, None]
    p_values = empirical_pvalues(observed, null, tail=tail)

    return PermutationResult(
        observed=observed,
        null_statistics=null,
        p_values=p_values,
        method="one_sample_sign_flip",
        tail=tail,
        n_permutations=n_permutations,
    )


def permutation_glm_contrast(
    y: ArrayLike,
    design: ArrayLike,
    contrast: ArrayLike,
    *,
    n_permutations: int = 1000,
    seed: int | None = None,
    tail: Tail = "two-sided",
    blocks: ArrayLike | None = None,
    max_stat: bool = False,
) -> PermutationResult:
    """Permutation test for an OLS contrast.

    Rows of ``y`` are permuted relative to the fixed design. This is appropriate
    for simple exchangeable validation and randomised/null analyses. More
    specialised repeated-measures or exchangeability-block designs should be
    handled by supplying ``blocks`` or by using a dedicated analysis script.
    """

    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(design, dtype=float)
    c = np.asarray(contrast, dtype=float).reshape(-1)

    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    if x_arr.ndim != 2 or y_arr.ndim != 2:
        raise ValueError("design and y must be two-dimensional after coercion.")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("design and y must have the same number of rows.")
    if c.shape != (x_arr.shape[1],):
        raise ValueError("contrast length does not match design columns.")

    observed_result = fit_ols(y_arr, x_arr)
    observed_table = contrast_table(observed_result, c)
    observed = observed_table["t"].to_numpy(dtype=float)

    perms = permutation_indices(
        y_arr.shape[0],
        n_permutations=n_permutations,
        seed=seed,
        blocks=blocks,
    )
    null = np.empty((n_permutations, y_arr.shape[1]), dtype=float)
    for idx, perm in enumerate(perms):
        perm_result = fit_ols(y_arr[perm], x_arr)
        null[idx] = contrast_table(perm_result, c)["t"].to_numpy(dtype=float)

    if max_stat:
        p_values = max_stat_pvalues(observed, null, tail=tail)
    else:
        p_values = empirical_pvalues(observed, null, tail=tail)

    return PermutationResult(
        observed=observed,
        null_statistics=null,
        p_values=p_values,
        method="glm_row_permutation",
        tail=tail,
        n_permutations=n_permutations,
    )


def permutation_feature_glm(
    table: pd.DataFrame,
    *,
    outcomes: Sequence[str],
    predictors: Sequence[str],
    contrast_term: str,
    categorical: Sequence[str] | None = None,
    n_permutations: int = 1000,
    seed: int | None = None,
    tail: Tail = "two-sided",
    max_stat: bool = False,
) -> pd.DataFrame:
    """Permutation-test a design-matrix term for multiple feature outcomes."""

    needed = list(dict.fromkeys([*outcomes, *predictors]))
    _require_columns(table, needed)
    work = table.loc[:, needed].dropna(axis=0, how="any")

    design = build_design_matrix(
        work,
        predictors=predictors,
        categorical=categorical,
        missing="raise",
    )
    if contrast_term not in design.columns:
        raise ValueError(
            f"contrast_term {contrast_term!r} is not in design columns "
            f"{design.columns}."
        )

    contrast = np.zeros(len(design.columns), dtype=float)
    contrast[design.columns.index(contrast_term)] = 1.0
    y = work.loc[design.row_index, list(outcomes)].to_numpy(dtype=float)

    result = permutation_glm_contrast(
        y,
        design.matrix,
        contrast,
        n_permutations=n_permutations,
        seed=seed,
        tail=tail,
        max_stat=max_stat,
    )

    return pd.DataFrame(
        {
            "outcome": list(outcomes),
            "term": contrast_term,
            "observed_t": result.observed,
            "p_permutation": result.p_values,
            "n_permutations": result.n_permutations,
            "max_stat": bool(max_stat),
            "tail": tail,
        }
    )


def permutation_group_difference_table(
    table: pd.DataFrame,
    *,
    value_column: str,
    group_column: str,
    group_a: object,
    group_b: object,
    groupby: Sequence[str] | None = None,
    n_permutations: int = 1000,
    seed: int | None = None,
    tail: Tail = "two-sided",
) -> pd.DataFrame:
    """Run independent group-difference permutation tests within table groups."""

    _require_columns(table, [value_column, group_column])
    group_cols = list(groupby) if groupby is not None else []
    _require_columns(table, group_cols)

    rows = []
    grouped = table.groupby(group_cols, dropna=False) if group_cols else [((), table)]
    for group_key, sub in grouped:
        key_dict = _group_key_dict(group_cols, group_key)
        try:
            result = permutation_test_difference(
                sub[value_column],
                sub[group_column],
                group_a=group_a,
                group_b=group_b,
                n_permutations=n_permutations,
                seed=seed,
                tail=tail,
            )
            rows.append(
                {
                    **key_dict,
                    "value_column": value_column,
                    "group_a": group_a,
                    "group_b": group_b,
                    "observed_difference_b_minus_a": float(result.observed[0]),
                    "p_permutation": float(result.p_values[0]),
                    "n_permutations": int(result.n_permutations),
                    "status": "ok",
                }
            )
        except Exception as exc:  # noqa: BLE001 - returned in result table
            rows.append(
                {
                    **key_dict,
                    "value_column": value_column,
                    "group_a": group_a,
                    "group_b": group_b,
                    "observed_difference_b_minus_a": np.nan,
                    "p_permutation": np.nan,
                    "n_permutations": int(n_permutations),
                    "status": f"error:{type(exc).__name__}:{exc}",
                }
            )

    return pd.DataFrame.from_records(rows)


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
