"""Linear-model utilities for TraCSS feature tables.

The implementation uses ordinary least squares via NumPy/SciPy. It avoids a
hard dependency on statsmodels while still exposing coefficient tables,
contrasts, confidence intervals, and groupwise skeleton/feature modelling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

MissingPolicy = Literal["raise", "drop"]


@dataclass(frozen=True)
class DesignMatrix:
    """Design matrix plus column metadata."""

    matrix: NDArray[np.floating]
    columns: tuple[str, ...]
    row_index: pd.Index


@dataclass(frozen=True)
class OLSResult:
    """Ordinary least-squares result for one or more outcomes."""

    beta: NDArray[np.floating]
    fitted: NDArray[np.floating]
    residuals: NDArray[np.floating]
    sigma2: NDArray[np.floating]
    xtx_inv: NDArray[np.floating]
    design: NDArray[np.floating]
    y: NDArray[np.floating]
    df_resid: int
    rank: int
    column_names: tuple[str, ...]
    outcome_names: tuple[str, ...]

    @property
    def n_observations(self) -> int:
        """Number of observations."""

        return int(self.design.shape[0])

    @property
    def n_predictors(self) -> int:
        """Number of design columns."""

        return int(self.design.shape[1])

    @property
    def n_outcomes(self) -> int:
        """Number of outcomes."""

        return int(self.y.shape[1])


def build_design_matrix(
    table: pd.DataFrame,
    *,
    predictors: Sequence[str],
    add_intercept: bool = True,
    categorical: Sequence[str] | None = None,
    standardise_numeric: bool = False,
    drop_first: bool = True,
    missing: MissingPolicy = "raise",
) -> DesignMatrix:
    """Construct a numeric design matrix from a table."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    if not predictors and not add_intercept:
        raise ValueError("At least one predictor or an intercept is required.")
    if missing not in {"raise", "drop"}:
        raise ValueError("missing must be 'raise' or 'drop'.")

    predictors = list(predictors)
    _require_columns(table, predictors)

    categorical_set = set(categorical or [])
    unknown_categorical = sorted(categorical_set.difference(predictors))
    if unknown_categorical:
        raise ValueError(
            f"categorical columns must also appear in predictors: {unknown_categorical}"
        )

    work = table.loc[:, predictors].copy()
    if missing == "raise" and work.isna().any().any():
        raise ValueError("Design predictors contain missing values.")
    if missing == "drop":
        work = work.dropna(axis=0, how="any")

    parts: list[pd.DataFrame] = []
    if add_intercept:
        parts.append(pd.DataFrame({"intercept": np.ones(len(work))}, index=work.index))

    for col in predictors:
        series = work[col]
        if col in categorical_set or _is_categorical(series):
            categories = list(pd.unique(series))
            categorical_series = pd.Categorical(
                series,
                categories=categories,
                ordered=False,
            )
            dummies = pd.get_dummies(
                categorical_series,
                prefix=col,
                drop_first=drop_first,
                dtype=float,
            )
            dummies.index = series.index
            if dummies.empty:
                raise ValueError(f"Categorical predictor {col!r} produced no columns.")
            parts.append(dummies)
        else:
            values = pd.to_numeric(series, errors="raise").astype(float)
            if standardise_numeric:
                sd = values.std(ddof=1)
                if np.isfinite(sd) and sd > 0:
                    values = (values - values.mean()) / sd
                else:
                    values = values - values.mean()
            parts.append(pd.DataFrame({col: values}, index=work.index))

    design = pd.concat(parts, axis=1)
    matrix = design.to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Design matrix contains non-finite values.")

    return DesignMatrix(
        matrix=matrix,
        columns=tuple(str(col) for col in design.columns),
        row_index=design.index.copy(),
    )


def fit_ols(
    y: ArrayLike,
    design: ArrayLike,
    *,
    column_names: Sequence[str] | None = None,
    outcome_names: Sequence[str] | None = None,
) -> OLSResult:
    """Fit ordinary least squares for one or more outcome columns."""

    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(design, dtype=float)

    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    if y_arr.ndim != 2:
        raise ValueError("y must be one- or two-dimensional.")
    if x_arr.ndim != 2:
        raise ValueError("design must be two-dimensional.")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("design and y must have the same number of rows.")
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("design and y must contain only finite values.")

    n, p = x_arr.shape
    rank = int(np.linalg.matrix_rank(x_arr))
    df_resid = n - rank
    if df_resid <= 0:
        raise ValueError(
            f"Residual degrees of freedom must be positive. Got n={n}, rank={rank}."
        )

    x_pinv = np.linalg.pinv(x_arr)
    beta = x_pinv @ y_arr
    fitted = x_arr @ beta
    residuals = y_arr - fitted
    rss = np.sum(residuals**2, axis=0)
    sigma2 = rss / df_resid
    xtx_inv = np.linalg.pinv(x_arr.T @ x_arr)

    if column_names is None:
        column_names = tuple(f"x{idx}" for idx in range(p))
    if outcome_names is None:
        outcome_names = tuple(f"y{idx}" for idx in range(y_arr.shape[1]))

    if len(column_names) != p:
        raise ValueError("column_names length does not match design columns.")
    if len(outcome_names) != y_arr.shape[1]:
        raise ValueError("outcome_names length does not match outcome columns.")

    return OLSResult(
        beta=beta,
        fitted=fitted,
        residuals=residuals,
        sigma2=sigma2,
        xtx_inv=xtx_inv,
        design=x_arr,
        y=y_arr,
        df_resid=df_resid,
        rank=rank,
        column_names=tuple(column_names),
        outcome_names=tuple(outcome_names),
    )


def coefficient_table(
    result: OLSResult,
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Return coefficient-level inference for all outcomes."""

    rows = []
    for idx, term in enumerate(result.column_names):
        contrast = np.zeros(result.n_predictors, dtype=float)
        contrast[idx] = 1.0
        table = contrast_table(result, contrast, name=term, alpha=alpha)
        table.insert(0, "term", term)
        rows.append(table)

    return pd.concat(rows, axis=0, ignore_index=True)


def contrast_table(
    result: OLSResult,
    contrast: ArrayLike,
    *,
    name: str = "contrast",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Evaluate a linear contrast for each outcome."""

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1).")

    c = np.asarray(contrast, dtype=float).reshape(-1)
    if c.shape != (result.n_predictors,):
        raise ValueError("contrast length does not match design columns.")
    if not np.all(np.isfinite(c)):
        raise ValueError("contrast contains non-finite values.")

    estimate = c @ result.beta
    scale = float(c @ result.xtx_inv @ c)
    if scale < 0 and np.isclose(scale, 0.0):
        scale = 0.0
    if scale < 0:
        raise ValueError("Contrast variance scale is negative.")

    se = np.sqrt(result.sigma2 * scale)
    t_stat = np.divide(estimate, se, out=np.full_like(estimate, np.nan), where=se > 0)
    p_values = 2.0 * stats.t.sf(np.abs(t_stat), df=result.df_resid)
    critical = stats.t.ppf(1.0 - alpha / 2.0, df=result.df_resid)

    rows = []
    for idx, outcome in enumerate(result.outcome_names):
        rows.append(
            {
                "contrast": name,
                "outcome": outcome,
                "estimate": float(estimate[idx]),
                "se": float(se[idx]),
                "t": float(t_stat[idx]),
                "df": int(result.df_resid),
                "p": float(p_values[idx]),
                "ci_low": float(estimate[idx] - critical * se[idx]),
                "ci_high": float(estimate[idx] + critical * se[idx]),
                "n": int(result.n_observations),
                "rank": int(result.rank),
            }
        )
    return pd.DataFrame.from_records(rows)


def fit_feature_glm(
    table: pd.DataFrame,
    *,
    outcomes: Sequence[str],
    predictors: Sequence[str],
    categorical: Sequence[str] | None = None,
    add_intercept: bool = True,
    standardise_numeric: bool = False,
    missing: MissingPolicy = "drop",
    alpha: float = 0.05,
) -> tuple[OLSResult, pd.DataFrame]:
    """Fit one GLM to multiple feature/outcome columns."""

    _require_columns(table, [*outcomes, *predictors])
    if missing not in {"raise", "drop"}:
        raise ValueError("missing must be 'raise' or 'drop'.")

    needed = list(dict.fromkeys([*outcomes, *predictors]))
    work = table.loc[:, needed].copy()
    if missing == "raise" and work.isna().any().any():
        raise ValueError("Model table contains missing values.")
    if missing == "drop":
        work = work.dropna(axis=0, how="any")

    design = build_design_matrix(
        work,
        predictors=predictors,
        add_intercept=add_intercept,
        categorical=categorical,
        standardise_numeric=standardise_numeric,
        missing="raise",
    )
    y = work.loc[design.row_index, list(outcomes)].to_numpy(dtype=float)

    result = fit_ols(
        y,
        design.matrix,
        column_names=design.columns,
        outcome_names=outcomes,
    )
    return result, coefficient_table(result, alpha=alpha)


def fit_groupwise_feature_glm(
    table: pd.DataFrame,
    *,
    outcome: str,
    predictors: Sequence[str],
    groupby: Sequence[str] = ("map_name", "skeleton_index"),
    categorical: Sequence[str] | None = None,
    add_intercept: bool = True,
    standardise_numeric: bool = False,
    min_n: int = 4,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Fit a GLM separately within skeleton/map/tract groups."""

    _require_columns(table, [outcome, *predictors, *groupby])
    if min_n < 2:
        raise ValueError("min_n must be at least 2.")

    rows = []
    grouped = table.groupby(list(groupby), dropna=False)
    for group_key, sub in grouped:
        key_dict = _group_key_dict(groupby, group_key)
        model_cols = list(dict.fromkeys([outcome, *predictors]))
        work = sub.loc[:, model_cols].dropna(axis=0, how="any")
        if len(work) < min_n:
            rows.append(
                {
                    **key_dict,
                    "outcome": outcome,
                    "term": None,
                    "estimate": np.nan,
                    "se": np.nan,
                    "t": np.nan,
                    "df": np.nan,
                    "p": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n": int(len(work)),
                    "rank": np.nan,
                    "status": "insufficient_n",
                }
            )
            continue

        try:
            _, coef = fit_feature_glm(
                work,
                outcomes=[outcome],
                predictors=predictors,
                categorical=categorical,
                add_intercept=add_intercept,
                standardise_numeric=standardise_numeric,
                missing="raise",
                alpha=alpha,
            )
            coef = coef.rename(columns={"contrast": "contrast_name"})
            for _, row in coef.iterrows():
                rows.append(
                    {
                        **key_dict,
                        "outcome": outcome,
                        "term": row["term"],
                        "contrast_name": row["contrast_name"],
                        "estimate": row["estimate"],
                        "se": row["se"],
                        "t": row["t"],
                        "df": row["df"],
                        "p": row["p"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "n": row["n"],
                        "rank": row["rank"],
                        "status": "ok",
                    }
                )
        except Exception as exc:  # noqa: BLE001 - reported in result table
            rows.append(
                {
                    **key_dict,
                    "outcome": outcome,
                    "term": None,
                    "estimate": np.nan,
                    "se": np.nan,
                    "t": np.nan,
                    "df": np.nan,
                    "p": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n": int(len(work)),
                    "rank": np.nan,
                    "status": f"error:{type(exc).__name__}:{exc}",
                }
            )

    return pd.DataFrame.from_records(rows)


def residualise(
    y: ArrayLike,
    design: ArrayLike,
) -> np.ndarray:
    """Return residuals from regressing y on design."""

    result = fit_ols(y, design)
    return result.residuals.squeeze()


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    )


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
