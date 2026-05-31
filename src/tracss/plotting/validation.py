"""Synthetic-validation plotting utilities for TraCSS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_validation_case_metric(
    case_table: pd.DataFrame,
    *,
    metric: str,
    case_column: str = "case",
    group_column: str | None = "phantom_kind",
    ax: Axes | None = None,
    title: str | None = None,
    rotate_labels: bool = True,
) -> tuple[Figure, Axes]:
    """Plot one metric across synthetic validation cases."""

    _require_columns(case_table, [case_column, metric])
    fig, ax = _get_figure_axes(ax)

    if group_column is not None and group_column in case_table.columns:
        for label, sub in case_table.groupby(group_column, dropna=False):
            ax.scatter(sub[case_column].astype(str), sub[metric], label=str(label))
        ax.legend(title=group_column, loc="best")
    else:
        ax.scatter(case_table[case_column].astype(str), case_table[metric])

    ax.set_xlabel("Validation case")
    ax.set_ylabel(metric)
    ax.set_title(title or f"Synthetic validation: {metric}")
    if rotate_labels:
        ax.tick_params(axis="x", labelrotation=45)
    return fig, ax


def plot_validation_metric_bars(
    case_table: pd.DataFrame,
    *,
    metrics: Sequence[str],
    case_column: str = "case",
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot multiple validation metrics as grouped bars by case."""

    _require_columns(case_table, [case_column, *metrics])
    if not metrics:
        raise ValueError("metrics must contain at least one metric column.")

    fig, ax = _get_figure_axes(ax)

    cases = case_table[case_column].astype(str).to_numpy()
    x = np.arange(len(cases), dtype=float)
    width = 0.8 / len(metrics)

    for idx, metric in enumerate(metrics):
        offset = (idx - (len(metrics) - 1) / 2.0) * width
        ax.bar(x + offset, case_table[metric].astype(float), width=width, label=metric)

    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=45, ha="right")
    ax.set_ylabel("Metric value")
    ax.set_title(title or "Synthetic validation metrics")
    ax.legend(loc="best")
    return fig, ax


def plot_feature_recovery(
    feature_table: pd.DataFrame,
    *,
    feature: str,
    expected: float | str,
    case_column: str = "case",
    ax: Axes | None = None,
    title: str | None = None,
    jitter: float = 0.08,
    alpha: float = 0.55,
) -> tuple[Figure, Axes]:
    """Plot feature values against a known expected value."""

    _require_columns(feature_table, [case_column, feature])
    if jitter < 0 or not np.isfinite(jitter):
        raise ValueError("jitter must be finite and non-negative.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1].")

    fig, ax = _get_figure_axes(ax)
    cases = list(pd.unique(feature_table[case_column]))
    case_to_x = {case: idx for idx, case in enumerate(cases)}

    for case, sub in feature_table.groupby(case_column, dropna=False):
        x = np.full(len(sub), case_to_x[case], dtype=float)
        if jitter > 0:
            x = x + np.linspace(-jitter, jitter, len(sub))
        ax.scatter(x, sub[feature], alpha=alpha)

    expected_by_case = _expected_values_by_case(
        feature_table,
        expected=expected,
        case_column=case_column,
        cases=cases,
    )
    ax.scatter(
        np.arange(len(cases), dtype=float),
        expected_by_case,
        marker="_",
        s=180.0,
        label="Expected",
    )

    ax.set_xticks(np.arange(len(cases), dtype=float))
    ax.set_xticklabels([str(case) for case in cases], rotation=45, ha="right")
    ax.set_ylabel(feature)
    ax.set_title(title or f"Feature recovery: {feature}")
    ax.legend(loc="best")
    return fig, ax


def plot_validation_profile_summary(
    profile_table: pd.DataFrame,
    *,
    case_column: str = "case",
    offset_column: str = "offset_mm",
    value_column: str = "value",
    select_cases: Sequence[Any] | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    show_band: bool = True,
) -> tuple[Figure, Axes]:
    """Plot mean profile by validation case."""

    _require_columns(profile_table, [case_column, offset_column, value_column])
    fig, ax = _get_figure_axes(ax)

    table = profile_table.copy()
    if select_cases is not None:
        wanted = set(select_cases)
        table = table.loc[table[case_column].isin(wanted)].copy()

    for case, sub in table.groupby(case_column, dropna=False):
        summary = (
            sub.groupby(offset_column, dropna=False)[value_column]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(offset_column)
        )
        sem = summary["std"] / np.sqrt(summary["count"].clip(lower=1))
        ax.plot(summary[offset_column], summary["mean"], marker="o", label=str(case))
        if show_band:
            ax.fill_between(
                summary[offset_column],
                summary["mean"] - sem,
                summary["mean"] + sem,
                alpha=0.2,
            )

    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel(f"Mean {value_column}")
    ax.set_title(title or "Synthetic validation profile summary")
    ax.legend(title=case_column, loc="best")
    return fig, ax


def plot_noise_or_shift_sweep(
    case_table: pd.DataFrame,
    *,
    x: str,
    y: str,
    group_column: str | None = "phantom_kind",
    ax: Axes | None = None,
    title: str | None = None,
    marker: str | None = "o",
) -> tuple[Figure, Axes]:
    """Plot validation metric against a perturbation variable."""

    _require_columns(case_table, [x, y])
    fig, ax = _get_figure_axes(ax)

    if group_column is not None and group_column in case_table.columns:
        for label, sub in case_table.groupby(group_column, dropna=False):
            sub = sub.sort_values(x)
            ax.plot(sub[x], sub[y], marker=marker, label=str(label))
        ax.legend(title=group_column, loc="best")
    else:
        sub = case_table.sort_values(x)
        ax.plot(sub[x], sub[y], marker=marker)

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{y} versus {x}")
    return fig, ax


def _expected_values_by_case(
    feature_table: pd.DataFrame,
    *,
    expected: float | str,
    case_column: str,
    cases: Sequence[Any],
) -> np.ndarray:
    if isinstance(expected, str):
        _require_columns(feature_table, [expected])
        values = []
        for case in cases:
            sub = feature_table.loc[feature_table[case_column] == case, expected]
            values.append(float(pd.to_numeric(sub, errors="coerce").dropna().mean()))
        return np.asarray(values, dtype=float)

    value = float(expected)
    if not np.isfinite(value):
        raise ValueError("expected must be finite when provided as a scalar.")
    return np.full(len(cases), value, dtype=float)


def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in table.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _get_figure_axes(ax: Axes | None = None) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax_new = plt.subplots()
        return fig, ax_new
    return ax.figure, ax
