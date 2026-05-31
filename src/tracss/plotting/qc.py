"""QC plotting utilities for TraCSS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tracss.qc import SubjectQCReport


def plot_qc_flag_fractions(
    flag_summary: pd.DataFrame,
    *,
    flag_column: str = "flag",
    fraction_column: str = "fraction",
    ax: Axes | None = None,
    title: str | None = None,
    rotate_labels: bool = True,
) -> tuple[Figure, Axes]:
    """Plot skeleton or voxelwise QC flag fractions."""

    _require_columns(flag_summary, [flag_column, fraction_column])
    fig, ax = _get_figure_axes(ax)

    summary = flag_summary.sort_values(fraction_column, ascending=False)
    ax.bar(summary[flag_column].astype(str), summary[fraction_column].astype(float))
    ax.set_ylabel("Fraction")
    ax.set_ylim(0.0, max(1.0, float(summary[fraction_column].max()) * 1.1))
    ax.set_title(title or "QC flag fractions")
    if rotate_labels:
        ax.tick_params(axis="x", labelrotation=45)
    return fig, ax


def plot_feature_qc_fractions(
    feature_qc_table: pd.DataFrame,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    include_any_failure: bool = True,
) -> tuple[Figure, Axes]:
    """Plot fractions of boolean feature-level QC flags."""

    if not isinstance(feature_qc_table, pd.DataFrame):
        raise TypeError("feature_qc_table must be a pandas DataFrame.")

    qc_columns = [
        col
        for col in feature_qc_table.columns
        if col.startswith("qc_") and feature_qc_table[col].dtype == bool
    ]
    if not include_any_failure:
        qc_columns = [col for col in qc_columns if col != "qc_any_failure"]
    if not qc_columns:
        raise ValueError("No boolean qc_* columns found in feature_qc_table.")

    fractions = feature_qc_table[qc_columns].mean().sort_values(ascending=False)

    fig, ax = _get_figure_axes(ax)
    ax.bar(fractions.index.astype(str), fractions.values.astype(float))
    ax.set_ylabel("Fraction of feature rows")
    ax.set_ylim(0.0, max(1.0, float(fractions.max()) * 1.1))
    ax.set_title(title or "Feature QC failure fractions")
    ax.tick_params(axis="x", labelrotation=45)
    return fig, ax


def plot_profile_qc_summary(
    profile_qc_table: pd.DataFrame,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    bins: int = 30,
) -> tuple[Figure, Axes]:
    """Plot profile valid-fraction distribution."""

    _require_columns(profile_qc_table, ["valid_fraction"])
    if bins <= 0:
        raise ValueError("bins must be positive.")

    fig, ax = _get_figure_axes(ax)
    values = pd.to_numeric(profile_qc_table["valid_fraction"], errors="coerce").dropna()
    ax.hist(values, bins=bins)
    ax.set_xlabel("Valid profile fraction")
    ax.set_ylabel("Count")
    ax.set_title(title or "Profile-validity distribution")
    return fig, ax


def plot_qc_report_summary(
    report: SubjectQCReport | dict[str, Any],
    *,
    keys: Sequence[str] | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot selected numeric summary metrics from a subject QC report."""

    summary = report.summary if isinstance(report, SubjectQCReport) else report
    if not isinstance(summary, dict):
        raise TypeError("report must be a SubjectQCReport or summary dictionary.")

    if keys is None:
        keys = [
            key
            for key, value in summary.items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and "fraction" in key
        ]

    values = []
    labels = []
    for key in keys:
        value = summary.get(key)
        if isinstance(value, (int, float, np.integer, np.floating)):
            value_float = float(value)
            if np.isfinite(value_float):
                labels.append(key)
                values.append(value_float)

    if not labels:
        raise ValueError("No finite numeric QC summary values selected.")

    fig, ax = _get_figure_axes(ax)
    ax.bar(labels, values)
    ax.set_ylabel("Value")
    ax.set_title(title or "QC report summary")
    ax.tick_params(axis="x", labelrotation=45)
    return fig, ax


def plot_qc_issue_counts(
    report: SubjectQCReport,
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot counts of QC issues by severity."""

    severities = [issue.severity for issue in report.issues]
    if not severities:
        severities = ["none"]

    counts = pd.Series(severities).value_counts().sort_index()

    fig, ax = _get_figure_axes(ax)
    ax.bar(counts.index.astype(str), counts.values.astype(int))
    ax.set_ylabel("Number of issues")
    ax.set_title(title or "QC issue counts")
    return fig, ax


def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in table.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _get_figure_axes(ax: Axes | None = None) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax_new = plt.subplots()
        return fig, ax_new
    return ax.figure, ax
