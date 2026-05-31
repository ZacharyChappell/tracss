"""Profile and feature plotting utilities for TraCSS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tracss.core.profiles import ProfileSamples


def plot_profile_samples(
    profiles: ProfileSamples,
    *,
    profile_indices: Sequence[int] | None = None,
    max_profiles: int = 20,
    ax: Axes | None = None,
    title: str | None = None,
    alpha: float = 0.65,
    marker: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot sampled profile curves from a ``ProfileSamples`` object."""

    if max_profiles <= 0:
        raise ValueError("max_profiles must be positive.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1].")

    fig, ax = _get_figure_axes(ax)
    indices = _select_profile_indices(
        n_profiles=profiles.n_profiles,
        requested=profile_indices,
        max_profiles=max_profiles,
    )

    for idx in indices:
        ax.plot(
            profiles.offsets_mm,
            profiles.values[idx],
            alpha=alpha,
            marker=marker,
            label=f"{profiles.skeleton_index[idx]}",
        )

    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel("Scalar value")
    ax.set_title(title or "TraCSS sampled profiles")
    if len(indices) <= 10:
        ax.legend(title="Skeleton index", loc="best")
    return fig, ax


def plot_profile_table(
    profile_table: pd.DataFrame,
    *,
    group_column: str = "skeleton_index",
    offset_column: str = "offset_mm",
    value_column: str = "value",
    select_groups: Sequence[Any] | None = None,
    max_profiles: int = 20,
    ax: Axes | None = None,
    title: str | None = None,
    alpha: float = 0.65,
) -> tuple[Figure, Axes]:
    """Plot long-form profile table rows as profile curves."""

    _require_columns(profile_table, [group_column, offset_column, value_column])
    if max_profiles <= 0:
        raise ValueError("max_profiles must be positive.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1].")

    fig, ax = _get_figure_axes(ax)
    groups = list(pd.unique(profile_table[group_column]))
    if select_groups is not None:
        wanted = set(select_groups)
        groups = [group for group in groups if group in wanted]
    groups = _subsample_sequence(groups, max_items=max_profiles)

    for group in groups:
        sub = profile_table.loc[profile_table[group_column] == group].copy()
        sub = sub.sort_values(offset_column)
        ax.plot(
            sub[offset_column],
            sub[value_column],
            alpha=alpha,
            marker="o",
            label=str(group),
        )

    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel(value_column)
    ax.set_title(title or "TraCSS long-form profiles")
    if len(groups) <= 10:
        ax.legend(title=group_column, loc="best")
    return fig, ax


def plot_mean_profile(
    profile_table: pd.DataFrame,
    *,
    offset_column: str = "offset_mm",
    value_column: str = "value",
    groupby: Sequence[str] | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    show_band: bool = True,
) -> tuple[Figure, Axes]:
    """Plot mean profile and optional standard-error band."""

    _require_columns(profile_table, [offset_column, value_column])
    fig, ax = _get_figure_axes(ax)

    group_cols = list(groupby) if groupby is not None else []
    for col in group_cols:
        _require_columns(profile_table, [col])

    if group_cols:
        grouped_iter = profile_table.groupby(group_cols, dropna=False)
    else:
        grouped_iter = [(None, profile_table)]

    for label, table in grouped_iter:
        summary = (
            table.groupby(offset_column, dropna=False)[value_column]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values(offset_column)
        )
        sem = summary["std"] / np.sqrt(summary["count"].clip(lower=1))
        plot_label = _label_from_group(label)
        ax.plot(summary[offset_column], summary["mean"], marker="o", label=plot_label)
        if show_band:
            lower = summary["mean"] - sem
            upper = summary["mean"] + sem
            ax.fill_between(summary[offset_column], lower, upper, alpha=0.2)

    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel(f"Mean {value_column}")
    ax.set_title(title or "Mean TraCSS profile")
    if group_cols:
        ax.legend(title=", ".join(group_cols), loc="best")
    return fig, ax


def plot_feature_along_skeleton(
    feature_table: pd.DataFrame,
    *,
    feature: str,
    skeleton_index_column: str = "skeleton_index",
    groupby: str | None = "map_name",
    ax: Axes | None = None,
    title: str | None = None,
    marker: str | None = ".",
) -> tuple[Figure, Axes]:
    """Plot a feature as a function of skeleton index."""

    _require_columns(feature_table, [skeleton_index_column, feature])
    fig, ax = _get_figure_axes(ax)

    if groupby is not None and groupby in feature_table.columns:
        for label, sub in feature_table.groupby(groupby, dropna=False):
            sub = sub.sort_values(skeleton_index_column)
            ax.plot(
                sub[skeleton_index_column],
                sub[feature],
                marker=marker,
                label=str(label),
            )
        ax.legend(title=groupby, loc="best")
    else:
        sub = feature_table.sort_values(skeleton_index_column)
        ax.plot(sub[skeleton_index_column], sub[feature], marker=marker)

    ax.set_xlabel("Skeleton index")
    ax.set_ylabel(feature)
    ax.set_title(title or f"{feature} along skeleton")
    return fig, ax


def plot_feature_distribution(
    feature_table: pd.DataFrame,
    *,
    feature: str,
    groupby: str | None = "map_name",
    bins: int = 30,
    ax: Axes | None = None,
    title: str | None = None,
    alpha: float = 0.55,
) -> tuple[Figure, Axes]:
    """Plot a feature-value distribution."""

    _require_columns(feature_table, [feature])
    if bins <= 0:
        raise ValueError("bins must be positive.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1].")

    fig, ax = _get_figure_axes(ax)

    if groupby is not None and groupby in feature_table.columns:
        for label, sub in feature_table.groupby(groupby, dropna=False):
            values = pd.to_numeric(sub[feature], errors="coerce").dropna()
            if not values.empty:
                ax.hist(values, bins=bins, alpha=alpha, label=str(label))
        ax.legend(title=groupby, loc="best")
    else:
        values = pd.to_numeric(feature_table[feature], errors="coerce").dropna()
        ax.hist(values, bins=bins, alpha=alpha)

    ax.set_xlabel(feature)
    ax.set_ylabel("Count")
    ax.set_title(title or f"{feature} distribution")
    return fig, ax


def plot_feature_scatter(
    feature_table: pd.DataFrame,
    *,
    x: str,
    y: str,
    groupby: str | None = "map_name",
    ax: Axes | None = None,
    title: str | None = None,
    alpha: float = 0.75,
) -> tuple[Figure, Axes]:
    """Scatter-plot two feature columns."""

    _require_columns(feature_table, [x, y])
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1].")

    fig, ax = _get_figure_axes(ax)

    if groupby is not None and groupby in feature_table.columns:
        for label, sub in feature_table.groupby(groupby, dropna=False):
            ax.scatter(sub[x], sub[y], alpha=alpha, label=str(label))
        ax.legend(title=groupby, loc="best")
    else:
        ax.scatter(feature_table[x], feature_table[y], alpha=alpha)

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{y} versus {x}")
    return fig, ax


def _get_figure_axes(ax: Axes | None = None) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax_new = plt.subplots()
        return fig, ax_new
    return ax.figure, ax


def _select_profile_indices(
    *,
    n_profiles: int,
    requested: Sequence[int] | None,
    max_profiles: int,
) -> list[int]:
    if n_profiles <= 0:
        raise ValueError("profiles object contains no profiles.")

    if requested is not None:
        indices = [int(idx) for idx in requested]
        bad = [idx for idx in indices if idx < 0 or idx >= n_profiles]
        if bad:
            raise ValueError(f"profile_indices contain out-of-range values: {bad}")
        return indices

    if n_profiles <= max_profiles:
        return list(range(n_profiles))

    return np.linspace(0, n_profiles - 1, max_profiles).round().astype(int).tolist()


def _subsample_sequence(values: Sequence[Any], *, max_items: int) -> list[Any]:
    if len(values) <= max_items:
        return list(values)
    indices = np.linspace(0, len(values) - 1, max_items).round().astype(int)
    return [values[int(idx)] for idx in indices]


def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in table.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _label_from_group(label: Any) -> str | None:
    if label is None:
        return None
    if isinstance(label, tuple):
        return ", ".join(str(item) for item in label)
    return str(label)
