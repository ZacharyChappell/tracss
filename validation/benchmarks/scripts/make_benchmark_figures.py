"""Create benchmark-comparator figures for TraCSS validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from tracss.io import read_table

DEFAULT_METRICS = (
    "mean_absolute_error",
    "median_absolute_error",
    "max_absolute_error",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create TraCSS benchmark-comparator figures."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Benchmark output root containing tables/benchmark_error_summary.tsv.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", nargs="+", default=["png"])
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = root / "tables" / "benchmark_error_summary.tsv"
    errors_path = root / "tables" / "benchmark_errors.tsv"
    estimates_path = root / "tables" / "benchmark_estimates.tsv"

    summary = read_table(summary_path)
    errors = read_table(errors_path) if errors_path.exists() else pd.DataFrame()
    estimates = (
        read_table(estimates_path) if estimates_path.exists() else pd.DataFrame()
    )

    figures = []
    for metric in DEFAULT_METRICS:
        if metric in summary.columns:
            figures.append(
                (
                    f"benchmark_{metric}_by_method",
                    plot_error_metric_by_method(summary, metric=metric),
                )
            )

    if {"method", "benchmark_feature", "mean_absolute_error"}.issubset(summary.columns):
        figures.append(
            (
                "benchmark_mae_by_method_and_feature",
                plot_error_heatmap(
                    summary,
                    value_column="mean_absolute_error",
                ),
            )
        )

    if {"method", "case", "absolute_error"}.issubset(errors.columns):
        figures.append(
            (
                "benchmark_error_distribution",
                plot_error_distribution(errors),
            )
        )

    if {"method", "benchmark_feature", "benchmark_estimate"}.issubset(
        estimates.columns
    ):
        figures.append(
            (
                "benchmark_estimate_distribution",
                plot_estimate_distribution(estimates),
            )
        )

    written = []
    for stem, fig in figures:
        written.extend(
            save_figure(
                fig,
                output_dir=output_dir,
                stem=stem,
                formats=args.formats,
                overwrite=args.overwrite,
            )
        )
        plt.close(fig)

    print(f"Wrote {len(written)} benchmark figure file(s) to: {output_dir}")
    return 0


def plot_error_metric_by_method(summary: pd.DataFrame, *, metric: str):
    work = summary.dropna(subset=[metric]).copy()
    if work.empty:
        raise ValueError(f"No finite values found for {metric!r}.")

    grouped = work.groupby("method", dropna=False)[metric].mean().sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(grouped.index.astype(str), grouped.values)
    ax.set_xlabel("Benchmark method")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Benchmark comparator {metric.replace('_', ' ')}")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig


def plot_error_heatmap(summary: pd.DataFrame, *, value_column: str):
    pivot = (
        summary.groupby(["method", "benchmark_feature"], dropna=False)[value_column]
        .mean()
        .reset_index()
        .pivot(index="method", columns="benchmark_feature", values=value_column)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto")
    fig.colorbar(image, ax=ax, label=value_column.replace("_", " "))
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns.astype(str), rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index.astype(str))
    ax.set_title("Benchmark error by method and feature")
    fig.tight_layout()
    return fig


def plot_error_distribution(errors: pd.DataFrame):
    work = errors.dropna(subset=["absolute_error"]).copy()
    methods = list(work["method"].dropna().unique())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [
        pd.to_numeric(work.loc[work["method"] == method, "absolute_error"])
        .dropna()
        .to_numpy()
        for method in methods
    ]
    ax.boxplot(data, tick_labels=methods, showfliers=False)
    ax.set_xlabel("Benchmark method")
    ax.set_ylabel("absolute error")
    ax.set_title("Benchmark absolute-error distribution")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig


def plot_estimate_distribution(estimates: pd.DataFrame):
    work = estimates.dropna(subset=["benchmark_estimate"]).copy()
    methods = list(work["method"].dropna().unique())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [
        pd.to_numeric(work.loc[work["method"] == method, "benchmark_estimate"])
        .dropna()
        .to_numpy()
        for method in methods
    ]
    ax.boxplot(data, tick_labels=methods, showfliers=False)
    ax.set_xlabel("Benchmark method")
    ax.set_ylabel("benchmark estimate")
    ax.set_title("Benchmark estimate distribution")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig


def save_figure(
    fig,
    *,
    output_dir: Path,
    stem: str,
    formats: list[str],
    overwrite: bool,
) -> list[Path]:
    paths = []
    for fmt in formats:
        clean_fmt = fmt.lower().lstrip(".")
        path = output_dir / f"{stem}.{clean_fmt}"
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite figure: {path}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    return paths


if __name__ == "__main__":
    raise SystemExit(main())
