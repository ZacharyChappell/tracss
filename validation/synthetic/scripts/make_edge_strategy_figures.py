"""Create standard edge-strategy validation figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from tracss.io import read_table

PLOT_METRICS = (
    "left_edge_offset_mm_mae",
    "right_edge_offset_mm_mae",
    "left_edge_value_mae",
    "right_edge_value_mae",
    "profile_width_mm_mae",
    "asymmetry_mae",
    "qc_pass_fraction",
    "edge_status_ok_fraction",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Make edge-strategy validation figures."
    )
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", nargs="+", default=["png"])
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    out_dir = Path(args.output_dir) if args.output_dir else root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = read_table(root / "tables" / "edge_error_summary.tsv")

    figures = []
    for metric in PLOT_METRICS:
        if metric in summary.columns:
            figures.append(
                (
                    f"edge_strategy_{metric}",
                    plot_metric_by_strategy(summary, metric=metric),
                )
            )

    if {"profile_kind", "edge_strategy_run", "left_edge_offset_mm_mae"}.issubset(
        summary.columns
    ):
        figures.append(
            (
                "edge_offset_mae_by_profile",
                plot_metric_by_strategy_and_profile(
                    summary,
                    metric="left_edge_offset_mm_mae",
                ),
            )
        )

    written = []
    for stem, fig in figures:
        written.extend(
            save_figure(
                fig,
                output_dir=out_dir,
                stem=stem,
                formats=args.formats,
                overwrite=args.overwrite,
            )
        )
        plt.close(fig)

    print(f"Wrote {len(written)} edge-strategy figure file(s) to: {out_dir}")
    return 0


def plot_metric_by_strategy(summary: pd.DataFrame, *, metric: str):
    """Bar plot of one metric by edge strategy."""

    grouped = (
        summary.groupby("edge_strategy_run", dropna=False)[metric].mean().sort_values()
    )

    fig, ax = plt.subplots()
    ax.bar(grouped.index.astype(str), grouped.values)
    ax.set_xlabel("Edge strategy")
    ax.set_ylabel(metric)
    ax.set_title(f"Edge-strategy validation: {metric}")
    ax.tick_params(axis="x", labelrotation=45)
    return fig


def plot_metric_by_strategy_and_profile(summary: pd.DataFrame, *, metric: str):
    """Grouped line plot of one metric by strategy and profile type."""

    pivot = (
        summary.groupby(["profile_kind", "edge_strategy_run"], dropna=False)[metric]
        .mean()
        .reset_index()
        .pivot(index="profile_kind", columns="edge_strategy_run", values=metric)
    )

    fig, ax = plt.subplots()
    pivot.plot(marker="o", ax=ax)
    ax.set_xlabel("Profile kind")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by profile and edge strategy")
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(title="Edge strategy", loc="best")
    return fig


def save_figure(
    fig,
    *,
    output_dir: Path,
    stem: str,
    formats: list[str],
    overwrite: bool,
) -> list[Path]:
    """Save one figure in one or more formats."""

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
