"""Create standard synthetic-validation figures for TraCSS."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tracss.io import read_table
from tracss.plotting import (
    plot_feature_recovery,
    plot_validation_case_metric,
    plot_validation_metric_bars,
    plot_validation_profile_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create standard TraCSS synthetic-validation figures."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Synthetic-validation output root.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override figure output directory.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png"],
        help="Figure formats to write, e.g. png pdf svg.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    case_metrics = read_table(root / "tables" / "case_metrics.tsv")
    features = read_table(root / "tables" / "features.tsv")
    profiles = read_table(root / "tables" / "profiles.tsv")

    figures = []

    metric_cols = [
        col
        for col in (
            "centre_mae",
            "left_edge_mae",
            "right_edge_mae",
            "mean_valid_fraction",
        )
        if col in case_metrics.columns
    ]
    if metric_cols:
        figures.append(
            (
                "validation_metric_bars",
                plot_validation_metric_bars(case_metrics, metrics=metric_cols),
            )
        )

    for metric in ("centre_mae", "left_edge_mae", "right_edge_mae", "qc_pass_fraction"):
        if metric in case_metrics.columns:
            figures.append(
                (
                    f"case_metric_{metric}",
                    plot_validation_case_metric(case_metrics, metric=metric),
                )
            )

    if "centre_value" in features.columns:
        figures.append(
            (
                "feature_recovery_centre_value",
                plot_feature_recovery(
                    features,
                    feature="centre_value",
                    expected=1.0,
                ),
            )
        )

    if {"case", "offset_mm", "value"}.issubset(profiles.columns):
        figures.append(
            (
                "profile_summary_by_case",
                plot_validation_profile_summary(profiles),
            )
        )

    written = []
    for stem, (fig, _) in figures:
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

    print(f"Wrote {len(written)} figure file(s) to: {output_dir}")
    return 0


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
