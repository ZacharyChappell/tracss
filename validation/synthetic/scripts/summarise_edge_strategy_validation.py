"""Summarise TraCSS edge-strategy validation outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tracss.io import read_table, write_table

SUMMARY_METRICS = (
    "centre_value_mae",
    "left_edge_offset_mm_mae",
    "right_edge_offset_mm_mae",
    "left_edge_value_mae",
    "right_edge_value_mae",
    "profile_width_mm_mae",
    "signed_gradient_mae",
    "absolute_gradient_mae",
    "asymmetry_mae",
    "qc_pass_fraction",
    "edge_status_ok_fraction",
    "mean_valid_fraction",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarise TraCSS edge-strategy validation results."
    )
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    out_dir = Path(args.output_dir) if args.output_dir else root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    errors = read_table(root / "tables" / "edge_feature_errors.tsv")
    summary = read_table(root / "tables" / "edge_error_summary.tsv")

    by_strategy = aggregate_summary(
        summary,
        groupby=[
            "edge_strategy_run",
            "run_edge_strategy",
            "run_edge_threshold_fraction",
        ],
    )
    by_strategy_profile = aggregate_summary(
        summary,
        groupby=[
            "edge_strategy_run",
            "run_edge_strategy",
            "run_edge_threshold_fraction",
            "profile_kind",
        ],
    )
    by_strategy_perturbation = aggregate_summary(
        summary,
        groupby=[
            "edge_strategy_run",
            "run_edge_strategy",
            "run_edge_threshold_fraction",
            "noise_sigma",
            "shift_i_vox",
            "shift_j_vox",
            "shift_k_vox",
        ],
    )
    failure_reasons = summarise_failure_reasons(errors)

    write_table(
        by_strategy,
        out_dir / "edge_summary_by_strategy.tsv",
        overwrite=args.overwrite,
    )
    write_table(
        by_strategy_profile,
        out_dir / "edge_summary_by_strategy_and_profile.tsv",
        overwrite=args.overwrite,
    )
    write_table(
        by_strategy_perturbation,
        out_dir / "edge_summary_by_strategy_and_perturbation.tsv",
        overwrite=args.overwrite,
    )
    write_table(
        failure_reasons,
        out_dir / "edge_failure_reasons.tsv",
        overwrite=args.overwrite,
    )

    print(f"Wrote edge-strategy summaries to: {out_dir}")
    return 0


def aggregate_summary(summary: pd.DataFrame, *, groupby: list[str]) -> pd.DataFrame:
    """Aggregate condition-level edge summaries."""

    group_cols = [col for col in groupby if col in summary.columns]
    metric_cols = [col for col in SUMMARY_METRICS if col in summary.columns]

    if not metric_cols:
        raise ValueError("No recognised summary metrics found.")

    out = (
        summary.groupby(group_cols, dropna=False)[metric_cols]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    out.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple)
        else str(col)
        for col in out.columns
    ]
    return out


def summarise_failure_reasons(errors: pd.DataFrame) -> pd.DataFrame:
    """Summarise edge status and QC failure reasons."""

    group_cols = [
        col
        for col in (
            "edge_strategy_run",
            "run_edge_strategy",
            "run_edge_threshold_fraction",
            "edge_status",
            "qc_reason",
        )
        if col in errors.columns
    ]
    if not group_cols:
        raise ValueError("No failure-reason columns found.")

    return (
        errors.groupby(group_cols, dropna=False)
        .size()
        .reset_index(name="n_feature_rows")
        .sort_values("n_feature_rows", ascending=False)
    )


if __name__ == "__main__":
    raise SystemExit(main())
