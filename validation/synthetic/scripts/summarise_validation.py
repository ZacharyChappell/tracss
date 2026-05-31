"""Summarise TraCSS synthetic-validation outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tracss.io import read_table, write_table
from tracss.stats import summarise_features, summarise_sensitivity

DEFAULT_METRICS = (
    "qc_pass_fraction",
    "centre_mae",
    "left_edge_mae",
    "right_edge_mae",
    "mean_profile_width_mm",
    "mean_valid_fraction",
)

DEFAULT_FEATURES = (
    "centre_value",
    "left_edge_value",
    "right_edge_value",
    "profile_width_mm",
    "signed_gradient",
    "absolute_gradient",
    "asymmetry",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarise TraCSS synthetic-validation tables."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Synthetic-validation output root.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override summary output directory.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    case_metrics = read_table(root / "tables" / "case_metrics.tsv")
    features = read_table(root / "tables" / "features.tsv")

    metric_columns = [col for col in DEFAULT_METRICS if col in case_metrics.columns]
    parameter_columns = [
        col
        for col in (
            "phantom_kind",
            "noise_sigma",
            "shift_i_vox",
            "shift_j_vox",
            "shift_k_vox",
        )
        if col in case_metrics.columns
    ]

    metric_summary = summarise_sensitivity(
        case_metrics,
        parameter_columns=parameter_columns,
        metric_columns=metric_columns,
    )
    write_table(
        metric_summary,
        output_dir / "case_metric_summary.tsv",
        overwrite=args.overwrite,
    )

    feature_columns = [col for col in DEFAULT_FEATURES if col in features.columns]
    feature_summary = summarise_features(
        features,
        columns=feature_columns,
        groupby=["case", "phantom_kind", "map_name"],
        require_qc_pass=True,
    )
    write_table(
        feature_summary,
        output_dir / "feature_summary.tsv",
        overwrite=args.overwrite,
    )

    qc_summary = make_qc_summary(features)
    write_table(
        qc_summary,
        output_dir / "qc_summary_by_case.tsv",
        overwrite=args.overwrite,
    )

    print(f"Wrote validation summaries to: {output_dir}")
    return 0


def make_qc_summary(features: pd.DataFrame) -> pd.DataFrame:
    """Summarise feature-table QC by case."""

    group_cols = [
        col for col in ("case", "phantom_kind", "map_name") if col in features
    ]
    if not group_cols:
        group_cols = ["case"]

    work = features.copy()
    if "qc_pass" not in work.columns:
        work["qc_pass"] = True
    if "valid_fraction" not in work.columns:
        work["valid_fraction"] = pd.NA

    summary = (
        work.groupby(group_cols, dropna=False)
        .agg(
            n_feature_rows=("qc_pass", "size"),
            qc_pass_fraction=("qc_pass", "mean"),
            mean_valid_fraction=("valid_fraction", "mean"),
        )
        .reset_index()
    )
    summary["qc_fail_fraction"] = 1.0 - summary["qc_pass_fraction"]
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
