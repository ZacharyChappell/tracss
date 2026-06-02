"""Run TraCSS sampling-radius and step-size sensitivity validation."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from tracss.config import feature_config_from_dict, load_config
from tracss.io import write_json, write_table
from tracss.workflows import SyntheticValidationConfig, run_synthetic_validation
from validation.synthetic.scripts.run_synthetic_grid import build_validation_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TraCSS sampling sensitivity.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "sampling_sensitivity")

    output_root = Path(args.output_root or section["output_root"])
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)
    radii = [float(x) for x in section.get("sampling_radius_mm", [5.0])]
    steps = [float(x) for x in section.get("sampling_step_mm", [1.0])]

    base_config = dict(section.get("validation_config", {}))
    feature_config = feature_config_from_dict(base_config.pop("feature_config", None))
    base_config.pop("write_outputs", None)
    base_config.pop("sampling_radius_mm", None)
    base_config.pop("sampling_step_mm", None)

    case_frames = []
    feature_frames = []
    for radius in radii:
        for step in steps:
            cfg = SyntheticValidationConfig(
                **base_config,
                sampling_radius_mm=radius,
                sampling_step_mm=step,
                write_outputs=False,
                feature_config=feature_config,
            )
            result = run_synthetic_validation(
                cases,
                output_root=None,
                config=cfg,
                overwrite=overwrite,
            )
            run_label = f"r{radius:g}_step{step:g}"

            case_table = result.case_table.copy()
            case_table.insert(0, "sampling_run", run_label)
            case_table.insert(1, "sampling_radius_mm", radius)
            case_table.insert(2, "sampling_step_mm", step)
            case_frames.append(case_table)

            features = result.feature_table.copy()
            features.insert(0, "sampling_run", run_label)
            features.insert(1, "sampling_radius_mm", radius)
            features.insert(2, "sampling_step_mm", step)
            feature_frames.append(features)

    case_metrics = pd.concat(case_frames, axis=0, ignore_index=True)
    features = pd.concat(feature_frames, axis=0, ignore_index=True)
    summary = summarise_sampling(case_metrics, features)

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(
        case_metrics, tables_dir / "sampling_case_metrics.tsv", overwrite=overwrite
    )
    write_table(features, tables_dir / "sampling_features.tsv", overwrite=overwrite)
    write_table(summary, tables_dir / "sampling_summary.tsv", overwrite=overwrite)

    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "sampling_radius_mm": radii,
            "sampling_step_mm": steps,
            "base_validation_config": base_config,
            "feature_config": asdict(feature_config),
        },
        metadata_dir / "sampling_sensitivity_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote sampling sensitivity outputs to: {output_root}")
    print(summary.head().to_string(index=False))
    return 0


def summarise_sampling(
    case_metrics: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    metric_cols = [
        col
        for col in (
            "centre_mae",
            "left_edge_mae",
            "right_edge_mae",
            "mean_profile_width_mm",
            "mean_valid_fraction",
            "qc_pass_fraction",
        )
        if col in case_metrics.columns
    ]
    case_summary = (
        case_metrics.groupby(["sampling_radius_mm", "sampling_step_mm"], dropna=False)[
            metric_cols
        ]
        .mean()
        .reset_index()
    )

    feature_summary = (
        features.groupby(["sampling_radius_mm", "sampling_step_mm"], dropna=False)
        .agg(
            n_feature_rows=("qc_pass", "size"),
            feature_qc_pass_fraction=("qc_pass", "mean"),
            feature_mean_valid_fraction=("valid_fraction", "mean"),
        )
        .reset_index()
    )

    return case_summary.merge(
        feature_summary,
        on=["sampling_radius_mm", "sampling_step_mm"],
        how="outer",
    )


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
