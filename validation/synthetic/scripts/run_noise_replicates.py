"""Run seed-replicated noise robustness validation for TraCSS."""

# ruff: noqa: E402


from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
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
    parser = argparse.ArgumentParser(description="Run TraCSS noise replicates.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "noise_replicates")

    output_root = Path(args.output_root or section["output_root"])
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    n_replicates = int(section.get("n_replicates", 20))
    seed = int(section.get("seed", 0))
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive.")

    base_cases = build_validation_cases(section)
    cases = []
    case_meta = []
    for base_idx, case in enumerate(base_cases):
        for replicate in range(n_replicates):
            replicate_seed = seed + 100000 * base_idx + replicate
            replicate_name = f"{case.name}__rep{replicate:03d}"
            cases.append(
                replace(
                    case,
                    name=replicate_name,
                    seed=replicate_seed,
                )
            )
            case_meta.append(
                {
                    "case": replicate_name,
                    "base_case": case.name,
                    "replicate": replicate,
                    "replicate_seed": replicate_seed,
                    "noise_sigma_design": case.noise_sigma,
                    "shift_i_vox_design": case.shift_voxels[0],
                    "shift_j_vox_design": case.shift_voxels[1],
                    "shift_k_vox_design": case.shift_voxels[2],
                    "phantom_kind_design": case.phantom_config.kind,
                    "radius_mm_design": case.phantom_config.radius_mm,
                    "profile_kind_design": case.phantom_config.profile.kind,
                }
            )

    validation_config = validation_config_from_section(section)
    result = run_synthetic_validation(
        cases,
        output_root=None,
        config=validation_config,
        overwrite=overwrite,
    )

    meta = pd.DataFrame.from_records(case_meta)
    case_metrics = result.case_table.merge(meta, on="case", how="left")
    features = result.feature_table.merge(meta, on="case", how="left")
    summary = summarise_noise(case_metrics)

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(meta, tables_dir / "noise_case_manifest.tsv", overwrite=overwrite)
    write_table(
        case_metrics, tables_dir / "noise_case_metrics.tsv", overwrite=overwrite
    )
    write_table(features, tables_dir / "noise_features.tsv", overwrite=overwrite)
    write_table(summary, tables_dir / "noise_summary.tsv", overwrite=overwrite)

    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_base_cases": len(base_cases),
            "n_replicates": n_replicates,
            "n_total_cases": len(cases),
            "validation_config": asdict(validation_config),
        },
        metadata_dir / "noise_replicates_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote noise-replicate outputs to: {output_root}")
    print(summary.head().to_string(index=False))
    return 0


def validation_config_from_section(
    section: dict[str, Any],
) -> SyntheticValidationConfig:
    raw = dict(section.get("validation_config", {}))
    feature_config = feature_config_from_dict(raw.pop("feature_config", None))
    raw.pop("write_outputs", None)
    return SyntheticValidationConfig(
        **raw,
        write_outputs=False,
        feature_config=feature_config,
    )


def summarise_noise(case_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = [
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
    group_cols = [
        "phantom_kind_design",
        "profile_kind_design",
        "noise_sigma_design",
    ]
    out = (
        case_metrics.groupby(group_cols, dropna=False)[metrics]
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


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
