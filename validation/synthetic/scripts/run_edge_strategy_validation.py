"""Run edge-strategy validation for TraCSS synthetic phantoms.

This analysis compares operational profile-edge definitions:

- valid_extent;
- gradient_peak;
- threshold_crossing;
- half_max.

The reference target is not a hand-waved anatomical boundary but is detector-specific.
For each case and strategy, the reference edge is produced by applying the same
 profile-edge detector to the clean analytic scalar profile sampled on the same offset
 grid.

This tests how robustly each strategy recovers its own defined estimand under curvature,
width variation, crossings, noise, and misregistration.
It should not be interpreted as proof that the detected edge is an anatomical tract
 boundary!

"""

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

import numpy as np
import pandas as pd

from tracss.config import load_config
from tracss.core import FeatureExtractionConfig, make_offsets_mm
from tracss.core.edges import detect_profile_edges, interpolate_profile_centre
from tracss.io import write_json, write_table
from tracss.synthetic import ScalarProfile
from tracss.workflows import SyntheticValidationConfig, run_synthetic_validation
from validation.synthetic.scripts.run_synthetic_grid import (  # noqa: E402
    build_validation_cases,
    case_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run TraCSS synthetic edge-strategy validation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run edge-strategy validation."""

    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "edge_strategy_validation")

    output_root = Path(args.output_root or section["output_root"])
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)
    if not cases:
        raise ValueError("No validation cases were produced.")

    strategy_specs = expand_strategy_specs(section.get("strategies"))
    base_validation_config = dict(section.get("validation_config", {}))
    base_feature_config = dict(base_validation_config.pop("feature_config", {}) or {})
    base_validation_config.pop("write_outputs", None)
    base_validation_config.pop("write_outputs", None)

    case_manifest_table = case_manifest(cases)
    oracle_tables = []
    case_metric_frames = []
    feature_frames = []
    profile_frames = []

    for strategy_name, threshold_fraction in strategy_specs:
        feature_config = FeatureExtractionConfig(
            **{
                **base_feature_config,
                "edge_strategy": strategy_name,
                "edge_threshold_fraction": threshold_fraction,
            }
        )
        validation_config = SyntheticValidationConfig(
            **base_validation_config,
            feature_config=feature_config,
            write_outputs=False,
        )

        result = run_synthetic_validation(
            cases,
            config=validation_config,
            output_root=None,
            overwrite=overwrite,
        )

        run_label = make_strategy_run_label(strategy_name, threshold_fraction)

        case_table = result.case_table.copy()
        case_table.insert(0, "edge_strategy_run", run_label)
        case_table.insert(1, "run_edge_strategy", strategy_name)
        case_table.insert(2, "run_edge_threshold_fraction", threshold_fraction)
        case_metric_frames.append(case_table)

        features = result.feature_table.copy()
        features.insert(0, "edge_strategy_run", run_label)
        features.insert(1, "run_edge_strategy", strategy_name)
        features.insert(2, "run_edge_threshold_fraction", threshold_fraction)
        feature_frames.append(features)

        profiles = result.profile_table.copy()
        profiles.insert(0, "edge_strategy_run", run_label)
        profiles.insert(1, "run_edge_strategy", strategy_name)
        profiles.insert(2, "run_edge_threshold_fraction", threshold_fraction)
        profile_frames.append(profiles)

        oracle = make_oracle_table(
            cases=cases,
            sampling_radius_mm=validation_config.sampling_radius_mm,
            sampling_step_mm=validation_config.sampling_step_mm,
            edge_strategy=strategy_name,
            threshold_fraction=threshold_fraction,
            edge_strategy_run=run_label,
        )
        oracle_tables.append(oracle)

    case_metrics = pd.concat(case_metric_frames, axis=0, ignore_index=True)
    features = pd.concat(feature_frames, axis=0, ignore_index=True)
    profiles = pd.concat(profile_frames, axis=0, ignore_index=True)
    oracle = pd.concat(oracle_tables, axis=0, ignore_index=True)

    feature_errors = add_oracle_errors(features, oracle)
    error_summary = summarise_edge_errors(feature_errors)

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(
        case_manifest_table, tables_dir / "case_manifest.tsv", overwrite=overwrite
    )
    write_table(case_metrics, tables_dir / "edge_case_metrics.tsv", overwrite=overwrite)
    write_table(features, tables_dir / "edge_features.tsv", overwrite=overwrite)
    write_table(profiles, tables_dir / "edge_profiles.tsv", overwrite=overwrite)
    write_table(oracle, tables_dir / "edge_oracle_values.tsv", overwrite=overwrite)
    write_table(
        feature_errors, tables_dir / "edge_feature_errors.tsv", overwrite=overwrite
    )
    write_table(
        error_summary, tables_dir / "edge_error_summary.tsv", overwrite=overwrite
    )

    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "n_strategy_runs": len(strategy_specs),
            "n_feature_rows": int(len(features)),
            "n_profile_rows": int(len(profiles)),
            "strategy_specs": [
                {
                    "edge_strategy": strategy,
                    "edge_threshold_fraction": threshold,
                    "edge_strategy_run": make_strategy_run_label(strategy, threshold),
                }
                for strategy, threshold in strategy_specs
            ],
            "validation_config": base_validation_config,
            "base_feature_config": base_feature_config,
            "cases": [case_to_dict(case) for case in cases],
            "oracle_definition": (
                "For each case and strategy, oracle edge quantities are generated "
                "by sampling the clean analytic scalar profile at the same offsets "
                "and applying the same profile-edge detector."
            ),
        },
        metadata_dir / "edge_strategy_validation_metadata.json",
        overwrite=overwrite,
    )

    print(f"Completed edge-strategy validation: {len(cases)} case(s)")
    print(f"Strategy runs: {len(strategy_specs)}")
    print(f"Output root: {output_root}")
    print(error_summary.to_string(index=False))
    return 0


def expand_strategy_specs(raw_specs: Any) -> list[tuple[str, float]]:
    """Expand strategy config into concrete strategy/fraction runs."""

    if raw_specs is None:
        raw_specs = [
            {"name": "valid_extent"},
            {"name": "gradient_peak"},
            {"name": "half_max"},
            {"name": "threshold_crossing", "threshold_fractions": [0.25, 0.5, 0.75]},
        ]

    specs: list[tuple[str, float]] = []
    for item in raw_specs:
        if isinstance(item, str):
            specs.append((item, 0.5))
            continue
        if not isinstance(item, dict):
            raise ValueError("Each strategy must be a string or mapping.")

        name = item.get("name")
        if not name:
            raise ValueError("Strategy mapping is missing 'name'.")

        fractions = item.get("threshold_fractions")
        if fractions is None:
            fractions = [item.get("threshold_fraction", 0.5)]

        for fraction in fractions:
            specs.append((str(name), float(fraction)))

    return specs


def make_oracle_table(
    *,
    cases,
    sampling_radius_mm: float,
    sampling_step_mm: float,
    edge_strategy: str,
    threshold_fraction: float,
    edge_strategy_run: str,
) -> pd.DataFrame:
    """Create case-level oracle edge quantities."""

    offsets = make_offsets_mm(
        radius_mm=sampling_radius_mm,
        step_mm=sampling_step_mm,
    )

    rows = []
    for case in cases:
        profile = case.phantom_config.profile
        if profile is None:
            profile = ScalarProfile(radius_mm=case.phantom_config.radius_mm)

        clean_values = evaluate_clean_profile(
            profile,
            offsets_mm=offsets,
        )
        valid = np.abs(offsets) <= case.phantom_config.radius_mm

        edges = detect_profile_edges(
            clean_values,
            valid,
            offsets,
            strategy=edge_strategy,
            threshold_fraction=threshold_fraction,
        )
        centre = interpolate_profile_centre(clean_values, valid, offsets)

        if edges.left is not None and edges.right is not None:
            left_value = edges.left.value
            right_value = edges.right.value
            denominator = abs(left_value) + abs(right_value)
            expected_asymmetry = (
                (right_value - left_value) / denominator if denominator > 0 else 0.0
            )
            expected_signed_gradient = (
                (right_value - left_value) / edges.width_mm
                if edges.width_mm > 0
                else np.nan
            )
        else:
            left_value = np.nan
            right_value = np.nan
            expected_asymmetry = np.nan
            expected_signed_gradient = np.nan

        rows.append(
            {
                "case": case.name,
                "phantom_kind": case.phantom_config.kind,
                "profile_kind": profile.kind,
                "radius_mm": case.phantom_config.radius_mm,
                "noise_sigma": case.noise_sigma,
                "shift_i_vox": case.shift_voxels[0],
                "shift_j_vox": case.shift_voxels[1],
                "shift_k_vox": case.shift_voxels[2],
                "edge_strategy_run": edge_strategy_run,
                "run_edge_strategy": edge_strategy,
                "run_edge_threshold_fraction": threshold_fraction,
                "oracle_edge_status": edges.status,
                "oracle_centre_value": centre,
                "oracle_left_edge_offset_mm": edges.left.offset_mm
                if edges.left is not None
                else np.nan,
                "oracle_right_edge_offset_mm": edges.right.offset_mm
                if edges.right is not None
                else np.nan,
                "oracle_left_edge_value": left_value,
                "oracle_right_edge_value": right_value,
                "oracle_profile_width_mm": edges.width_mm,
                "oracle_signed_gradient": expected_signed_gradient,
                "oracle_absolute_gradient": abs(expected_signed_gradient)
                if np.isfinite(expected_signed_gradient)
                else np.nan,
                "oracle_asymmetry": expected_asymmetry,
            }
        )

    return pd.DataFrame.from_records(rows)


def evaluate_clean_profile(
    profile: ScalarProfile,
    *,
    offsets_mm: np.ndarray,
) -> np.ndarray:
    """Evaluate analytic profile along signed offsets."""

    radial = np.abs(offsets_mm)
    if profile.kind == "asymmetric_linear":
        return profile.evaluate(radial, signed_axis_mm=offsets_mm)
    return profile.evaluate(radial)


def add_oracle_errors(features: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    """Join oracle values onto feature rows and calculate errors."""

    join_cols = [
        "case",
        "edge_strategy_run",
        "run_edge_strategy",
        "run_edge_threshold_fraction",
    ]
    out = features.merge(
        oracle,
        on=join_cols,
        how="left",
        suffixes=("", "_oracle_case"),
    )

    pairs = {
        "centre_value": "oracle_centre_value",
        "left_edge_offset_mm": "oracle_left_edge_offset_mm",
        "right_edge_offset_mm": "oracle_right_edge_offset_mm",
        "left_edge_value": "oracle_left_edge_value",
        "right_edge_value": "oracle_right_edge_value",
        "profile_width_mm": "oracle_profile_width_mm",
        "signed_gradient": "oracle_signed_gradient",
        "absolute_gradient": "oracle_absolute_gradient",
        "asymmetry": "oracle_asymmetry",
    }

    for observed_col, oracle_col in pairs.items():
        if observed_col not in out.columns or oracle_col not in out.columns:
            continue
        observed = pd.to_numeric(out[observed_col], errors="coerce")
        expected = pd.to_numeric(out[oracle_col], errors="coerce")
        out[f"{observed_col}_error"] = observed - expected
        out[f"{observed_col}_absolute_error"] = np.abs(observed - expected)

    return out


def summarise_edge_errors(feature_errors: pd.DataFrame) -> pd.DataFrame:
    """Summarise edge-strategy errors by condition."""

    group_cols = [
        col
        for col in (
            "edge_strategy_run",
            "run_edge_strategy",
            "run_edge_threshold_fraction",
            "phantom_kind",
            "profile_kind",
            "noise_sigma",
            "shift_i_vox",
            "shift_j_vox",
            "shift_k_vox",
        )
        if col in feature_errors.columns
    ]

    error_cols = [
        col for col in feature_errors.columns if col.endswith("_absolute_error")
    ]

    rows = []
    grouped = feature_errors.groupby(group_cols, dropna=False)
    for key, sub in grouped:
        row = key_to_row(group_cols, key)
        row["n_feature_rows"] = int(len(sub))
        row["qc_pass_fraction"] = (
            float(sub["qc_pass"].astype(bool).mean())
            if "qc_pass" in sub.columns
            else np.nan
        )
        row["mean_valid_fraction"] = (
            float(pd.to_numeric(sub["valid_fraction"], errors="coerce").mean())
            if "valid_fraction" in sub.columns
            else np.nan
        )
        row["edge_status_ok_fraction"] = (
            float((sub["edge_status"] == "ok").mean())
            if "edge_status" in sub.columns
            else np.nan
        )

        for col in error_cols:
            values = pd.to_numeric(sub[col], errors="coerce").dropna()
            metric = col.removesuffix("_absolute_error")
            row[f"{metric}_mae"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_median_ae"] = (
                float(values.median()) if len(values) else np.nan
            )
            row[f"{metric}_max_ae"] = float(values.max()) if len(values) else np.nan

        rows.append(row)

    return pd.DataFrame.from_records(rows)


def make_strategy_run_label(strategy: str, threshold_fraction: float) -> str:
    """Create a compact strategy-run label."""

    if strategy == "threshold_crossing":
        clean = str(threshold_fraction).replace(".", "p")
        return f"{strategy}_{clean}"
    return strategy


def key_to_row(columns: list[str], key: object) -> dict[str, object]:
    """Convert a pandas group key to a row dictionary."""

    if not columns:
        return {}
    if len(columns) == 1:
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        return {columns[0]: key}
    if not isinstance(key, tuple):
        key = (key,)
    return dict(zip(columns, key, strict=True))


def case_to_dict(case) -> dict[str, Any]:
    """Convert case metadata to JSON-safe dictionary."""

    return {
        "name": case.name,
        "noise_sigma": case.noise_sigma,
        "shift_voxels": case.shift_voxels,
        "seed": case.seed,
        "phantom_config": {
            **asdict(case.phantom_config),
            "profile": asdict(case.phantom_config.profile)
            if case.phantom_config.profile is not None
            else None,
        },
    }


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
