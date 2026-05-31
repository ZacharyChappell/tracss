"""Run known-effect synthetic validation for TraCSS.

This analysis creates paired control/case synthetic phantoms with known changes
in centre value, edge value, asymmetry, width, or profile shape. It then runs
TraCSS and simple benchmark comparators so that recovery can be assessed by
effect class rather than only by case-level absolute error.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracss.benchmarks import (
    centreline_benchmark_for_maps,
    harmonise_benchmark_tables,
    roi_benchmark_for_maps,
    summarise_centreline_benchmark,
    summarise_tbss_table,
    tbss_skeleton_table_from_arrays,
    voxelwise_benchmark_for_maps,
)
from tracss.config import (
    feature_config_from_dict,
    load_config,
    phantom_config_from_dict,
)
from tracss.io import write_json, write_table
from tracss.synthetic import (
    PhantomConfig,
    add_gaussian_noise,
    make_phantom,
    shift_image,
)
from tracss.workflows import (
    SyntheticValidationCase,
    SyntheticValidationConfig,
    run_synthetic_validation,
)


FEATURES = (
    "centre_value",
    "left_edge_value",
    "right_edge_value",
    "edge_mean",
    "centre_to_edge_contrast",
    "profile_width_mm",
    "signed_gradient",
    "absolute_gradient",
    "asymmetry",
    "profile_mean",
    "profile_auc",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TraCSS known-effect synthetic validation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "effect_injection_validation")

    output_root = Path(args.output_root or section["output_root"])
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases, metadata = build_effect_cases(section)
    validation_config = validation_config_from_section(section)

    result = run_synthetic_validation(
        cases,
        output_root=None,
        config=validation_config,
        overwrite=overwrite,
    )

    case_meta = pd.DataFrame.from_records(metadata)
    features = result.feature_table.merge(case_meta, on="case", how="left")
    case_metrics = result.case_table.merge(case_meta, on="case", how="left")
    profile_table = result.profile_table.merge(case_meta, on="case", how="left")

    feature_effects = summarise_group_effects(
        features,
        value_columns=[col for col in FEATURES if col in features.columns],
        method_column=None,
    )

    benchmark_table = run_benchmarks(cases, metadata)
    benchmark_effects = summarise_group_effects(
        benchmark_table,
        value_columns=["benchmark_estimate"],
        method_column="method",
        extra_group_columns=["benchmark_feature"],
    )

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(case_meta, tables_dir / "effect_case_manifest.tsv", overwrite=overwrite)
    write_table(
        case_metrics, tables_dir / "effect_case_metrics.tsv", overwrite=overwrite
    )
    write_table(features, tables_dir / "effect_features.tsv", overwrite=overwrite)
    write_table(profile_table, tables_dir / "effect_profiles.tsv", overwrite=overwrite)
    write_table(
        feature_effects,
        tables_dir / "effect_feature_group_differences.tsv",
        overwrite=overwrite,
    )
    write_table(
        benchmark_table,
        tables_dir / "effect_benchmark_estimates.tsv",
        overwrite=overwrite,
    )
    write_table(
        benchmark_effects,
        tables_dir / "effect_benchmark_group_differences.tsv",
        overwrite=overwrite,
    )

    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "validation_config": asdict(validation_config),
            "effect_ids": sorted(case_meta["effect_id"].unique().tolist()),
            "note": (
                "Known effects are encoded by paired control/case synthetic "
                "phantoms. Outputs report observed case-control differences."
            ),
        },
        metadata_dir / "effect_injection_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote effect-injection validation to: {output_root}")
    print(feature_effects.head().to_string(index=False))
    return 0


def build_effect_cases(
    section: dict[str, Any],
) -> tuple[list[SyntheticValidationCase], list[dict[str, Any]]]:
    n_replicates = int(section.get("n_replicates", 8))
    if n_replicates < 1:
        raise ValueError("n_replicates must be positive.")

    seed = int(section.get("seed", 0))
    noise_sigma = float(section.get("noise_sigma", 0.0))
    shift_voxels = tuple(float(x) for x in section.get("shift_voxels", [0, 0, 0]))

    phantom_defaults = dict(section.get("phantom_defaults", {}))
    effects = list(section.get("effects", []))
    if not effects:
        raise ValueError("effect_injection_validation requires at least one effect.")

    cases: list[SyntheticValidationCase] = []
    metadata: list[dict[str, Any]] = []

    for effect in effects:
        effect_id = str(effect["effect_id"])
        for group in ("control", "case"):
            group_cfg = dict(effect[group])
            phantom_cfg = make_effect_phantom_config(phantom_defaults, group_cfg)
            for replicate in range(n_replicates):
                case_name = f"{effect_id}__{group}__rep{replicate:03d}"
                case_seed = seed + 10000 * len(cases) + replicate
                cases.append(
                    SyntheticValidationCase(
                        name=case_name,
                        phantom_config=phantom_cfg,
                        noise_sigma=noise_sigma,
                        shift_voxels=shift_voxels,
                        seed=case_seed,
                    )
                )
                metadata.append(
                    {
                        "case": case_name,
                        "effect_id": effect_id,
                        "group": group,
                        "replicate": replicate,
                        "seed": case_seed,
                        "noise_sigma_design": noise_sigma,
                        "shift_i_vox_design": shift_voxels[0],
                        "shift_j_vox_design": shift_voxels[1],
                        "shift_k_vox_design": shift_voxels[2],
                        "phantom_kind_design": phantom_cfg.kind,
                        "radius_mm_design": phantom_cfg.radius_mm,
                        "profile_kind_design": phantom_cfg.profile.kind,
                    }
                )

    return cases, metadata


def make_effect_phantom_config(
    defaults: dict[str, Any],
    group_cfg: dict[str, Any],
) -> PhantomConfig:
    cfg = {**defaults, **group_cfg}
    if "profile" in group_cfg:
        profile_cfg = dict(group_cfg["profile"])
        profile_cfg.setdefault("radius_mm", cfg.get("radius_mm", 5.0))
        cfg["profile"] = profile_cfg
    return phantom_config_from_dict(cfg)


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


def run_benchmarks(
    cases: list[SyntheticValidationCase],
    metadata: list[dict[str, Any]],
) -> pd.DataFrame:
    meta = {row["case"]: row for row in metadata}
    frames = []

    for case in cases:
        phantom = make_phantom(case.phantom_config)
        if case.noise_sigma > 0:
            phantom = add_gaussian_noise(
                phantom,
                sigma=case.noise_sigma,
                seed=case.seed,
            )
        if any(abs(x) > 0 for x in case.shift_voxels):
            phantom = shift_image(
                phantom,
                shift_voxels=case.shift_voxels,
                scalar_only=True,
            )

        images = {"synthetic_scalar": phantom.scalar}

        roi = roi_benchmark_for_maps(images, phantom.mask, case=case.name)
        centreline = summarise_centreline_benchmark(
            centreline_benchmark_for_maps(
                images,
                phantom.ground_truth.skeleton_coordinates,
                mask=phantom.mask,
                case=case.name,
            )
        )
        voxelwise = voxelwise_benchmark_for_maps(
            images,
            phantom.mask,
            spacing=phantom.spacing,
            case=case.name,
        )
        tbss_like = summarise_tbss_table(
            tbss_skeleton_table_from_arrays(
                phantom.scalar,
                phantom.ground_truth.skeleton_mask,
                case=case.name,
                map_name="synthetic_scalar",
                method_name="synthetic_tbss_like_skeleton_ingestion",
            )
        )

        combined = harmonise_benchmark_tables([roi, centreline, voxelwise, tbss_like])
        for key, value in meta[case.name].items():
            if key != "case":
                combined[key] = value
        frames.append(combined)

    return pd.concat(frames, axis=0, ignore_index=True)


def summarise_group_effects(
    table: pd.DataFrame,
    *,
    value_columns: list[str],
    method_column: str | None,
    extra_group_columns: list[str] | None = None,
) -> pd.DataFrame:
    extra_group_columns = extra_group_columns or []
    group_cols = ["effect_id", *(extra_group_columns or [])]
    if method_column is not None:
        group_cols.insert(1, method_column)

    rows = []
    for keys, sub in table.groupby(group_cols, dropna=False):
        key_row = key_to_row(group_cols, keys)
        for value_col in value_columns:
            if value_col not in sub.columns:
                continue
            control = pd.to_numeric(
                sub.loc[sub["group"] == "control", value_col],
                errors="coerce",
            ).dropna()
            case = pd.to_numeric(
                sub.loc[sub["group"] == "case", value_col],
                errors="coerce",
            ).dropna()
            if len(control) == 0 or len(case) == 0:
                continue
            rows.append(
                {
                    **key_row,
                    "feature": value_col,
                    "n_control": int(len(control)),
                    "n_case": int(len(case)),
                    "control_mean": float(control.mean()),
                    "case_mean": float(case.mean()),
                    "case_minus_control": float(case.mean() - control.mean()),
                    "control_sd": float(control.std(ddof=1))
                    if len(control) > 1
                    else 0.0,
                    "case_sd": float(case.std(ddof=1)) if len(case) > 1 else 0.0,
                }
            )

    return pd.DataFrame.from_records(rows)


def key_to_row(columns: list[str], key: object) -> dict[str, object]:
    if not columns:
        return {}
    if len(columns) == 1:
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        return {columns[0]: key}
    if not isinstance(key, tuple):
        key = (key,)
    return dict(zip(columns, key, strict=True))


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
