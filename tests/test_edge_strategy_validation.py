from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


def load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_edge_strategy_validation_scripts_end_to_end(tmp_path: Path) -> None:
    run_script = load_script(
        "validation/synthetic/scripts/run_edge_strategy_validation.py"
    )
    summary_script = load_script(
        "validation/synthetic/scripts/summarise_edge_strategy_validation.py"
    )
    figure_script = load_script(
        "validation/synthetic/scripts/make_edge_strategy_figures.py"
    )

    output_root = tmp_path / "edge_strategy_validation"
    config = {
        "workflow": "edge-strategy-validation",
        "edge_strategy_validation": {
            "output_root": str(output_root),
            "overwrite": True,
            "validation_config": {
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "interpolation_order": 1,
                "write_outputs": False,
                "feature_config": {
                    "min_valid_fraction": 0.5,
                    "include_distribution_features": True,
                    "include_polarity_features": True,
                },
            },
            "strategies": [
                {"name": "valid_extent"},
                {"name": "half_max"},
                {"name": "boundary_change_point"},
                {
                    "name": "threshold_crossing",
                    "threshold_fractions": [0.5],
                },
            ],
            "case_grid": {
                "seed": 123,
                "phantom_defaults": {
                    "shape": [24, 24, 24],
                    "spacing": [1.0, 1.0, 1.0],
                    "curve_amplitude_mm": 3.0,
                },
                "phantom_kinds": ["straight_cylinder"],
                "radii_mm": [3.0],
                "noise_sigma": [0.0],
                "shift_voxels": [[0.0, 0.0, 0.0]],
                "profiles": [
                    {
                        "kind": "linear_radial_decay",
                        "centre_value": 1.0,
                        "edge_value": 0.2,
                    },
                    {
                        "kind": "edge_enhanced",
                        "centre_value": 0.2,
                        "edge_value": 1.0,
                        "edge_width_fraction": 0.2,
                    },
                ],
            },
        },
    }

    config_path = tmp_path / "edge_strategy_validation.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert run_script.main(["--config", str(config_path), "--overwrite"]) == 0

    assert (output_root / "tables" / "edge_case_metrics.tsv").exists()
    assert (output_root / "tables" / "edge_features.tsv").exists()
    assert (output_root / "tables" / "edge_profiles.tsv").exists()
    assert (output_root / "tables" / "edge_oracle_values.tsv").exists()
    assert (output_root / "tables" / "edge_feature_errors.tsv").exists()
    assert (output_root / "tables" / "edge_error_summary.tsv").exists()

    assert summary_script.main(["--input-root", str(output_root), "--overwrite"]) == 0

    assert (output_root / "summary" / "edge_summary_by_strategy.tsv").exists()
    assert (
        output_root / "summary" / "edge_summary_by_strategy_and_profile.tsv"
    ).exists()
    assert (output_root / "summary" / "edge_failure_reasons.tsv").exists()

    assert (
        figure_script.main(
            [
                "--input-root",
                str(output_root),
                "--formats",
                "png",
                "--overwrite",
            ]
        )
        == 0
    )

    assert (
        output_root / "figures" / "edge_strategy_left_edge_offset_mm_mae.png"
    ).exists()
