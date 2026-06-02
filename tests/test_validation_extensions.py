from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import yaml


def load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_benchmark_figures(tmp_path: Path) -> None:
    script = load_script("validation/benchmarks/scripts/make_benchmark_figures.py")
    root = tmp_path / "benchmarks"
    tables = root / "tables"
    tables.mkdir(parents=True)

    pd.DataFrame(
        {
            "method": ["roi_mean", "centreline_only_summary"],
            "benchmark_feature": ["roi_mean", "centreline_mean"],
            "n": [2, 2],
            "mean_error": [0.1, 0.05],
            "mean_absolute_error": [0.1, 0.05],
            "median_absolute_error": [0.1, 0.05],
            "max_absolute_error": [0.2, 0.1],
        }
    ).to_csv(tables / "benchmark_error_summary.tsv", sep="\t", index=False)

    pd.DataFrame(
        {
            "method": ["roi_mean", "centreline_only_summary"],
            "case": ["a", "a"],
            "benchmark_feature": ["roi_mean", "centreline_mean"],
            "benchmark_estimate": [0.5, 1.0],
            "absolute_error": [0.1, 0.0],
        }
    ).to_csv(tables / "benchmark_errors.tsv", sep="\t", index=False)

    pd.DataFrame(
        {
            "method": ["roi_mean", "centreline_only_summary"],
            "case": ["a", "a"],
            "map_name": ["scalar", "scalar"],
            "benchmark_feature": ["roi_mean", "centreline_mean"],
            "benchmark_estimate": [0.5, 1.0],
        }
    ).to_csv(tables / "benchmark_estimates.tsv", sep="\t", index=False)

    assert script.main(["--input-root", str(root), "--overwrite"]) == 0
    assert (root / "figures" / "benchmark_mean_absolute_error_by_method.png").exists()


def test_effect_injection_validation_tiny(tmp_path: Path) -> None:
    script = load_script(
        "validation/synthetic/scripts/run_effect_injection_validation.py"
    )
    output_root = tmp_path / "effect"
    config = {
        "workflow": "effect-injection-validation",
        "effect_injection_validation": {
            "output_root": str(output_root),
            "overwrite": True,
            "n_replicates": 1,
            "seed": 1,
            "noise_sigma": 0.0,
            "shift_voxels": [0.0, 0.0, 0.0],
            "validation_config": {
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "interpolation_order": 1,
                "write_outputs": False,
                "feature_config": {"edge_strategy": "valid_extent"},
            },
            "phantom_defaults": {
                "kind": "straight_cylinder",
                "shape": [24, 24, 24],
                "spacing": [1.0, 1.0, 1.0],
                "radius_mm": 3.0,
            },
            "effects": [
                {
                    "effect_id": "centre_only",
                    "control": {
                        "radius_mm": 3.0,
                        "profile": {
                            "kind": "linear_radial_decay",
                            "centre_value": 1.0,
                            "edge_value": 0.2,
                        },
                    },
                    "case": {
                        "radius_mm": 3.0,
                        "profile": {
                            "kind": "linear_radial_decay",
                            "centre_value": 1.2,
                            "edge_value": 0.2,
                        },
                    },
                }
            ],
        },
    }
    config_path = tmp_path / "effect.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert script.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (output_root / "tables" / "effect_feature_group_differences.tsv").exists()
    assert (output_root / "tables" / "effect_benchmark_group_differences.tsv").exists()


def test_sampling_sensitivity_tiny(tmp_path: Path) -> None:
    script = load_script("validation/synthetic/scripts/run_sampling_sensitivity.py")
    output_root = tmp_path / "sampling"
    config = tiny_case_grid_config("sampling_sensitivity", output_root)
    config["sampling_sensitivity"]["sampling_radius_mm"] = [3.0]
    config["sampling_sensitivity"]["sampling_step_mm"] = [1.0]

    config_path = tmp_path / "sampling.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert script.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (output_root / "tables" / "sampling_summary.tsv").exists()


def test_noise_replicates_tiny(tmp_path: Path) -> None:
    script = load_script("validation/synthetic/scripts/run_noise_replicates.py")
    output_root = tmp_path / "noise"
    config = tiny_case_grid_config("noise_replicates", output_root)
    config["noise_replicates"]["n_replicates"] = 2
    config["noise_replicates"]["seed"] = 1

    config_path = tmp_path / "noise.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert script.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (output_root / "tables" / "noise_summary.tsv").exists()


def test_geometry_validation_tiny(tmp_path: Path) -> None:
    script = load_script("validation/synthetic/scripts/run_geometry_validation.py")
    output_root = tmp_path / "geometry"
    config = tiny_case_grid_config("geometry_validation", output_root)
    config["geometry_validation"]["normal_sigma_mm"] = [1.0]
    config["geometry_validation"]["skeleton_distance_tolerance_mm"] = 2.0

    config_path = tmp_path / "geometry.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert script.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (
        output_root / "graph_frames" / "tables" / "graph_frame_summary.tsv"
    ).exists()
    assert (
        output_root / "graph_frames" / "tables" / "graph_frame_segments.tsv"
    ).exists()
    assert (output_root / "graph_frames" / "tables" / "graph_frame_points.tsv").exists()


def test_single_subject_multimodal_validate_only(tmp_path: Path) -> None:
    script = load_script(
        "paper_analyses/paper1_methods_validation/scripts/"
        "run_single_subject_multimodal.py"
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "subject_id\treference_image\tmask_image\tscalar:qsm\n"
        "sub-001\tmissing_ref.nii.gz\tmissing_mask.nii.gz\tmissing_qsm.nii.gz\n",
        encoding="utf-8",
    )
    config = {
        "analysis": "single_subject_multimodal_demo",
        "input": {"manifest": str(manifest)},
        "output": {"root": str(tmp_path / "out"), "overwrite": True},
        "workflow": {
            "skeleton_strategy": "mask",
            "normal_strategy": "reference",
            "sampling_radius_mm": 3.0,
            "sampling_step_mm": 1.0,
            "write_outputs": False,
            "write_qc_outputs": False,
        },
    }
    config_path = tmp_path / "single.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert script.main(["--config", str(config_path), "--validate-only"]) != 0


def tiny_case_grid_config(section: str, output_root: Path) -> dict:
    return {
        "workflow": section,
        section: {
            "output_root": str(output_root),
            "overwrite": True,
            "validation_config": {
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "interpolation_order": 1,
                "write_outputs": False,
                "feature_config": {"edge_strategy": "valid_extent"},
            },
            "case_grid": {
                "seed": 1,
                "phantom_defaults": {
                    "shape": [24, 24, 24],
                    "spacing": [1.0, 1.0, 1.0],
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
                    }
                ],
            },
        },
    }
