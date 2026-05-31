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


def test_synthetic_validation_scripts_end_to_end(tmp_path: Path) -> None:
    run_grid = load_script("validation/synthetic/scripts/run_synthetic_grid.py")
    summarise = load_script("validation/synthetic/scripts/summarise_validation.py")
    figures = load_script("validation/synthetic/scripts/make_validation_figures.py")

    output_root = tmp_path / "validation"
    config = {
        "workflow": "synthetic-validation",
        "synthetic_validation": {
            "output_root": str(output_root),
            "overwrite": True,
            "validation_config": {
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "interpolation_order": 1,
                "write_outputs": True,
                "feature_config": {
                    "edge_strategy": "valid_extent",
                    "min_valid_fraction": 0.5,
                },
            },
            "case_grid": {
                "seed": 123,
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
    config_path = tmp_path / "validation.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert run_grid.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (output_root / "tables" / "case_metrics.tsv").exists()
    assert (output_root / "tables" / "features.tsv").exists()
    assert (output_root / "tables" / "profiles.tsv").exists()
    assert (output_root / "tables" / "case_manifest.tsv").exists()

    assert summarise.main(["--input-root", str(output_root), "--overwrite"]) == 0
    assert (output_root / "summary" / "case_metric_summary.tsv").exists()
    assert (output_root / "summary" / "feature_summary.tsv").exists()
    assert (output_root / "summary" / "qc_summary_by_case.tsv").exists()

    assert (
        figures.main(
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
    assert (output_root / "figures" / "validation_metric_bars.png").exists()
