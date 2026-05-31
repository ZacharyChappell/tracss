from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tracss.cli import main
from tracss.config import (
    example_config,
    feature_config_from_dict,
    group_workflow_config_from_dict,
    load_config,
    phantom_config_from_dict,
    qc_thresholds_from_dict,
    subject_workflow_config_from_dict,
    synthetic_validation_case_from_dict,
    synthetic_validation_config_from_dict,
    write_yaml,
)
from tracss.io import save_nifti, write_manifest
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder


def test_config_builders_accept_nested_configs() -> None:
    feature_cfg = feature_config_from_dict({"edge_strategy": "valid_extent"})
    qc_cfg = qc_thresholds_from_dict({"min_valid_fraction": 0.75})
    subject_cfg = subject_workflow_config_from_dict(
        {
            "skeleton_strategy": "provided",
            "normal_strategy": "provided",
            "sampling_radius_mm": 4.0,
            "feature_config": {"edge_strategy": "valid_extent"},
            "qc_thresholds": {"min_valid_fraction": 0.75},
        }
    )
    group_cfg = group_workflow_config_from_dict(
        {
            "on_error": "continue",
            "subject_config": {
                "skeleton_strategy": "provided",
                "normal_strategy": "provided",
            },
        }
    )
    phantom_cfg = phantom_config_from_dict(
        {
            "kind": "straight_cylinder",
            "shape": [24, 24, 24],
            "radius_mm": 3.0,
            "profile": {
                "kind": "linear_radial_decay",
                "radius_mm": 3.0,
            },
        }
    )
    case = synthetic_validation_case_from_dict(
        {
            "name": "case",
            "noise_sigma": 0.01,
            "shift_voxels": [0.0, 0.0, 0.0],
            "phantom_config": {
                "kind": "straight_cylinder",
                "shape": [24, 24, 24],
                "radius_mm": 3.0,
            },
        }
    )
    validation_cfg = synthetic_validation_config_from_dict(
        {"sampling_radius_mm": 3.0, "sampling_step_mm": 1.0}
    )

    assert feature_cfg.edge_strategy == "valid_extent"
    assert qc_cfg.min_valid_fraction == 0.75
    assert subject_cfg.sampling_radius_mm == 4.0
    assert group_cfg.on_error == "continue"
    assert phantom_cfg.shape == (24, 24, 24)
    assert case.name == "case"
    assert validation_cfg.sampling_radius_mm == 3.0


def test_write_and_load_example_config(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.yml"

    write_yaml(example_config("synthetic-validation"), path)
    loaded = load_config(path)

    assert loaded["workflow"] == "synthetic-validation"
    assert "synthetic_validation" in loaded


def test_cli_write_example_config(tmp_path: Path) -> None:
    path = tmp_path / "example.yml"

    status = main(
        [
            "write-example-config",
            "--kind",
            "synthetic-validation",
            "--output",
            str(path),
        ]
    )

    assert status == 0
    assert path.exists()


def test_cli_run_synthetic_validation(tmp_path: Path) -> None:
    config_path = tmp_path / "synthetic.yml"
    output_root = tmp_path / "outputs"

    config = example_config("synthetic-validation")
    section = config["synthetic_validation"]
    section["output_root"] = str(output_root)
    section["validation_config"]["sampling_radius_mm"] = 3.0
    section["validation_config"]["sampling_step_mm"] = 1.0
    section["cases"] = [
        {
            "name": "straight",
            "noise_sigma": 0.0,
            "shift_voxels": [0.0, 0.0, 0.0],
            "phantom_config": {
                "kind": "straight_cylinder",
                "shape": [24, 24, 24],
                "radius_mm": 3.0,
                "profile": {
                    "kind": "linear_radial_decay",
                    "radius_mm": 3.0,
                    "centre_value": 1.0,
                    "edge_value": 0.2,
                },
            },
        }
    ]
    write_yaml(config, config_path)

    status = main(["run-synthetic-validation", "--config", str(config_path)])

    assert status == 0
    assert (output_root / "tables" / "case_metrics.tsv").exists()


def test_cli_validate_manifest_and_run_subject(tmp_path: Path) -> None:
    manifest_path = _write_cli_subject_dataset(tmp_path)
    output_root = tmp_path / "subject_outputs"

    config = {
        "workflow": "subject",
        "subject": {
            "manifest": str(manifest_path),
            "subject_index": 0,
            "output_root": str(output_root),
            "overwrite": True,
            "subject_config": {
                "skeleton_strategy": "provided",
                "normal_strategy": "provided",
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "write_outputs": True,
                "write_qc_outputs": True,
            },
        },
    }
    config_path = tmp_path / "subject.yml"
    write_yaml(config, config_path)

    validate_status = main(
        [
            "validate-manifest",
            "--manifest",
            str(manifest_path),
            "--allow-warnings",
        ]
    )
    run_status = main(["run-subject", "--config", str(config_path)])

    assert validate_status == 0
    assert run_status == 0
    assert (output_root / "sub-001" / "tables" / "features.tsv").exists()
    assert (output_root / "sub-001" / "qc" / "qc_report.json").exists()


def test_cli_run_group(tmp_path: Path) -> None:
    manifest_path = _write_cli_subject_dataset(tmp_path)
    output_root = tmp_path / "group_outputs"

    config = {
        "workflow": "group",
        "group": {
            "manifest": str(manifest_path),
            "output_root": str(output_root),
            "overwrite": True,
            "group_config": {
                "on_error": "raise",
                "write_group_outputs": True,
                "subject_config": {
                    "skeleton_strategy": "provided",
                    "normal_strategy": "provided",
                    "sampling_radius_mm": 3.0,
                    "sampling_step_mm": 1.0,
                    "write_outputs": True,
                    "write_qc_outputs": True,
                },
            },
        },
    }
    config_path = tmp_path / "group.yml"
    write_yaml(config, config_path)

    status = main(["run-group", "--config", str(config_path)])

    assert status == 0
    assert (output_root / "group" / "tables" / "features.tsv").exists()


def _write_cli_subject_dataset(tmp_path: Path) -> Path:
    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(24, 24, 24),
            radius_mm=3.0,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=3.0,
                centre_value=1.0,
                edge_value=0.2,
            ),
        )
    )
    affine = np.diag([*phantom.spacing, 1.0]).astype(float)
    image_dir = tmp_path / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    reference = save_nifti(
        phantom.reference,
        image_dir / "reference.nii.gz",
        affine=affine,
        overwrite=True,
    )
    mask = save_nifti(
        phantom.mask.astype(float),
        image_dir / "mask.nii.gz",
        affine=affine,
        overwrite=True,
    )
    scalar = save_nifti(
        phantom.scalar,
        image_dir / "qsm.nii.gz",
        affine=affine,
        overwrite=True,
    )
    skeleton = save_nifti(
        phantom.ground_truth.skeleton_mask.astype(float),
        image_dir / "skeleton.nii.gz",
        affine=affine,
        overwrite=True,
    )

    normal_paths = {}
    coords = phantom.ground_truth.skeleton_coordinates
    for idx, name in enumerate(("i", "j", "k")):
        component = np.zeros(phantom.shape, dtype=float)
        component[tuple(coords.T)] = phantom.ground_truth.normals[:, idx]
        normal_paths[name] = save_nifti(
            component,
            image_dir / f"normal_{name}.nii.gz",
            affine=affine,
            overwrite=True,
        )

    manifest = pd.DataFrame(
        {
            "subject_id": ["sub-001"],
            "reference_image": [reference],
            "mask_image": [mask],
            "skeleton_image": [skeleton],
            "normal_i_image": [normal_paths["i"]],
            "normal_j_image": [normal_paths["j"]],
            "normal_k_image": [normal_paths["k"]],
            "scalar:qsm": [scalar],
        }
    )
    manifest_path = tmp_path / "manifest.tsv"
    write_manifest(manifest, manifest_path, overwrite=True)
    return manifest_path
