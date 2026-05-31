from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tracss.benchmarks import (
    add_benchmark_errors,
    benchmark_expected_table,
    build_tbss_command_plan,
    centreline_benchmark_for_maps,
    check_tbss_commands,
    expected_values_from_profile,
    harmonise_benchmark_tables,
    labelled_roi_benchmark_for_maps,
    roi_benchmark_for_maps,
    roi_null_shuffle,
    sample_centreline_values,
    smooth_image_mm,
    summarise_benchmark_errors,
    summarise_centreline_benchmark,
    summarise_label_rois,
    summarise_roi,
    summarise_tbss_table,
    tbss_skeleton_table_from_arrays,
    tracss_feature_benchmark_table,
    vectorise_masked_image,
    voxelwise_benchmark_for_maps,
    voxelwise_matrix_for_subjects,
    voxelwise_one_sample_test,
    voxelwise_summary,
    write_tbss_command_script,
)
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder


def make_phantom():
    profile = ScalarProfile(
        kind="linear_radial_decay",
        radius_mm=4.0,
        centre_value=1.0,
        edge_value=0.2,
    )
    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=4.0,
            profile=profile,
        )
    )
    return phantom, profile


def test_summarise_roi_and_label_rois() -> None:
    phantom, _ = make_phantom()

    summary = summarise_roi(phantom.scalar, phantom.mask, roi_name="tract")
    assert summary.roi_name == "tract"
    assert summary.n_voxels > 0
    assert 0.0 < summary.mean <= 1.0

    labels = np.zeros(phantom.shape, dtype=int)
    labels[phantom.mask] = 1
    table = summarise_label_rois(phantom.scalar, labels)
    assert len(table) == 1
    assert table["label"].iloc[0] == 1


def test_roi_benchmark_for_maps_and_null_shuffle() -> None:
    phantom, _ = make_phantom()

    table = roi_benchmark_for_maps(
        {"scalar": phantom.scalar},
        phantom.mask,
        case="case",
    )
    null = roi_null_shuffle(phantom.scalar, phantom.mask, n_permutations=5, seed=1)

    assert table["method"].iloc[0] == "roi_mean"
    assert table["benchmark_feature"].iloc[0] == "roi_mean"
    assert len(null) == 5


def test_labelled_roi_benchmark_for_maps() -> None:
    phantom, _ = make_phantom()
    labels = np.zeros(phantom.shape, dtype=int)
    labels[phantom.mask] = 2

    table = labelled_roi_benchmark_for_maps(
        {"scalar": phantom.scalar},
        labels,
        label_names={2: "tract"},
    )

    assert table["roi_name"].iloc[0] == "tract"
    assert table["benchmark_feature"].iloc[0] == "labelled_roi_mean"


def test_sample_centreline_and_summary() -> None:
    phantom, _ = make_phantom()

    table = sample_centreline_values(
        phantom.scalar,
        phantom.ground_truth.skeleton_coordinates,
        mask=phantom.mask,
    )
    summary = summarise_centreline_benchmark(
        centreline_benchmark_for_maps(
            {"scalar": phantom.scalar},
            phantom.ground_truth.skeleton_coordinates,
            mask=phantom.mask,
            case="case",
        )
    )

    assert table["valid"].all()
    assert table["centreline_value"].mean() == pytest.approx(1.0)
    assert summary["benchmark_feature"].iloc[0] == "centreline_mean"


def test_voxelwise_summary_and_matrix() -> None:
    phantom, _ = make_phantom()

    smoothed = smooth_image_mm(
        phantom.scalar,
        spacing=phantom.spacing,
        sigma_mm=1.0,
        mask=phantom.mask,
    )
    values = vectorise_masked_image(smoothed, phantom.mask, require_finite=True)
    summary = voxelwise_summary(
        phantom.scalar,
        phantom.mask,
        spacing=phantom.spacing,
        smoothing_sigma_mm=0.5,
        case="case",
        map_name="scalar",
    )
    benchmark = voxelwise_benchmark_for_maps(
        {"scalar": phantom.scalar},
        phantom.mask,
        spacing=phantom.spacing,
        case="case",
    )
    test_result = voxelwise_one_sample_test(
        phantom.scalar,
        phantom.mask,
        null_value=0.0,
    )
    matrix, coords = voxelwise_matrix_for_subjects(
        {"s1": phantom.scalar, "s2": phantom.scalar},
        phantom.mask,
    )

    assert values.size > 0
    assert summary["benchmark_feature"] == "voxelwise_masked_mean"
    assert len(benchmark) == 1
    assert test_result["p"] <= 1.0
    assert matrix.shape[0] == 2
    assert coords.shape[1] == 3


def test_tbss_command_plan_and_script(tmp_path: Path) -> None:
    statuses = check_tbss_commands()
    assert all(status.command for status in statuses)

    plan = build_tbss_command_plan(
        work_dir=tmp_path,
        fa_glob="*.nii.gz",
        scalar_map_name="qsm",
        scalar_dir=tmp_path / "qsm",
    )
    script = write_tbss_command_script(plan, tmp_path / "run_tbss.sh")

    assert script.exists()
    text = script.read_text()
    assert "tbss_1_preproc" in text
    assert "tbss_non_FA qsm" in text


def test_tbss_skeleton_table_from_arrays_and_summary() -> None:
    phantom, _ = make_phantom()

    table = tbss_skeleton_table_from_arrays(
        phantom.scalar,
        phantom.ground_truth.skeleton_mask,
        case="case",
        map_name="scalar",
    )
    summary = summarise_tbss_table(table)

    assert table["valid"].all()
    assert table["tbss_value"].mean() == pytest.approx(1.0)
    assert summary["benchmark_feature"].iloc[0] == "tbss_skeleton_mean"


def test_benchmark_evaluation_tables() -> None:
    phantom, profile = make_phantom()

    roi = roi_benchmark_for_maps({"scalar": phantom.scalar}, phantom.mask, case="case")
    centreline = summarise_centreline_benchmark(
        centreline_benchmark_for_maps(
            {"scalar": phantom.scalar},
            phantom.ground_truth.skeleton_coordinates,
            mask=phantom.mask,
            case="case",
        )
    )
    combined = harmonise_benchmark_tables([roi, centreline])
    expected = benchmark_expected_table(
        {"case": expected_values_from_profile(profile, radius_mm=4.0)}
    )
    errors = add_benchmark_errors(combined, expected)
    summary = summarise_benchmark_errors(errors)

    assert "absolute_error" in errors.columns
    assert not summary.empty


def test_tracss_feature_benchmark_table() -> None:
    feature_table = pd.DataFrame(
        {
            "case": ["case"],
            "map_name": ["scalar"],
            "skeleton_index": [0],
            "centre_value": [1.0],
            "profile_width_mm": [8.0],
        }
    )

    benchmark = tracss_feature_benchmark_table(feature_table)

    assert set(benchmark["benchmark_feature"]) == {"centre_value", "profile_width_mm"}


def test_benchmark_scripts_end_to_end(tmp_path: Path) -> None:
    run_script = load_script(
        "validation/benchmarks/scripts/run_synthetic_benchmarks.py"
    )
    summary_script = load_script(
        "validation/benchmarks/scripts/summarise_benchmarks.py"
    )

    output_root = tmp_path / "benchmarks"
    config = {
        "workflow": "synthetic-validation",
        "synthetic_validation": {
            "output_root": str(tmp_path / "synthetic"),
            "benchmark_output_root": str(output_root),
            "overwrite": True,
            "validation_config": {
                "sampling_radius_mm": 3.0,
                "sampling_step_mm": 1.0,
                "write_outputs": True,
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
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert run_script.main(["--config", str(config_path), "--overwrite"]) == 0
    assert (output_root / "tables" / "benchmark_estimates.tsv").exists()
    assert (output_root / "tables" / "benchmark_errors.tsv").exists()

    assert summary_script.main(["--input-root", str(output_root), "--overwrite"]) == 0
    assert (output_root / "summary" / "benchmark_error_summary_by_method.tsv").exists()


def load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
