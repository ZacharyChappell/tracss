from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracss.io import (
    SubjectRecord,
    manifest_from_dataframe,
    read_json,
    read_table,
    save_nifti,
)
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder
from tracss.workflows import (
    GroupWorkflowConfig,
    SubjectWorkflowConfig,
    SyntheticValidationCase,
    SyntheticValidationConfig,
    collect_group_features,
    default_validation_cases,
    run_group_tracss,
    run_subject_tracss,
    run_synthetic_validation,
)


def write_phantom_subject(
    tmp_path: Path,
    *,
    subject_id: str = "sub-001",
    radius_mm: float = 4.0,
) -> SubjectRecord:
    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=radius_mm,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=radius_mm,
                centre_value=1.0,
                edge_value=0.2,
            ),
        )
    )
    affine = np.diag([*phantom.spacing, 1.0]).astype(float)
    subject_dir = tmp_path / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)

    reference_path = save_nifti(
        phantom.reference,
        subject_dir / "reference.nii.gz",
        affine=affine,
        overwrite=True,
    )
    mask_path = save_nifti(
        phantom.mask.astype(float),
        subject_dir / "mask.nii.gz",
        affine=affine,
        overwrite=True,
    )
    scalar_path = save_nifti(
        phantom.scalar,
        subject_dir / "qsm.nii.gz",
        affine=affine,
        overwrite=True,
    )
    skeleton_path = save_nifti(
        phantom.ground_truth.skeleton_mask.astype(float),
        subject_dir / "skeleton.nii.gz",
        affine=affine,
        overwrite=True,
    )
    normal_i_path = save_nifti(
        _normal_component_image(phantom, component=0),
        subject_dir / "normal_i.nii.gz",
        affine=affine,
        overwrite=True,
    )
    normal_j_path = save_nifti(
        _normal_component_image(phantom, component=1),
        subject_dir / "normal_j.nii.gz",
        affine=affine,
        overwrite=True,
    )
    normal_k_path = save_nifti(
        _normal_component_image(phantom, component=2),
        subject_dir / "normal_k.nii.gz",
        affine=affine,
        overwrite=True,
    )

    return SubjectRecord(
        subject_id=subject_id,
        reference_image=reference_path,
        mask_image=mask_path,
        scalar_maps={"qsm": scalar_path},
        skeleton_image=skeleton_path,
        normal_i_image=normal_i_path,
        normal_j_image=normal_j_path,
        normal_k_image=normal_k_path,
    )


def _normal_component_image(phantom, *, component: int) -> np.ndarray:
    image = np.zeros(phantom.shape, dtype=float)
    coords = phantom.ground_truth.skeleton_coordinates
    image[tuple(coords.T)] = phantom.ground_truth.normals[:, component]
    return image


def test_run_subject_tracss_with_provided_geometry_writes_outputs(
    tmp_path: Path,
) -> None:
    record = write_phantom_subject(tmp_path)
    output_root = tmp_path / "outputs"

    result = run_subject_tracss(
        record,
        output_root=output_root,
        config=SubjectWorkflowConfig(
            skeleton_strategy="provided",
            normal_strategy="provided",
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
        ),
    )

    assert result.output_layout is not None
    assert result.output_layout.feature_table_path.exists()
    assert result.output_layout.profile_table_path.exists()
    assert result.output_layout.metadata_path.exists()
    assert (result.output_layout.qc_dir / "qc_report.json").exists()
    assert (result.output_layout.qc_dir / "feature_qc.tsv").exists()
    assert (result.output_layout.qc_dir / "profile_qc.tsv").exists()
    assert (result.output_layout.qc_dir / "skeleton_flag_summary.tsv").exists()
    assert not result.feature_table.empty
    assert not result.profile_table.empty
    assert set(result.feature_table["map_name"]) == {"qsm"}
    assert result.feature_table["qc_pass"].mean() > 0.5
    assert result.qc_report.feature_qc_table is not None
    assert not result.qc_report.feature_qc_table.empty

    metadata = read_json(result.output_layout.metadata_path)
    assert "qc_passed" in metadata
    assert "qc_summary" in metadata


def test_run_subject_tracss_can_run_without_writing(tmp_path: Path) -> None:
    record = write_phantom_subject(tmp_path)

    result = run_subject_tracss(
        record,
        config=SubjectWorkflowConfig(
            skeleton_strategy="provided",
            normal_strategy="provided",
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
            write_outputs=False,
        ),
    )

    assert result.output_layout is None
    assert result.metadata["workflow"] == "subject"
    assert "qc_summary" in result.metadata
    assert not result.qc_report.feature_qc_table.empty
    assert result.skeleton_coordinates.shape[1] == 3


def test_run_subject_tracss_requires_output_root_when_writing(
    tmp_path: Path,
) -> None:
    record = write_phantom_subject(tmp_path)

    with pytest.raises(ValueError, match="output_root"):
        run_subject_tracss(
            record,
            config=SubjectWorkflowConfig(
                skeleton_strategy="provided",
                normal_strategy="provided",
            ),
        )


def test_run_group_tracss_combines_subject_outputs(tmp_path: Path) -> None:
    record_a = write_phantom_subject(tmp_path, subject_id="sub-001")
    record_b = write_phantom_subject(tmp_path, subject_id="sub-002")

    table = pd.DataFrame(
        {
            "subject_id": [record_a.subject_id, record_b.subject_id],
            "reference_image": [record_a.reference_image, record_b.reference_image],
            "mask_image": [record_a.mask_image, record_b.mask_image],
            "skeleton_image": [record_a.skeleton_image, record_b.skeleton_image],
            "normal_i_image": [record_a.normal_i_image, record_b.normal_i_image],
            "normal_j_image": [record_a.normal_j_image, record_b.normal_j_image],
            "normal_k_image": [record_a.normal_k_image, record_b.normal_k_image],
            "scalar:qsm": [
                record_a.scalar_maps["qsm"],
                record_b.scalar_maps["qsm"],
            ],
        }
    )
    manifest = manifest_from_dataframe(table, require_exists=True)
    output_root = tmp_path / "group_outputs"

    result = run_group_tracss(
        manifest,
        output_root=output_root,
        config=GroupWorkflowConfig(
            subject_config=SubjectWorkflowConfig(
                skeleton_strategy="provided",
                normal_strategy="provided",
                sampling_radius_mm=4.0,
                sampling_step_mm=1.0,
            )
        ),
    )

    assert len(result.subject_results) == 2
    assert result.failures == ()
    assert result.feature_table is not None
    assert set(result.feature_table["subject_id"]) == {"sub-001", "sub-002"}
    assert (output_root / "group" / "tables" / "features.tsv").exists()

    collected = collect_group_features(output_root)
    assert set(collected["subject_output_id"]) == {"sub-001", "sub-002"}


def test_run_group_tracss_can_continue_on_failure(tmp_path: Path) -> None:
    good_record = write_phantom_subject(tmp_path, subject_id="good")
    bad_record = SubjectRecord(
        subject_id="bad",
        reference_image=tmp_path / "missing_ref.nii.gz",
        mask_image=tmp_path / "missing_mask.nii.gz",
        scalar_maps={"qsm": tmp_path / "missing_qsm.nii.gz"},
    )
    manifest = manifest_from_dataframe(
        pd.DataFrame(
            {
                "subject_id": [good_record.subject_id, bad_record.subject_id],
                "reference_image": [
                    good_record.reference_image,
                    bad_record.reference_image,
                ],
                "mask_image": [good_record.mask_image, bad_record.mask_image],
                "skeleton_image": [good_record.skeleton_image, ""],
                "normal_i_image": [good_record.normal_i_image, ""],
                "normal_j_image": [good_record.normal_j_image, ""],
                "normal_k_image": [good_record.normal_k_image, ""],
                "scalar:qsm": [
                    good_record.scalar_maps["qsm"],
                    bad_record.scalar_maps["qsm"],
                ],
            }
        ),
        require_exists=False,
    )

    result = run_group_tracss(
        manifest,
        output_root=tmp_path / "outputs",
        config=GroupWorkflowConfig(
            subject_config=SubjectWorkflowConfig(
                skeleton_strategy="provided",
                normal_strategy="provided",
                sampling_radius_mm=4.0,
                sampling_step_mm=1.0,
            ),
            on_error="continue",
        ),
    )

    assert len(result.subject_results) == 1
    assert len(result.failures) == 1
    assert result.failures[0].subject_id == "bad"


def test_run_synthetic_validation_default_cases(tmp_path: Path) -> None:
    result = run_synthetic_validation(
        output_root=tmp_path / "synthetic_validation",
        config=SyntheticValidationConfig(
            sampling_radius_mm=5.0,
            sampling_step_mm=1.0,
        ),
    )

    assert len(result.case_table) == len(default_validation_cases())
    assert not result.feature_table.empty
    assert not result.profile_table.empty
    assert result.case_table["qc_pass_fraction"].min() > 0.0
    assert (tmp_path / "synthetic_validation" / "tables" / "case_metrics.tsv").exists()


def test_run_synthetic_validation_single_straight_case_has_small_centre_error(
    tmp_path: Path,
) -> None:
    case = SyntheticValidationCase(
        name="straight",
        phantom_config=PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=4.0,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=4.0,
                centre_value=1.0,
                edge_value=0.2,
            ),
        ),
    )

    result = run_synthetic_validation(
        [case],
        output_root=tmp_path / "validation",
        config=SyntheticValidationConfig(
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
        ),
    )

    row = result.case_table.iloc[0]
    assert row["case"] == "straight"
    assert row["centre_mae"] < 1e-6
    assert row["qc_pass_fraction"] > 0.8

    written = read_table(tmp_path / "validation" / "tables" / "features.tsv")
    assert not written.empty


def test_synthetic_validation_can_run_without_writing() -> None:
    result = run_synthetic_validation(
        [
            SyntheticValidationCase(
                name="straight",
                phantom_config=PhantomConfig(
                    kind="straight_cylinder",
                    shape=(24, 24, 24),
                    radius_mm=3.0,
                ),
            )
        ],
        config=SyntheticValidationConfig(write_outputs=False),
    )

    assert not result.case_table.empty
    assert result.metadata["n_cases"] == 1


def test_run_subject_tracss_with_frame_strategy_uses_stable_ordered_axis(
    tmp_path: Path,
) -> None:
    record = write_phantom_subject(tmp_path)

    result = run_subject_tracss(
        record,
        config=SubjectWorkflowConfig(
            skeleton_strategy="provided",
            normal_strategy="frame",
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
            write_outputs=False,
        ),
    )

    assert result.metadata["frame"]["strategy"] == "reference_guided_continuous_frame"
    assert result.metadata["frame"]["valid_fraction"] == 1.0
    assert result.metadata["frame"]["max_twist_angle_degrees"] <= 45.0
    assert result.feature_table["qc_pass"].mean() > 0.5
    assert result.normals.shape[1] == 3


def test_run_subject_tracss_with_frame_graph_strategy_on_single_path(
    tmp_path: Path,
) -> None:
    record = write_phantom_subject(tmp_path)

    result = run_subject_tracss(
        record,
        config=SubjectWorkflowConfig(
            skeleton_strategy="provided",
            normal_strategy="frame_graph",
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
            write_outputs=False,
        ),
    )

    assert result.metadata["frame"]["strategy"] == (
        "reference_guided_graph_segment_frames"
    )
    assert result.metadata["frame"]["n_segments"] == 1
    assert result.metadata["frame"]["n_junctions"] == 0
    assert result.metadata["frame"]["sample_fraction"] == 1.0
    assert "segment_id" in result.feature_table.columns
    assert "segment_index" in result.feature_table.columns
    assert "graph_node_index" in result.feature_table.columns
    assert "frame_valid" in result.feature_table.columns
    assert "segment_id" in result.profile_table.columns
    assert "segment_index" in result.profile_table.columns
    assert result.feature_table["segment_id"].nunique() == 1
    assert result.profile_table["segment_id"].nunique() == 1
    assert result.feature_table["frame_valid"].all()
    assert result.feature_table["qc_pass"].mean() > 0.5


def test_run_subject_tracss_with_frame_graph_rejects_too_short_segments(
    tmp_path: Path,
) -> None:
    record = write_phantom_subject(tmp_path)

    config = SubjectWorkflowConfig(
        skeleton_strategy="provided",
        normal_strategy="frame_graph",
        graph_min_sample_nodes=10_000,
        sampling_radius_mm=4.0,
        sampling_step_mm=1.0,
        write_outputs=False,
    )

    import pytest

    with pytest.raises(ValueError, match="No valid unbranched skeleton segments"):
        run_subject_tracss(record, config=config)
