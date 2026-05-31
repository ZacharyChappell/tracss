from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from tracss.io import (
    SubjectRecord,
    assert_same_grid,
    collect_subject_feature_tables,
    image_metadata_from_array,
    infer_scalar_columns,
    load_mask,
    load_nifti,
    make_single_subject_manifest,
    make_subject_output_layout,
    manifest_from_dataframe,
    provenance_payload,
    read_json,
    read_manifest,
    read_table,
    safe_name,
    save_like,
    save_nifti,
    scan_manifest_for_public_safety,
    scan_paths_for_public_safety,
    validate_loaded_images_same_grid,
    validate_manifest_images,
    validate_output_directory,
    write_json,
    write_manifest,
    write_subject_outputs,
    write_table,
)


def make_nifti(path: Path, data: np.ndarray, *, spacing=(1.0, 2.0, 3.0)) -> Path:
    affine = np.diag([*spacing, 1.0]).astype(float)
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))
    return path


def test_save_and_load_nifti_round_trip(tmp_path: Path) -> None:
    data = np.arange(27, dtype=float).reshape(3, 3, 3)
    path = tmp_path / "image.nii.gz"
    affine = np.diag([2.0, 3.0, 4.0, 1.0])

    save_nifti(data, path, affine=affine)

    loaded = load_nifti(path)

    assert loaded.shape == (3, 3, 3)
    assert loaded.spacing == (2.0, 3.0, 4.0)
    np.testing.assert_allclose(loaded.data, data)
    np.testing.assert_allclose(loaded.affine, affine)


def test_load_nifti_rejects_non_nifti_suffix(tmp_path: Path) -> None:
    path = tmp_path / "image.txt"
    path.write_text("not an image")

    with pytest.raises(ValueError, match="NIfTI"):
        load_nifti(path)


def test_load_mask_thresholds_and_rejects_empty(tmp_path: Path) -> None:
    path = make_nifti(tmp_path / "mask.nii.gz", np.zeros((3, 3, 3)))

    with pytest.raises(ValueError, match="no foreground"):
        load_mask(path)

    data = np.zeros((3, 3, 3))
    data[1, 1, 1] = 0.8
    path = make_nifti(tmp_path / "mask2.nii.gz", data)
    mask, metadata = load_mask(path, threshold=0.5)

    assert bool(mask[1, 1, 1])
    assert metadata.shape == (3, 3, 3)


def test_save_like_preserves_reference_grid(tmp_path: Path) -> None:
    reference_path = make_nifti(
        tmp_path / "reference.nii.gz",
        np.ones((4, 4, 4)),
        spacing=(2.0, 2.0, 2.0),
    )
    reference = load_nifti(reference_path)
    out_path = tmp_path / "out.nii.gz"

    save_like(np.zeros((4, 4, 4)), reference, out_path)

    loaded = load_nifti(out_path)
    assert loaded.spacing == (2.0, 2.0, 2.0)
    np.testing.assert_allclose(loaded.affine, reference.affine)


def test_assert_same_grid_detects_mismatch(tmp_path: Path) -> None:
    a = load_nifti(make_nifti(tmp_path / "a.nii.gz", np.ones((3, 3, 3))))
    b = load_nifti(make_nifti(tmp_path / "b.nii.gz", np.ones((4, 3, 3))))

    with pytest.raises(ValueError, match="mismatch"):
        assert_same_grid([a, b])


def test_image_metadata_from_array_uses_spacing() -> None:
    metadata = image_metadata_from_array(
        np.zeros((3, 4, 5)),
        spacing=(2.0, 3.0, 4.0),
    )

    assert metadata.shape == (3, 4, 5)
    assert metadata.spacing == (2.0, 3.0, 4.0)


def test_safe_name_replaces_unsafe_characters() -> None:
    assert safe_name("subject 01/a") == "subject_01_a"


def test_manifest_from_dataframe_parses_scalar_columns(tmp_path: Path) -> None:
    ref = make_nifti(tmp_path / "ref.nii.gz", np.ones((3, 3, 3)))
    mask = make_nifti(tmp_path / "mask.nii.gz", np.ones((3, 3, 3)))
    qsm = make_nifti(tmp_path / "qsm.nii.gz", np.ones((3, 3, 3)) * 2)

    table = pd.DataFrame(
        {
            "subject_id": ["s1"],
            "reference_image": [ref.name],
            "mask_image": [mask.name],
            "scalar:qsm": [qsm.name],
        }
    )

    manifest = manifest_from_dataframe(table, base_dir=tmp_path, require_exists=True)

    assert len(manifest) == 1
    assert manifest.scalar_map_names() == ("qsm",)
    assert manifest.records[0].reference_image == ref


def test_manifest_rejects_missing_required_columns() -> None:
    table = pd.DataFrame({"subject_id": ["s1"]})

    with pytest.raises(ValueError, match="missing required"):
        manifest_from_dataframe(table, require_exists=False)


def test_manifest_rejects_duplicate_subjects(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "reference_image": ["a.nii.gz", "b.nii.gz"],
            "mask_image": ["m1.nii.gz", "m2.nii.gz"],
            "scalar:qsm": ["q1.nii.gz", "q2.nii.gz"],
        }
    )

    with pytest.raises(ValueError, match="duplicated"):
        manifest_from_dataframe(table, base_dir=tmp_path, require_exists=False)


def test_read_and_write_manifest_round_trip(tmp_path: Path) -> None:
    record = SubjectRecord(
        subject_id="s1",
        reference_image=Path("ref.nii.gz"),
        mask_image=Path("mask.nii.gz"),
        scalar_maps={"qsm": Path("qsm.nii.gz")},
    )
    path = tmp_path / "manifest.tsv"

    write_manifest([record], path)
    manifest = read_manifest(path, require_exists=False)

    assert len(manifest) == 1
    assert manifest.records[0].subject_id == "s1"


def test_make_single_subject_manifest() -> None:
    manifest = make_single_subject_manifest(
        subject_id="s1",
        reference_image="ref.nii.gz",
        mask_image="mask.nii.gz",
        scalar_maps={"qsm": "qsm.nii.gz"},
    )

    assert len(manifest) == 1
    assert infer_scalar_columns(manifest.table.columns) == ("qsm",)


def test_validate_manifest_images_passes_for_matching_grid(tmp_path: Path) -> None:
    ref = make_nifti(tmp_path / "ref.nii.gz", np.ones((3, 3, 3)))
    mask = make_nifti(tmp_path / "mask.nii.gz", np.ones((3, 3, 3)))
    qsm = make_nifti(tmp_path / "qsm.nii.gz", np.ones((3, 3, 3)))

    manifest = manifest_from_dataframe(
        pd.DataFrame(
            {
                "subject_id": ["s1"],
                "reference_image": [ref],
                "mask_image": [mask],
                "scalar:qsm": [qsm],
            }
        ),
        require_exists=True,
    )

    report = validate_manifest_images(manifest)

    assert report.passed
    assert report.issues == ()


def test_validate_manifest_images_detects_grid_mismatch(tmp_path: Path) -> None:
    ref = make_nifti(tmp_path / "ref.nii.gz", np.ones((3, 3, 3)))
    mask = make_nifti(tmp_path / "mask.nii.gz", np.ones((3, 3, 3)))
    qsm = make_nifti(tmp_path / "qsm.nii.gz", np.ones((4, 3, 3)))

    manifest = manifest_from_dataframe(
        pd.DataFrame(
            {
                "subject_id": ["s1"],
                "reference_image": [ref],
                "mask_image": [mask],
                "scalar:qsm": [qsm],
            }
        ),
        require_exists=True,
    )

    report = validate_manifest_images(manifest)

    assert not report.passed
    assert report.errors()


def test_validate_loaded_images_same_grid_returns_report(tmp_path: Path) -> None:
    a = load_nifti(make_nifti(tmp_path / "a.nii.gz", np.ones((3, 3, 3))))
    b = load_nifti(make_nifti(tmp_path / "b.nii.gz", np.ones((3, 3, 3))))

    report = validate_loaded_images_same_grid([a, b])

    assert report.passed


def test_public_safety_scan_flags_private_paths() -> None:
    report = scan_paths_for_public_safety(
        ["/scratch/private/file.nii.gz", "relative/public/file.nii.gz"]
    )

    assert report.warnings()


def test_scan_manifest_for_public_safety(tmp_path: Path) -> None:
    manifest = make_single_subject_manifest(
        subject_id="s1",
        reference_image="/scratch/ref.nii.gz",
        mask_image="mask.nii.gz",
        scalar_maps={"qsm": "qsm.nii.gz"},
    )

    report = scan_manifest_for_public_safety(manifest)

    assert report.warnings()


def test_output_layout_creates_directories(tmp_path: Path) -> None:
    layout = make_subject_output_layout(tmp_path, "subject 01")

    assert layout.subject_dir.exists()
    assert layout.images_dir.exists()
    assert layout.tables_dir.exists()
    assert layout.qc_dir.exists()
    assert layout.logs_dir.exists()
    assert layout.subject_dir.name == "subject_01"


def test_write_and_read_table(tmp_path: Path) -> None:
    table = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    path = tmp_path / "table.tsv"

    write_table(table, path)
    loaded = read_table(path)

    pd.testing.assert_frame_equal(loaded, table)


def test_write_and_read_json(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    payload = provenance_payload(command="pytest", config={"a": 1})

    write_json(payload, path)
    loaded = read_json(path)

    assert loaded["command"] == "pytest"
    assert loaded["config"]["a"] == 1


def test_write_subject_outputs_and_collect(tmp_path: Path) -> None:
    features = pd.DataFrame({"skeleton_index": [0], "centre_value": [1.0]})
    profiles = pd.DataFrame({"skeleton_index": [0], "offset_mm": [0.0], "value": [1.0]})

    layout = write_subject_outputs(
        output_root=tmp_path,
        subject="s1",
        feature_table=features,
        profile_table=profiles,
        metadata={"subject_id": "s1"},
    )

    assert layout.feature_table_path.exists()
    assert layout.profile_table_path.exists()
    assert layout.metadata_path.exists()

    collected = collect_subject_feature_tables(tmp_path)

    assert len(collected) == 1
    assert collected["subject_output_id"].iloc[0] == "s1"


def test_validate_output_directory_can_create(tmp_path: Path) -> None:
    out = validate_output_directory(tmp_path / "new", create=True)

    assert out.exists()
    assert out.is_dir()
