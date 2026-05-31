from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracss.qc import (
    QCThresholds,
    add_feature_qc_flags,
    add_profile_qc_flags,
    boundary_band_mask,
    boundary_distance_mask,
    build_subject_qc_report,
    combine_masks,
    dilate_mask,
    erode_mask,
    feature_qc_summary,
    finite_data_mask,
    flag_invalid_normals,
    make_skeleton_qc_flags,
    require_matching_shape,
    require_non_empty_mask,
    skeleton_coordinates_to_mask,
    summarise_mask,
    summarise_qc_flags,
    threshold_mask,
    write_subject_qc_report,
)


def test_summarise_mask_reports_counts() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True

    summary = summarise_mask(mask, name="wm")

    assert summary.name == "wm"
    assert summary.n_voxels == 27
    assert summary.n_true == 1
    assert summary.fraction_true == pytest.approx(1 / 27)


def test_require_non_empty_mask_rejects_empty() -> None:
    with pytest.raises(ValueError, match="no true voxels"):
        require_non_empty_mask(np.zeros((3, 3, 3), dtype=bool))


def test_require_matching_shape_detects_mismatch() -> None:
    arrays = {
        "a": np.zeros((3, 3, 3)),
        "b": np.zeros((4, 3, 3)),
    }

    with pytest.raises(ValueError, match="mismatch"):
        require_matching_shape(arrays)


def test_finite_data_mask_combines_images_and_base_mask() -> None:
    a = np.ones((3, 3, 3), dtype=float)
    b = np.ones((3, 3, 3), dtype=float)
    b[1, 1, 1] = np.nan
    base = np.ones((3, 3, 3), dtype=bool)
    base[0, 0, 0] = False

    mask = finite_data_mask({"a": a, "b": b}, base_mask=base)

    assert not bool(mask[1, 1, 1])
    assert not bool(mask[0, 0, 0])
    assert bool(mask[2, 2, 2])


def test_threshold_mask_modes() -> None:
    image = np.array([[[0.0, 1.0], [2.0, 3.0]]])

    mask = threshold_mask(image, threshold=2.0, mode="ge")

    assert int(mask.sum()) == 2


def test_combine_masks_and_or() -> None:
    a = np.zeros((3, 3, 3), dtype=bool)
    b = np.zeros((3, 3, 3), dtype=bool)
    a[1, 1, 1] = True
    b[1, 1, 1] = True
    b[2, 2, 2] = True

    both = combine_masks([a, b], mode="and")
    either = combine_masks([a, b], mode="or")

    assert int(both.sum()) == 1
    assert int(either.sum()) == 2


def test_erode_and_dilate_mask() -> None:
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = True

    dilated = dilate_mask(mask, iterations=1)
    eroded = erode_mask(dilated, iterations=1)

    assert int(dilated.sum()) > 1
    assert bool(eroded[2, 2, 2])


def test_boundary_distance_and_band_masks() -> None:
    mask = np.ones((5, 5, 5), dtype=bool)
    mask[0, :, :] = False

    safe = boundary_distance_mask(mask, min_distance_mm=2.0)
    band = boundary_band_mask(mask, width_mm=1.0)

    assert not bool(safe[1, 2, 2])
    assert bool(safe[3, 2, 2])
    assert bool(band[1, 2, 2])


def test_skeleton_coordinates_to_mask() -> None:
    coords = np.array([[1, 1, 1], [2, 2, 2]])

    mask = skeleton_coordinates_to_mask(coords, shape=(4, 4, 4))

    assert int(mask.sum()) == 2
    assert bool(mask[1, 1, 1])


def test_flag_invalid_normals_detects_zero_and_nonunit_vectors() -> None:
    normals = np.zeros((3, 3, 3, 3), dtype=float)
    normals[..., 0] = 1.0
    normals[1, 1, 1] = [0.0, 0.0, 0.0]
    normals[2, 2, 2] = [3.0, 0.0, 0.0]

    skeleton = np.zeros((3, 3, 3), dtype=bool)
    skeleton[1, 1, 1] = True
    skeleton[2, 2, 2] = True

    invalid = flag_invalid_normals(normals, skeleton=skeleton)

    assert bool(invalid[1, 1, 1])
    assert bool(invalid[2, 2, 2])
    assert not bool(invalid[0, 0, 0])


def test_make_skeleton_qc_flags_flags_endpoint_junction_boundary_and_normal() -> None:
    skeleton = np.zeros((7, 7, 7), dtype=bool)
    skeleton[3, 3, 3] = True
    skeleton[2, 3, 3] = True
    skeleton[4, 3, 3] = True
    skeleton[3, 2, 3] = True
    skeleton[3, 4, 3] = True

    mask = np.ones((7, 7, 7), dtype=bool)
    mask[0, :, :] = False

    normals = np.zeros((7, 7, 7, 3), dtype=float)
    normals[..., 0] = 1.0
    normals[3, 3, 3] = [0.0, 0.0, 0.0]

    flags = make_skeleton_qc_flags(
        skeleton,
        mask=mask,
        normals=normals,
        thresholds=QCThresholds(min_boundary_distance_mm=1.0),
    )

    assert bool(flags.junction[3, 3, 3])
    assert bool(flags.invalid_normal[3, 3, 3])
    assert bool(flags.any_failure[3, 3, 3])


def test_summarise_qc_flags_counts_denominator() -> None:
    skeleton = np.zeros((3, 3, 3), dtype=bool)
    skeleton[1, 1, 1] = True
    flag = np.zeros_like(skeleton)
    flag[1, 1, 1] = True

    summary = summarise_qc_flags({"flag": flag}, denominator_mask=skeleton)

    assert summary["n_total"].iloc[0] == 1
    assert summary["n_flag"].iloc[0] == 1
    assert summary["fraction"].iloc[0] == pytest.approx(1.0)


def make_feature_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "map_name": ["qsm", "qsm"],
            "skeleton_index": [0, 1],
            "valid_fraction": [1.0, 0.2],
            "qc_pass": [True, False],
            "centre_value": [1.0, np.nan],
            "left_edge_value": [0.2, np.nan],
            "right_edge_value": [0.2, np.nan],
            "profile_width_mm": [8.0, np.nan],
            "signed_gradient": [0.0, np.nan],
            "absolute_gradient": [0.0, np.nan],
            "asymmetry": [0.0, np.nan],
        }
    )


def test_add_feature_qc_flags_marks_bad_rows() -> None:
    table = make_feature_table()

    qc = add_feature_qc_flags(table)

    assert not bool(qc["qc_any_failure"].iloc[0])
    assert bool(qc["qc_any_failure"].iloc[1])
    assert bool(qc["qc_low_valid_fraction"].iloc[1])
    assert bool(qc["qc_failed_feature_extraction"].iloc[1])


def test_add_profile_qc_flags_summarises_long_profiles() -> None:
    profiles = pd.DataFrame(
        {
            "subject_id": ["s1", "s1", "s1", "s1"],
            "map_name": ["qsm", "qsm", "qsm", "qsm"],
            "skeleton_index": [0, 0, 1, 1],
            "valid": [True, True, True, False],
            "value": [1.0, 2.0, 1.0, np.nan],
        }
    )

    qc = add_profile_qc_flags(
        profiles,
        thresholds=QCThresholds(min_valid_fraction=0.75),
    )

    assert len(qc) == 2
    row_bad = qc.loc[qc["skeleton_index"] == 1].iloc[0]
    assert row_bad["valid_fraction"] == pytest.approx(0.5)
    assert bool(row_bad["qc_any_failure"])


def test_feature_qc_summary_reports_failure_fraction() -> None:
    qc = add_feature_qc_flags(make_feature_table())

    summary = feature_qc_summary(qc)

    assert summary["n_feature_rows"] == 2
    assert summary["feature_failure_fraction"] == pytest.approx(0.5)


def test_build_subject_qc_report_and_write(tmp_path: Path) -> None:
    skeleton = np.zeros((5, 5, 5), dtype=bool)
    skeleton[1:4, 2, 2] = True

    mask = np.ones((5, 5, 5), dtype=bool)
    normals = np.zeros((5, 5, 5, 3), dtype=float)
    normals[..., 0] = 1.0

    feature_table = make_feature_table()
    profile_table = pd.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "map_name": ["qsm", "qsm"],
            "skeleton_index": [0, 0],
            "valid": [True, True],
            "value": [1.0, 1.0],
        }
    )

    report = build_subject_qc_report(
        subject_id="s1",
        feature_table=feature_table,
        profile_table=profile_table,
        skeleton=skeleton,
        normals=normals,
        mask=mask,
        thresholds=QCThresholds(warn_feature_failure_fraction=0.25),
    )

    assert not report.passed
    assert report.issues
    assert report.skeleton_flag_summary is not None
    assert not report.feature_qc_table.empty

    paths = write_subject_qc_report(report, tmp_path, overwrite=True)

    assert paths.metadata_json.exists()
    assert paths.feature_qc_tsv.exists()
    assert paths.skeleton_flags_tsv is not None
    assert paths.skeleton_flags_tsv.exists()
    assert paths.profile_qc_tsv is not None
    assert paths.profile_qc_tsv.exists()


def test_qc_thresholds_reject_invalid_values() -> None:
    with pytest.raises(ValueError):
        QCThresholds(min_valid_fraction=1.5)

    with pytest.raises(ValueError):
        QCThresholds(min_boundary_distance_mm=-1.0)
