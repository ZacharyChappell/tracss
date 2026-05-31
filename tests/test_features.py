from __future__ import annotations

import numpy as np
import pytest

from tracss.core.features import (
    FeatureExtractionConfig,
    extract_features_for_maps,
    extract_profile_features,
    feature_columns,
)
from tracss.core.profiles import ProfileSamples


def make_profile_samples(
    values: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
) -> ProfileSamples:
    values_2d = np.asarray(values, dtype=float).reshape(1, -1)
    if valid is None:
        valid_2d = np.isfinite(values_2d)
    else:
        valid_2d = np.asarray(valid, dtype=bool).reshape(1, -1)

    if offsets is None:
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    return ProfileSamples(
        values=values_2d,
        valid=valid_2d,
        offsets_mm=np.asarray(offsets, dtype=float),
        skeleton_coordinates=np.array([[2, 2, 2]], dtype=int),
        normals=np.array([[1.0, 0.0, 0.0]], dtype=float),
        sample_coordinates=np.zeros((1, len(offsets), 3), dtype=float),
        skeleton_index=np.array([42], dtype=int),
    )


def test_extract_profile_features_valid_extent_linear_profile() -> None:
    profiles = make_profile_samples(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))

    table = extract_profile_features(profiles, map_name="qsm")

    row = table.iloc[0]
    assert row["map_name"] == "qsm"
    assert bool(row["qc_pass"])
    assert row["skeleton_index"] == 42
    assert row["centre_value"] == pytest.approx(2.0)
    assert row["edge_strategy"] == "valid_extent"
    assert row["edge_status"] == "ok"
    assert row["left_edge_offset_mm"] == pytest.approx(-2.0)
    assert row["right_edge_offset_mm"] == pytest.approx(2.0)
    assert row["left_edge_value"] == pytest.approx(0.0)
    assert row["right_edge_value"] == pytest.approx(4.0)
    assert row["profile_width_mm"] == pytest.approx(4.0)
    assert row["signed_gradient"] == pytest.approx(1.0)
    assert row["absolute_gradient"] == pytest.approx(1.0)
    assert row["asymmetry"] == pytest.approx(1.0)


def test_extract_profile_features_reports_failed_qc_for_insufficient_validity() -> None:
    profiles = make_profile_samples(
        np.array([0.0, np.nan, np.nan, np.nan, 4.0]),
        valid=np.array([True, False, False, False, True]),
    )
    config = FeatureExtractionConfig(min_valid_fraction=0.8)

    table = extract_profile_features(profiles, config=config)

    row = table.iloc[0]
    assert not bool(row["qc_pass"])
    assert row["qc_reason"] == "insufficient_valid_fraction"
    assert np.isnan(row["signed_gradient"])


def test_extract_profile_features_reports_missing_edge_when_side_absent() -> None:
    profiles = make_profile_samples(
        np.array([np.nan, np.nan, 2.0, 3.0, 4.0]),
        valid=np.array([False, False, True, True, True]),
    )

    table = extract_profile_features(profiles)

    row = table.iloc[0]
    assert not bool(row["qc_pass"])
    assert row["qc_reason"] == "missing_left_or_right_edge"


def test_gradient_peak_edge_strategy_selects_largest_side_derivative() -> None:
    profiles = make_profile_samples(np.array([0.0, 0.0, 1.0, 5.0, 5.0]))
    config = FeatureExtractionConfig(edge_strategy="gradient_peak")

    table = extract_profile_features(profiles, config=config)

    row = table.iloc[0]
    assert bool(row["qc_pass"])
    assert row["edge_strategy"] == "gradient_peak"
    assert row["edge_status"] == "ok"
    assert row["left_edge_offset_mm"] == pytest.approx(-1.0)
    assert row["right_edge_offset_mm"] == pytest.approx(1.0)


def test_distribution_and_polarity_features_are_computed() -> None:
    profiles = make_profile_samples(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))

    table = extract_profile_features(profiles)

    row = table.iloc[0]
    assert row["profile_mean"] == pytest.approx(0.0)
    assert row["profile_min"] == pytest.approx(-2.0)
    assert row["profile_max"] == pytest.approx(2.0)
    assert row["positive_max"] == pytest.approx(2.0)
    assert row["negative_min"] == pytest.approx(-2.0)


def test_extract_features_for_maps_concatenates_named_tables() -> None:
    qsm = make_profile_samples(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    r2s = make_profile_samples(np.array([4.0, 3.0, 2.0, 1.0, 0.0]))

    table = extract_features_for_maps({"qsm": qsm, "r2s": r2s})

    assert len(table) == 2
    assert set(table["map_name"]) == {"qsm", "r2s"}


def test_feature_columns_excludes_identifier_and_qc_columns() -> None:
    profiles = make_profile_samples(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    table = extract_profile_features(profiles)

    cols = feature_columns(table)

    assert "centre_value" in cols
    assert "signed_gradient" in cols
    assert "skeleton_index" not in cols
    assert "profile_row" not in cols
    assert "valid_fraction" not in cols
    assert "n_valid" not in cols


def test_feature_config_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        FeatureExtractionConfig(edge_strategy="not_a_strategy")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        FeatureExtractionConfig(min_valid_fraction=1.5)

    with pytest.raises(ValueError):
        FeatureExtractionConfig(eps=0.0)
