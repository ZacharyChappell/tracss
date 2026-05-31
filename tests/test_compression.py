from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracss.core.compression import (
    add_feature_zscores,
    aggregate_features,
    fit_pca,
    reconstruct_feature_table,
    table_to_feature_matrix,
    transform_pca,
)


def make_feature_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "map_name": ["qsm", "qsm", "r2s", "r2s"],
            "tract": ["a", "a", "a", "b"],
            "skeleton_index": [0, 1, 2, 3],
            "profile_row": [0, 1, 2, 3],
            "i": [1, 2, 3, 4],
            "j": [1, 2, 3, 4],
            "k": [1, 2, 3, 4],
            "qc_pass": [True, True, True, False],
            "valid_fraction": [1.0, 1.0, 0.8, 0.2],
            "centre_value": [1.0, 2.0, 3.0, 100.0],
            "signed_gradient": [0.5, 1.0, 1.5, 100.0],
            "profile_width_mm": [4.0, 4.0, 4.0, 100.0],
        }
    )


def test_table_to_feature_matrix_filters_qc_and_standardises() -> None:
    table = make_feature_table()

    matrix = table_to_feature_matrix(
        table,
        columns=["centre_value", "signed_gradient"],
        require_qc_pass=True,
        standardise=True,
    )

    assert matrix.values.shape == (3, 2)
    assert matrix.feature_names == ("centre_value", "signed_gradient")
    np.testing.assert_allclose(np.mean(matrix.values, axis=0), [0.0, 0.0], atol=1e-12)


def test_table_to_feature_matrix_can_impute_column_mean() -> None:
    table = make_feature_table()
    table.loc[1, "centre_value"] = np.nan

    matrix = table_to_feature_matrix(
        table,
        columns=["centre_value", "signed_gradient"],
        require_qc_pass=True,
        impute="column_mean",
        standardise=False,
    )

    assert np.all(np.isfinite(matrix.values))
    assert matrix.values[1, 0] == pytest.approx(2.0)


def test_table_to_feature_matrix_raises_on_missing_columns() -> None:
    table = make_feature_table()

    with pytest.raises(ValueError, match="missing"):
        table_to_feature_matrix(table, columns=["not_a_feature"])


def test_fit_and_transform_pca_return_expected_shapes() -> None:
    table = make_feature_table()
    matrix = table_to_feature_matrix(
        table,
        columns=["centre_value", "signed_gradient", "profile_width_mm"],
        require_qc_pass=True,
        standardise=True,
    )

    model = fit_pca(matrix, n_components=2)
    scores = transform_pca(matrix, model)

    assert model.components.shape == (2, 3)
    assert scores.shape == (3, 2)
    assert model.explained_variance_ratio.shape == (2,)


def test_fit_pca_rejects_single_sample_matrix() -> None:
    with pytest.raises(ValueError, match="at least two samples"):
        fit_pca(np.ones((1, 3)))


def test_aggregate_features_groups_by_metadata() -> None:
    table = make_feature_table()

    out = aggregate_features(
        table,
        groupby=["map_name"],
        columns=["centre_value"],
        functions=("mean", "median"),
        require_qc_pass=True,
    )

    assert set(out["map_name"]) == {"qsm", "r2s"}
    assert "centre_value_mean" in out.columns
    qsm = out.loc[out["map_name"] == "qsm"].iloc[0]
    assert qsm["centre_value_mean"] == pytest.approx(1.5)


def test_add_feature_zscores_adds_new_columns() -> None:
    table = make_feature_table()

    out = add_feature_zscores(
        table,
        columns=["centre_value", "signed_gradient"],
    )

    assert "centre_value_z" in out.columns
    assert "signed_gradient_z" in out.columns
    assert len(out) == len(table)


def test_reconstruct_feature_table_preserves_feature_names() -> None:
    table = make_feature_table()
    matrix = table_to_feature_matrix(
        table,
        columns=["centre_value", "signed_gradient"],
        require_qc_pass=True,
        standardise=False,
    )
    index_columns = table.loc[table["qc_pass"], ["map_name", "tract"]]

    reconstructed = reconstruct_feature_table(matrix, index_columns=index_columns)

    assert list(reconstructed.columns) == [
        "map_name",
        "tract",
        "centre_value",
        "signed_gradient",
    ]
    assert len(reconstructed) == 3
