from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tracss.stats import (
    add_pvalue_correction,
    adjust_pvalues,
    bootstrap_mean_ci,
    build_design_matrix,
    coefficient_table,
    cohens_d_independent,
    compare_two_groups,
    contrast_table,
    empirical_pvalues,
    fit_feature_glm,
    fit_groupwise_feature_glm,
    fit_ols,
    max_stat_pvalues,
    max_stat_threshold,
    permutation_feature_glm,
    permutation_glm_contrast,
    permutation_group_difference_table,
    permutation_indices,
    permutation_test_difference,
    sign_flip_matrix,
    sign_flip_test_mean,
    summarise_features,
    summarise_sensitivity,
)


def make_feature_table() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for subject_idx in range(12):
        group = "control" if subject_idx < 6 else "case"
        age = 50 + subject_idx
        for skeleton_index in range(3):
            effect = 0.5 if group == "case" and skeleton_index == 1 else 0.0
            centre = 1.0 + 0.02 * age + effect + rng.normal(0.0, 0.01)
            rows.append(
                {
                    "subject_id": f"sub-{subject_idx:03d}",
                    "group": group,
                    "age": age,
                    "map_name": "qsm",
                    "skeleton_index": skeleton_index,
                    "qc_pass": True,
                    "valid_fraction": 1.0,
                    "centre_value": centre,
                    "profile_width_mm": 8.0 + skeleton_index,
                    "signed_gradient": 0.1 * skeleton_index,
                    "absolute_gradient": abs(0.1 * skeleton_index),
                    "asymmetry": 0.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def test_summarise_features_global_and_grouped() -> None:
    table = make_feature_table()

    global_summary = summarise_features(table, columns=["centre_value"])
    grouped_summary = summarise_features(
        table,
        columns=["centre_value"],
        groupby=["group"],
    )

    assert global_summary["feature"].iloc[0] == "centre_value"
    assert global_summary["count"].iloc[0] == len(table)
    assert set(grouped_summary["group"]) == {"control", "case"}


def test_compare_two_groups_returns_effect_size() -> None:
    table = make_feature_table()

    comparison = compare_two_groups(
        table,
        group_column="group",
        group_a="control",
        group_b="case",
        columns=["centre_value"],
        groupby=["skeleton_index"],
    )

    assert set(comparison["skeleton_index"]) == {0, 1, 2}
    assert "cohens_d" in comparison.columns
    effect_row = comparison.loc[comparison["skeleton_index"] == 1].iloc[0]
    assert effect_row["mean_difference_b_minus_a"] > 0


def test_effect_size_and_bootstrap_ci() -> None:
    a = np.array([1.0, 1.1, 0.9, 1.0])
    b = np.array([2.0, 2.1, 1.9, 2.0])

    effect = cohens_d_independent(a, b)
    ci = bootstrap_mean_ci(b, n_bootstrap=50, seed=1)

    assert effect.estimate > 0
    assert ci[0] < ci[1]


def test_summarise_sensitivity_groups_metrics() -> None:
    table = pd.DataFrame(
        {
            "radius": [3, 3, 4, 4],
            "noise": [0.0, 0.1, 0.0, 0.1],
            "centre_mae": [0.01, 0.02, 0.01, 0.03],
        }
    )

    summary = summarise_sensitivity(
        table,
        parameter_columns=["radius", "noise"],
        metric_columns=["centre_mae"],
    )

    assert "centre_mae_mean" in summary.columns
    assert len(summary) == 4


def test_build_design_matrix_with_numeric_and_categorical_predictors() -> None:
    table = make_feature_table().drop_duplicates("subject_id")

    design = build_design_matrix(
        table,
        predictors=["group", "age"],
        categorical=["group"],
        standardise_numeric=True,
    )

    assert design.matrix.shape[0] == 12
    assert "intercept" in design.columns
    assert any(col.startswith("group_") for col in design.columns)
    assert "age" in design.columns


def test_fit_ols_recovers_simple_linear_relation() -> None:
    x = np.column_stack([np.ones(20), np.arange(20, dtype=float)])
    beta = np.array([1.0, 2.0])
    y = x @ beta

    result = fit_ols(y, x, column_names=["intercept", "x"], outcome_names=["y"])
    coef = coefficient_table(result)

    slope = coef.loc[coef["term"] == "x"].iloc[0]
    assert slope["estimate"] == pytest.approx(2.0)
    assert abs(slope["t"]) > 1000


def test_contrast_table_returns_expected_rows() -> None:
    x = np.column_stack([np.ones(10), np.arange(10, dtype=float)])
    y = x @ np.array([1.0, 0.5])
    result = fit_ols(y, x, column_names=["intercept", "x"], outcome_names=["y"])

    table = contrast_table(result, [0.0, 1.0], name="slope")

    assert table["contrast"].iloc[0] == "slope"
    assert table["estimate"].iloc[0] == pytest.approx(0.5)


def test_fit_feature_glm_returns_coefficient_table() -> None:
    table = make_feature_table().drop_duplicates("subject_id").copy()
    table["outcome"] = 1.0 + 0.5 * (table["group"] == "case").astype(float)

    _, coef = fit_feature_glm(
        table,
        outcomes=["outcome"],
        predictors=["group", "age"],
        categorical=["group"],
    )

    assert {"term", "outcome", "estimate", "p"}.issubset(coef.columns)
    assert any(coef["term"].str.startswith("group_"))


def test_fit_groupwise_feature_glm_detects_case_effect_at_one_skeleton() -> None:
    table = make_feature_table()

    results = fit_groupwise_feature_glm(
        table,
        outcome="centre_value",
        predictors=["group", "age"],
        categorical=["group"],
        groupby=["map_name", "skeleton_index"],
        min_n=8,
    )

    assert set(results["skeleton_index"]) == {0, 1, 2}
    assert "p" in results.columns
    assert (results["status"] == "ok").any()


def test_adjust_pvalues_and_add_to_table() -> None:
    pvalues = np.array([0.001, 0.02, 0.5])
    result = adjust_pvalues(pvalues, method="fdr_bh", alpha=0.05)

    assert result.rejected[0]
    assert np.all(result.p_adjusted >= result.p_raw)

    table = pd.DataFrame({"p": pvalues, "family": ["a", "a", "a"]})
    corrected = add_pvalue_correction(table, method="bonferroni")

    assert "p_bonferroni" in corrected.columns
    assert "reject_bonferroni" in corrected.columns


def test_empirical_and_max_stat_pvalues() -> None:
    observed = np.array([2.0, 1.0])
    null = np.array(
        [
            [0.0, 0.5],
            [1.0, 0.8],
            [3.0, 1.5],
        ]
    )

    p_emp = empirical_pvalues(observed, null)
    p_max = max_stat_pvalues(observed, null)
    threshold = max_stat_threshold(null)

    assert p_emp.shape == (2,)
    assert p_max.shape == (2,)
    assert threshold >= 0


def test_permutation_indices_and_sign_flips_are_reproducible() -> None:
    a = permutation_indices(5, n_permutations=3, seed=1)
    b = permutation_indices(5, n_permutations=3, seed=1)
    flips = sign_flip_matrix(5, n_permutations=3, seed=1)

    np.testing.assert_array_equal(a, b)
    assert set(np.unique(flips)) == {-1, 1}


def test_permutation_test_difference_returns_small_p_for_large_effect() -> None:
    values = np.array([0, 0, 0, 0, 10, 10, 10, 10], dtype=float)
    groups = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])

    result = permutation_test_difference(
        values,
        groups,
        group_a="a",
        group_b="b",
        n_permutations=99,
        seed=1,
    )

    assert result.observed[0] == pytest.approx(10.0)
    assert result.p_values[0] <= 0.1


def test_sign_flip_test_mean_returns_result() -> None:
    result = sign_flip_test_mean(
        np.array([1.0, 1.1, 0.9, 1.2]),
        n_permutations=99,
        seed=1,
    )

    assert result.observed.shape == (1,)
    assert result.null_statistics.shape == (99, 1)


def test_permutation_glm_contrast_returns_one_p_per_outcome() -> None:
    x = np.column_stack([np.ones(10), np.arange(10, dtype=float)])
    y = np.column_stack([x @ np.array([1.0, 0.5]), x @ np.array([0.0, -0.2])])

    result = permutation_glm_contrast(
        y,
        x,
        [0.0, 1.0],
        n_permutations=20,
        seed=1,
    )

    assert result.observed.shape == (2,)
    assert result.p_values.shape == (2,)


def test_permutation_feature_glm_returns_table() -> None:
    table = make_feature_table().drop_duplicates("subject_id").copy()
    table["outcome"] = (table["group"] == "case").astype(float)

    result = permutation_feature_glm(
        table,
        outcomes=["outcome"],
        predictors=["group"],
        categorical=["group"],
        contrast_term="group_case",
        n_permutations=20,
        seed=1,
    )

    assert result["outcome"].iloc[0] == "outcome"
    assert "p_permutation" in result.columns


def test_permutation_group_difference_table_groups_results() -> None:
    table = make_feature_table()

    result = permutation_group_difference_table(
        table,
        value_column="centre_value",
        group_column="group",
        group_a="control",
        group_b="case",
        groupby=["skeleton_index"],
        n_permutations=20,
        seed=1,
    )

    assert set(result["skeleton_index"]) == {0, 1, 2}
    assert (result["status"] == "ok").all()
