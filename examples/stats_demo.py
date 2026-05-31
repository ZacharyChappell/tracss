"""TraCSS statistics demo using a synthetic feature table.

This example creates a small subject-by-skeleton feature table, runs summary
statistics, skeleton-wise GLMs, p-value correction, and permutation tests.
It does not require private data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tracss.stats import (
    add_pvalue_correction,
    compare_two_groups,
    fit_groupwise_feature_glm,
    permutation_group_difference_table,
    summarise_features,
)


def make_demo_table() -> pd.DataFrame:
    rng = np.random.default_rng(20260531)
    rows = []
    for subject_idx in range(24):
        group = "control" if subject_idx < 12 else "case"
        age = 50.0 + rng.normal(0.0, 4.0)
        for skeleton_index in range(20):
            local_effect = 0.25 if group == "case" and 8 <= skeleton_index <= 12 else 0
            centre = (
                1.0
                + 0.01 * age
                + 0.02 * skeleton_index
                + local_effect
                + rng.normal(0.0, 0.05)
            )
            rows.append(
                {
                    "subject_id": f"sub-{subject_idx:03d}",
                    "group": group,
                    "age": age,
                    "map_name": "synthetic_scalar",
                    "skeleton_index": skeleton_index,
                    "qc_pass": True,
                    "valid_fraction": 1.0,
                    "centre_value": centre,
                    "profile_width_mm": 8.0,
                    "signed_gradient": 0.0,
                    "absolute_gradient": 0.0,
                    "asymmetry": 0.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def main() -> None:
    table = make_demo_table()

    summary = summarise_features(
        table,
        columns=["centre_value"],
        groupby=["group"],
    )
    print("\nFeature summary")
    print(summary)

    descriptive = compare_two_groups(
        table,
        group_column="group",
        group_a="control",
        group_b="case",
        columns=["centre_value"],
        groupby=["skeleton_index"],
    )
    print("\nDescriptive group differences")
    print(descriptive.head())

    glm = fit_groupwise_feature_glm(
        table,
        outcome="centre_value",
        predictors=["group", "age"],
        categorical=["group"],
        groupby=["map_name", "skeleton_index"],
        min_n=12,
    )
    group_term = glm.loc[glm["term"] == "group_case"].copy()
    group_term = add_pvalue_correction(
        group_term,
        p_column="p",
        method="fdr_bh",
        within=["map_name"],
    )
    print("\nSkeleton-wise GLM, group term")
    print(group_term.head())

    permutation = permutation_group_difference_table(
        table,
        value_column="centre_value",
        group_column="group",
        group_a="control",
        group_b="case",
        groupby=["skeleton_index"],
        n_permutations=199,
        seed=20260531,
    )
    print("\nSkeleton-wise permutation differences")
    print(permutation.head())


if __name__ == "__main__":
    main()
