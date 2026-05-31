from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    profiles_to_long_dataframe,
    sample_profiles,
)
from tracss.plotting import (
    extract_slice,
    plot_feature_along_skeleton,
    plot_feature_distribution,
    plot_feature_qc_fractions,
    plot_feature_recovery,
    plot_feature_scatter,
    plot_image_slice,
    plot_mask_overlay,
    plot_mean_profile,
    plot_profile_qc_summary,
    plot_profile_samples,
    plot_profile_table,
    plot_qc_flag_fractions,
    plot_qc_flag_overlay,
    plot_qc_issue_counts,
    plot_qc_report_summary,
    plot_sampling_points_overlay,
    plot_skeleton_overlay,
    plot_validation_case_metric,
    plot_validation_metric_bars,
    plot_validation_profile_summary,
)
from tracss.qc import (
    QCThresholds,
    build_subject_qc_report,
    skeleton_coordinates_to_mask,
)
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder
from tracss.workflows import (
    SyntheticValidationCase,
    SyntheticValidationConfig,
    run_synthetic_validation,
)


def assert_fig_ax(result: tuple[Figure, Axes]) -> None:
    fig, ax = result
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    plt.close(fig)


def make_profile_objects():
    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=4.0,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=4.0,
                centre_value=1.0,
                edge_value=0.2,
            ),
        )
    )
    offsets = make_offsets_mm(radius_mm=4.0, step_mm=1.0)
    profiles = sample_profiles(
        phantom.scalar,
        skeleton_coordinates=phantom.ground_truth.skeleton_coordinates,
        normals=phantom.ground_truth.normals,
        offsets_mm=offsets,
        spacing=phantom.spacing,
        mask=phantom.mask,
    )
    feature_table = extract_profile_features(
        profiles,
        config=FeatureExtractionConfig(),
        map_name="qsm",
    )
    feature_table.insert(0, "subject_id", "s1")
    profile_table = profiles_to_long_dataframe(profiles, value_name="value")
    profile_table.insert(0, "map_name", "qsm")
    profile_table.insert(0, "subject_id", "s1")
    return phantom, profiles, feature_table, profile_table


def test_plot_profile_samples_returns_figure_and_axes() -> None:
    _, profiles, _, _ = make_profile_objects()

    assert_fig_ax(plot_profile_samples(profiles, max_profiles=3))


def test_plot_profile_table_returns_figure_and_axes() -> None:
    _, _, _, profile_table = make_profile_objects()

    assert_fig_ax(plot_profile_table(profile_table, max_profiles=3))


def test_plot_mean_profile_returns_figure_and_axes() -> None:
    _, _, _, profile_table = make_profile_objects()

    assert_fig_ax(plot_mean_profile(profile_table, groupby=["map_name"]))


def test_plot_feature_along_skeleton_returns_figure_and_axes() -> None:
    _, _, feature_table, _ = make_profile_objects()

    assert_fig_ax(
        plot_feature_along_skeleton(
            feature_table,
            feature="centre_value",
        )
    )


def test_plot_feature_distribution_returns_figure_and_axes() -> None:
    _, _, feature_table, _ = make_profile_objects()

    assert_fig_ax(plot_feature_distribution(feature_table, feature="centre_value"))


def test_plot_feature_scatter_returns_figure_and_axes() -> None:
    _, _, feature_table, _ = make_profile_objects()

    assert_fig_ax(
        plot_feature_scatter(
            feature_table,
            x="centre_value",
            y="profile_width_mm",
        )
    )


def test_extract_slice_returns_requested_slice() -> None:
    image = np.arange(27).reshape(3, 3, 3)

    slice_2d, index = extract_slice(image, axis=0, index=1)

    assert index == 1
    np.testing.assert_array_equal(slice_2d, image[1, :, :])


def test_plot_image_and_overlays_return_figures() -> None:
    phantom, profiles, _, _ = make_profile_objects()
    skeleton = skeleton_coordinates_to_mask(
        phantom.ground_truth.skeleton_coordinates,
        phantom.shape,
    )

    assert_fig_ax(plot_image_slice(phantom.scalar, axis=0))
    assert_fig_ax(plot_mask_overlay(phantom.scalar, phantom.mask, axis=0))
    assert_fig_ax(
        plot_skeleton_overlay(
            phantom.scalar,
            skeleton,
            mask=phantom.mask,
            axis=0,
        )
    )
    assert_fig_ax(
        plot_qc_flag_overlay(
            phantom.scalar,
            skeleton,
            skeleton=skeleton,
            axis=0,
        )
    )
    assert_fig_ax(
        plot_sampling_points_overlay(
            phantom.scalar,
            profiles.sample_coordinates,
            axis=0,
        )
    )


def test_overlay_rejects_shape_mismatch() -> None:
    image = np.zeros((3, 3, 3))
    mask = np.zeros((4, 3, 3), dtype=bool)

    with pytest.raises(ValueError, match="Shape mismatch"):
        plot_mask_overlay(image, mask)


def test_qc_plots_return_figures() -> None:
    phantom, _, feature_table, profile_table = make_profile_objects()
    skeleton = skeleton_coordinates_to_mask(
        phantom.ground_truth.skeleton_coordinates,
        phantom.shape,
    )
    normals = np.zeros(phantom.shape + (3,), dtype=float)
    coords = phantom.ground_truth.skeleton_coordinates
    normals[tuple(coords.T)] = phantom.ground_truth.normals

    report = build_subject_qc_report(
        subject_id="s1",
        feature_table=feature_table,
        profile_table=profile_table,
        skeleton=skeleton,
        normals=normals,
        mask=phantom.mask,
        spacing=phantom.spacing,
        thresholds=QCThresholds(),
    )

    assert report.skeleton_flag_summary is not None
    assert report.profile_qc_table is not None

    assert_fig_ax(plot_qc_flag_fractions(report.skeleton_flag_summary))
    assert_fig_ax(plot_feature_qc_fractions(report.feature_qc_table))
    assert_fig_ax(plot_profile_qc_summary(report.profile_qc_table))
    assert_fig_ax(plot_qc_report_summary(report))
    assert_fig_ax(plot_qc_issue_counts(report))


def test_validation_plots_return_figures() -> None:
    case = SyntheticValidationCase(
        name="straight",
        phantom_config=PhantomConfig(
            kind="straight_cylinder",
            shape=(24, 24, 24),
            radius_mm=3.0,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=3.0,
                centre_value=1.0,
                edge_value=0.2,
            ),
        ),
    )
    result = run_synthetic_validation(
        [case],
        config=SyntheticValidationConfig(
            sampling_radius_mm=3.0,
            sampling_step_mm=1.0,
            write_outputs=False,
        ),
    )

    assert_fig_ax(
        plot_validation_case_metric(
            result.case_table,
            metric="centre_mae",
        )
    )
    assert_fig_ax(
        plot_validation_metric_bars(
            result.case_table,
            metrics=["centre_mae", "left_edge_mae"],
        )
    )
    assert_fig_ax(
        plot_feature_recovery(
            result.feature_table,
            feature="centre_value",
            expected=1.0,
        )
    )
    assert_fig_ax(plot_validation_profile_summary(result.profile_table))


def test_plotting_functions_reject_missing_columns() -> None:
    table = pd.DataFrame({"a": [1, 2, 3]})

    with pytest.raises(ValueError, match="Missing required"):
        plot_feature_along_skeleton(table, feature="centre_value")
