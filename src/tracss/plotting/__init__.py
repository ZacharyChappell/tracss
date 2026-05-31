"""Plotting utilities for TraCSS."""

from tracss.plotting.overlays import (
    extract_slice,
    plot_image_slice,
    plot_mask_overlay,
    plot_qc_flag_overlay,
    plot_sampling_points_overlay,
    plot_skeleton_overlay,
)
from tracss.plotting.profiles import (
    plot_feature_along_skeleton,
    plot_feature_distribution,
    plot_feature_scatter,
    plot_mean_profile,
    plot_profile_samples,
    plot_profile_table,
)
from tracss.plotting.qc import (
    plot_feature_qc_fractions,
    plot_profile_qc_summary,
    plot_qc_flag_fractions,
    plot_qc_issue_counts,
    plot_qc_report_summary,
)
from tracss.plotting.validation import (
    plot_feature_recovery,
    plot_noise_or_shift_sweep,
    plot_validation_case_metric,
    plot_validation_metric_bars,
    plot_validation_profile_summary,
)

__all__ = [
    "extract_slice",
    "plot_feature_along_skeleton",
    "plot_feature_distribution",
    "plot_feature_qc_fractions",
    "plot_feature_recovery",
    "plot_feature_scatter",
    "plot_image_slice",
    "plot_mask_overlay",
    "plot_mean_profile",
    "plot_noise_or_shift_sweep",
    "plot_profile_qc_summary",
    "plot_profile_samples",
    "plot_profile_table",
    "plot_qc_flag_fractions",
    "plot_qc_flag_overlay",
    "plot_qc_issue_counts",
    "plot_qc_report_summary",
    "plot_sampling_points_overlay",
    "plot_skeleton_overlay",
    "plot_validation_case_metric",
    "plot_validation_metric_bars",
    "plot_validation_profile_summary",
]
