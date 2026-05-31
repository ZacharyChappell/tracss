"""Interactive TraCSS plotting demo.

Run this in Spyder or from the command line to inspect synthetic profiles,
image overlays, QC summaries, and validation metrics.

No private data are required.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    profiles_to_long_dataframe,
    sample_profiles,
)
from tracss.plotting import (
    plot_feature_along_skeleton,
    plot_feature_recovery,
    plot_image_slice,
    plot_mask_overlay,
    plot_profile_samples,
    plot_qc_flag_fractions,
    plot_skeleton_overlay,
    plot_validation_case_metric,
    plot_validation_profile_summary,
)
from tracss.qc import (
    QCThresholds,
    build_subject_qc_report,
    skeleton_coordinates_to_mask,
)
from tracss.synthetic import PhantomConfig, ScalarProfile, make_curved_cylinder
from tracss.workflows import (
    SyntheticValidationCase,
    SyntheticValidationConfig,
    run_synthetic_validation,
)


def main() -> None:
    phantom = make_curved_cylinder(
        PhantomConfig(
            kind="curved_cylinder",
            shape=(48, 48, 48),
            radius_mm=4.0,
            curve_amplitude_mm=5.0,
            profile=ScalarProfile(
                kind="asymmetric_linear",
                radius_mm=4.0,
                centre_value=1.0,
                edge_value=0.2,
                asymmetry=0.2,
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
        map_name="synthetic_scalar",
    )
    feature_table.insert(0, "subject_id", "synthetic-001")

    profile_table = profiles_to_long_dataframe(profiles, value_name="value")
    profile_table.insert(0, "map_name", "synthetic_scalar")
    profile_table.insert(0, "subject_id", "synthetic-001")

    skeleton = skeleton_coordinates_to_mask(
        phantom.ground_truth.skeleton_coordinates,
        phantom.shape,
    )
    normal_field = np.zeros(phantom.shape + (3,), dtype=float)
    coords = phantom.ground_truth.skeleton_coordinates
    normal_field[tuple(coords.T)] = phantom.ground_truth.normals

    qc_report = build_subject_qc_report(
        subject_id="synthetic-001",
        feature_table=feature_table,
        profile_table=profile_table,
        skeleton=skeleton,
        normals=normal_field,
        mask=phantom.mask,
        spacing=phantom.spacing,
        thresholds=QCThresholds(),
    )

    plot_image_slice(phantom.scalar, axis=0, title="Synthetic scalar slice")
    plot_mask_overlay(phantom.scalar, phantom.mask, axis=0)
    plot_skeleton_overlay(phantom.scalar, skeleton, mask=phantom.mask, axis=0)
    plot_profile_samples(profiles, max_profiles=6)
    plot_feature_along_skeleton(feature_table, feature="centre_value")

    if qc_report.skeleton_flag_summary is not None:
        plot_qc_flag_fractions(qc_report.skeleton_flag_summary)

    validation_case = SyntheticValidationCase(
        name="curved_asymmetric",
        phantom_config=phantom.ground_truth.metadata_to_config
        if hasattr(phantom.ground_truth, "metadata_to_config")
        else PhantomConfig(
            kind="curved_cylinder",
            shape=(48, 48, 48),
            radius_mm=4.0,
            curve_amplitude_mm=5.0,
            profile=ScalarProfile(
                kind="asymmetric_linear",
                radius_mm=4.0,
                centre_value=1.0,
                edge_value=0.2,
                asymmetry=0.2,
            ),
        ),
    )
    validation = run_synthetic_validation(
        [validation_case],
        config=SyntheticValidationConfig(
            sampling_radius_mm=4.0,
            sampling_step_mm=1.0,
            write_outputs=False,
        ),
    )
    plot_validation_case_metric(validation.case_table, metric="centre_mae")
    plot_feature_recovery(
        validation.feature_table,
        feature="centre_value",
        expected=1.0,
    )
    plot_validation_profile_summary(validation.profile_table)

    plt.show()


if __name__ == "__main__":
    main()
