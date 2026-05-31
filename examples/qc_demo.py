"""TraCSS QC demo using a synthetic phantom.

This example creates a synthetic tract, samples profiles using ground-truth
geometry, extracts features, builds a QC report, and writes public-safe QC
outputs under outputs/qc_demo/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    sample_profiles,
)
from tracss.qc import (
    QCThresholds,
    build_subject_qc_report,
    skeleton_coordinates_to_mask,
    write_subject_qc_report,
)
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder


def main() -> None:
    out_dir = Path("outputs/qc_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(40, 40, 40),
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

    features = extract_profile_features(
        profiles,
        config=FeatureExtractionConfig(edge_strategy="valid_extent"),
        map_name="synthetic_scalar",
    )
    features.insert(0, "subject_id", "synthetic-001")

    # Deliberately corrupt one row to demonstrate a QC failure.
    features.loc[features.index[-1], "valid_fraction"] = 0.0
    features.loc[features.index[-1], "qc_pass"] = False

    skeleton = skeleton_coordinates_to_mask(
        phantom.ground_truth.skeleton_coordinates,
        phantom.shape,
    )
    normals = np.zeros(phantom.shape + (3,), dtype=float)
    coords = phantom.ground_truth.skeleton_coordinates
    normals[tuple(coords.T)] = phantom.ground_truth.normals

    report = build_subject_qc_report(
        subject_id="synthetic-001",
        feature_table=features,
        profile_table=None,
        skeleton=skeleton,
        normals=normals,
        mask=phantom.mask,
        spacing=phantom.spacing,
        thresholds=QCThresholds(
            min_valid_fraction=0.80,
            warn_feature_failure_fraction=0.01,
        ),
    )

    paths = write_subject_qc_report(report, out_dir, overwrite=True)

    print("QC passed:", report.passed)
    print("QC summary:", report.summary)
    print("Wrote:", paths)


if __name__ == "__main__":
    main()
