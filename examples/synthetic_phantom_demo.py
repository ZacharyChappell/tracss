"""Interactive synthetic phantom demo for Spyder/manual inspection."""

from __future__ import annotations

import matplotlib.pyplot as plt

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    sample_profiles,
)
from tracss.synthetic import (
    PhantomConfig,
    ScalarProfile,
    add_gaussian_noise,
    make_curved_cylinder,
)


def main() -> None:
    phantom = make_curved_cylinder(
        PhantomConfig(
            kind="curved_cylinder",
            shape=(64, 64, 64),
            radius_mm=5.0,
            curve_amplitude_mm=7.0,
            profile=ScalarProfile(
                kind="asymmetric_linear",
                radius_mm=5.0,
                centre_value=1.0,
                edge_value=0.2,
                asymmetry=0.25,
            ),
        )
    )
    phantom = add_gaussian_noise(phantom, sigma=0.03, seed=20260529)

    coords = phantom.ground_truth.skeleton_coordinates
    normals = phantom.ground_truth.normals
    offsets = make_offsets_mm(radius_mm=6.0, step_mm=0.5)

    profiles = sample_profiles(
        phantom.scalar,
        skeleton_coordinates=coords,
        normals=normals,
        offsets_mm=offsets,
        spacing=phantom.spacing,
        mask=phantom.mask,
    )
    features = extract_profile_features(
        profiles,
        config=FeatureExtractionConfig(edge_strategy="valid_extent"),
        map_name="synthetic_scalar",
    )

    print(phantom.summary())
    print(features.head())
    print(features.describe())

    middle = profiles.n_profiles // 2

    fig, ax = plt.subplots()
    ax.plot(profiles.offsets_mm, profiles.values[middle], marker="o")
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel("Scalar value")
    ax.set_title("Curved phantom: sampled cross-sectional profile")
    ax.grid(True)

    fig, ax = plt.subplots()
    ax.plot(features["centre_value"], label="centre")
    ax.plot(features["left_edge_value"], label="left edge")
    ax.plot(features["right_edge_value"], label="right edge")
    ax.set_xlabel("Skeleton index")
    ax.set_ylabel("Feature value")
    ax.set_title("Extracted TraCSS features along skeleton")
    ax.legend()
    ax.grid(True)

    centre_slice = phantom.shape[0] // 2
    fig, ax = plt.subplots()
    ax.imshow(phantom.scalar[centre_slice].T, origin="lower")
    ax.set_title("Scalar image, centre x-slice")
    ax.set_xlabel("j")
    ax.set_ylabel("k")

    plt.show()


if __name__ == "__main__":
    main()
