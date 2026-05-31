"""Manual TraCSS core demonstration.

This script is intended for interactive use in Spyder. It creates a simple
synthetic scalar field, defines a straight skeleton, samples cross-sectional
profiles, extracts features, and plots the results.

It does not require private data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    profile_valid_fraction,
    sample_profiles,
)


def make_radial_toy_image(
    shape: tuple[int, int, int] = (64, 64, 64),
    centre_y: float = 32.0,
    centre_z: float = 32.0,
    radius: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a simple straight cylindrical tract-like scalar image.

    The skeleton runs along axis 0. The scalar value is highest at the centre
    and falls linearly towards the tract boundary.
    """

    grid = np.indices(shape, dtype=float)
    y = grid[1] - centre_y
    z = grid[2] - centre_z
    radial_distance = np.sqrt(y**2 + z**2)

    mask = radial_distance <= radius
    image = np.zeros(shape, dtype=float)
    image[mask] = 1.0 - radial_distance[mask] / radius

    return image, mask


def make_straight_skeleton(
    x_start: int = 12,
    x_stop: int = 52,
    y: int = 32,
    z: int = 32,
) -> np.ndarray:
    """Create integer skeleton coordinates for a straight tract."""

    x = np.arange(x_start, x_stop + 1, dtype=int)
    return np.column_stack([x, np.full_like(x, y), np.full_like(x, z)])


def main() -> None:
    image, mask = make_radial_toy_image()
    skeleton_coordinates = make_straight_skeleton()

    # For this toy tract, sample along the y-axis through the cylinder.
    normals = np.zeros((skeleton_coordinates.shape[0], 3), dtype=float)
    normals[:, 1] = 1.0

    offsets_mm = make_offsets_mm(radius_mm=10.0, step_mm=1.0)

    profiles = sample_profiles(
        image=image,
        skeleton_coordinates=skeleton_coordinates,
        normals=normals,
        offsets_mm=offsets_mm,
        spacing=(1.0, 1.0, 1.0),
        mask=mask,
    )

    features = extract_profile_features(
        profiles,
        config=FeatureExtractionConfig(edge_strategy="valid_extent"),
        map_name="toy_radial_scalar",
    )

    print(features.head())
    print()
    print(features.describe(include="all"))

    middle = profiles.n_profiles // 2

    fig, ax = plt.subplots()
    ax.plot(
        profiles.offsets_mm,
        profiles.values[middle],
        marker="o",
    )
    ax.set_xlabel("Offset from skeleton (mm)")
    ax.set_ylabel("Scalar value")
    ax.set_title("Example TraCSS cross-sectional profile")
    ax.grid(True)

    fig, ax = plt.subplots()
    ax.plot(profile_valid_fraction(profiles), marker=".")
    ax.set_xlabel("Skeleton index")
    ax.set_ylabel("Valid profile fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Profile validity along skeleton")
    ax.grid(True)

    fig, ax = plt.subplots()
    centre_slice = image.shape[0] // 2
    ax.imshow(image[centre_slice, :, :].T, origin="lower")
    ax.set_title("Toy scalar image, x-centre slice")
    ax.set_xlabel("y")
    ax.set_ylabel("z")

    plt.show()


if __name__ == "__main__":
    main()
