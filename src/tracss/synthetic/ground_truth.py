"""Ground-truth containers for TraCSS synthetic phantoms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class PhantomGroundTruth:
    """Ground-truth geometry and scalar-profile metadata for a phantom."""

    skeleton_coordinates: NDArray[np.integer]
    tangents: FloatArray
    normals: FloatArray
    radial_distance_mm: FloatArray
    longitudinal_position_mm: FloatArray
    tract_mask: BoolArray
    skeleton_mask: BoolArray
    scalar_profile_name: str
    metadata: dict[str, Any]

    def to_profile_table(self) -> pd.DataFrame:
        """Return skeleton-indexed ground truth as a tabular object."""

        coords = self.skeleton_coordinates
        return pd.DataFrame(
            {
                "skeleton_index": np.arange(coords.shape[0], dtype=int),
                "i": coords[:, 0].astype(int),
                "j": coords[:, 1].astype(int),
                "k": coords[:, 2].astype(int),
                "tangent_i": self.tangents[:, 0],
                "tangent_j": self.tangents[:, 1],
                "tangent_k": self.tangents[:, 2],
                "normal_i": self.normals[:, 0],
                "normal_j": self.normals[:, 1],
                "normal_k": self.normals[:, 2],
                "position_mm": self.longitudinal_position_mm,
            }
        )


@dataclass(frozen=True)
class SyntheticPhantom:
    """Synthetic phantom images and ground-truth metadata."""

    reference: FloatArray
    scalar: FloatArray
    mask: BoolArray
    spacing: tuple[float, float, float]
    ground_truth: PhantomGroundTruth

    @property
    def shape(self) -> tuple[int, int, int]:
        """Image shape."""

        return self.reference.shape

    def summary(self) -> dict[str, Any]:
        """Return a compact phantom summary."""

        return {
            "shape": self.shape,
            "spacing": self.spacing,
            "n_mask_voxels": int(np.sum(self.mask)),
            "n_skeleton_voxels": int(self.ground_truth.skeleton_coordinates.shape[0]),
            "scalar_profile_name": self.ground_truth.scalar_profile_name,
            **self.ground_truth.metadata,
        }
