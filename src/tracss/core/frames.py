"""Stable tract-centred cross-sectional frames.

A single Hessian or gradient-derived normal vector is not sufficient for signed
cross-sectional TraCSS features. It may be perpendicular to the tract but still
rotate within the normal plane. That makes signed left/right or asymmetry features
anatomically ambiguous.

This module constructs an explicit local frame:

    tangent axis t
    primary cross-sectional axis u
    secondary cross-sectional axis v = t x u

The primary axis is anchored to one or more anatomical/reference axes projected
into the plane perpendicular to the tract tangent, then sign-regularised along
the ordered skeleton. This gives a reproducible signed sampling axis when the
skeleton coordinates are ordered along a tract.

Important limitation
--------------------
This module currently assumes skeleton coordinates are ordered along a tract or tract
segment. Unordered skeleton masks should be converted to ordered tract segments
before signed asymmetry features are interpreted anatomically.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import normalise_vectors, validate_spacing

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class CrossSectionFrame:
    """Ordered tract-centred cross-sectional frame."""

    coordinates: FloatArray
    tangents: FloatArray
    primary_axis: FloatArray
    secondary_axis: FloatArray
    valid: BoolArray
    selected_reference_axis: NDArray[np.integer]
    reference_projection_norm: FloatArray
    tangent_alignment: FloatArray
    twist_angle_degrees: FloatArray
    method: str = "reference_guided_continuous_frame"

    @property
    def n_points(self) -> int:
        """Number of frame points."""

        return int(self.coordinates.shape[0])

    def as_table(self) -> pd.DataFrame:
        """Return point-wise frame diagnostics."""

        return pd.DataFrame(
            {
                "frame_index": np.arange(self.n_points, dtype=int),
                "i": self.coordinates[:, 0],
                "j": self.coordinates[:, 1],
                "k": self.coordinates[:, 2],
                "tangent_i": self.tangents[:, 0],
                "tangent_j": self.tangents[:, 1],
                "tangent_k": self.tangents[:, 2],
                "primary_i": self.primary_axis[:, 0],
                "primary_j": self.primary_axis[:, 1],
                "primary_k": self.primary_axis[:, 2],
                "secondary_i": self.secondary_axis[:, 0],
                "secondary_j": self.secondary_axis[:, 1],
                "secondary_k": self.secondary_axis[:, 2],
                "frame_valid": self.valid,
                "selected_reference_axis": self.selected_reference_axis,
                "reference_projection_norm": self.reference_projection_norm,
                "tangent_alignment": self.tangent_alignment,
                "twist_angle_degrees": self.twist_angle_degrees,
            }
        )


def estimate_ordered_tangents(
    coordinates: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """Estimate local tangents from ordered skeleton coordinates.

    Tangents are estimated by one-sided differences at endpoints and
     central differences in the interior.
    Coordinates are voxel-index coordinates; spacing converts them to
     physical mm before tangent estimation.
    """

    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coordinates must have shape (n_points, 3).")
    if coords.shape[0] < 2:
        raise ValueError("At least two ordered coordinates are required.")

    sp = np.asarray(validate_spacing(spacing), dtype=float)
    coords_mm = coords * sp

    tangents = np.zeros_like(coords_mm)
    tangents[0] = coords_mm[1] - coords_mm[0]
    tangents[-1] = coords_mm[-1] - coords_mm[-2]
    if coords.shape[0] > 2:
        tangents[1:-1] = coords_mm[2:] - coords_mm[:-2]

    return normalise_vectors(tangents)


def build_reference_guided_frame(
    coordinates: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    reference_axes: ArrayLike = (
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
    ),
    previous_primary_axis: ArrayLike | None = None,
    min_projection_norm: float = 1e-6,
    enforce_continuity: bool = True,
) -> CrossSectionFrame:
    """Build a stable signed cross-sectional frame along an ordered skeleton.

    Parameters
    ----------
    coordinates:
        Ordered skeleton coordinates with shape ``(n_points, 3)``.
    spacing:
        Voxel sizes in millimetres.
    reference_axes:
        Ordered anatomical/template axes used to define the primary
        cross-sectional direction. Each axis is projected into the normal plane.
        Use axes defined in a common image/template coordinate system.
    previous_primary_axis:
        Optional initial orientation anchor. If supplied, it is projected into
        the first normal plane and used to initialise continuity.
    min_projection_norm:
        Minimum norm after projecting a reference axis into the normal plane.
    enforce_continuity:
        If true, orient signs and choose fallback axes to minimise frame twists
        along the tract.

    Returns
    -------
    CrossSectionFrame
        Tangent, primary, and secondary axes plus diagnostics.
    """

    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coordinates must have shape (n_points, 3).")
    if coords.shape[0] < 2:
        raise ValueError("At least two ordered coordinates are required.")
    if not np.isfinite(min_projection_norm) or min_projection_norm <= 0:
        raise ValueError("min_projection_norm must be finite and positive.")

    ref_axes = np.asarray(reference_axes, dtype=float)
    if ref_axes.ndim != 2 or ref_axes.shape[1] != 3 or ref_axes.shape[0] == 0:
        raise ValueError("reference_axes must have shape (n_axes, 3).")
    ref_axes = normalise_vectors(ref_axes)
    if not np.all(np.isfinite(ref_axes)):
        raise ValueError("reference_axes contains non-finite or zero vectors.")

    tangents = estimate_ordered_tangents(coords, spacing=spacing)

    primary = np.zeros_like(tangents)
    secondary = np.zeros_like(tangents)
    selected = np.full(coords.shape[0], -1, dtype=int)
    projection_norm = np.zeros(coords.shape[0], dtype=float)
    tangent_alignment = np.ones(coords.shape[0], dtype=float)
    twist = np.zeros(coords.shape[0], dtype=float)
    valid = np.zeros(coords.shape[0], dtype=bool)

    prev_axis = None
    if previous_primary_axis is not None:
        prev_raw = np.asarray(previous_primary_axis, dtype=float).reshape(3)
        prev_axis = _project_to_plane(prev_raw, tangents[0])
        prev_norm = float(np.linalg.norm(prev_axis))
        if prev_norm >= min_projection_norm:
            prev_axis = prev_axis / prev_norm
        else:
            prev_axis = None

    for idx, tangent in enumerate(tangents):
        candidates = []
        for ref_idx, ref_axis in enumerate(ref_axes):
            projected = _project_to_plane(ref_axis, tangent)
            norm = float(np.linalg.norm(projected))
            if norm < min_projection_norm:
                continue
            axis = projected / norm
            alignment = float(abs(np.dot(ref_axis, tangent)))
            candidates.append((ref_idx, axis, norm, alignment))

        if not candidates:
            continue

        if idx == 0 or not enforce_continuity:
            if prev_axis is None:
                choice = max(candidates, key=lambda item: item[2])
                axis = choice[1]
            else:
                choice = max(
                    candidates,
                    key=lambda item: abs(float(np.dot(item[1], prev_axis))),
                )
                axis = choice[1]
                if np.dot(axis, prev_axis) < 0:
                    axis = -axis
        else:
            transported = _project_to_plane(primary[idx - 1], tangent)
            transported_norm = float(np.linalg.norm(transported))
            if transported_norm >= min_projection_norm:
                transported = transported / transported_norm
                choice = max(
                    candidates,
                    key=lambda item: abs(float(np.dot(item[1], transported))),
                )
                axis = choice[1]
                if np.dot(axis, transported) < 0:
                    axis = -axis
                twist[idx] = _angle_degrees(axis, transported)
            else:
                choice = max(candidates, key=lambda item: item[2])
                axis = choice[1]

        primary[idx] = normalise_vectors(axis)
        secondary[idx] = normalise_vectors(np.cross(tangent, primary[idx]))
        primary[idx] = normalise_vectors(np.cross(secondary[idx], tangent))

        selected[idx] = int(choice[0])
        projection_norm[idx] = float(choice[2])
        tangent_alignment[idx] = float(choice[3])
        valid[idx] = (
            np.isfinite(primary[idx]).all()
            and np.isfinite(secondary[idx]).all()
            and np.linalg.norm(primary[idx]) > 0
            and np.linalg.norm(secondary[idx]) > 0
        )

    return CrossSectionFrame(
        coordinates=coords,
        tangents=tangents,
        primary_axis=primary,
        secondary_axis=secondary,
        valid=valid,
        selected_reference_axis=selected,
        reference_projection_norm=projection_norm,
        tangent_alignment=tangent_alignment,
        twist_angle_degrees=twist,
    )


def frame_quality_summary(frame: CrossSectionFrame) -> dict[str, float | int | str]:
    """Summarise frame validity and continuity."""

    valid = frame.valid.astype(bool)
    twist = frame.twist_angle_degrees[valid]
    return {
        "method": frame.method,
        "n_points": frame.n_points,
        "n_valid": int(np.sum(valid)),
        "valid_fraction": float(np.mean(valid)) if frame.n_points else np.nan,
        "mean_reference_projection_norm": float(
            np.mean(frame.reference_projection_norm[valid])
        )
        if np.any(valid)
        else np.nan,
        "mean_tangent_alignment": float(np.mean(frame.tangent_alignment[valid]))
        if np.any(valid)
        else np.nan,
        "mean_twist_angle_degrees": float(np.mean(twist)) if twist.size else np.nan,
        "median_twist_angle_degrees": float(np.median(twist)) if twist.size else np.nan,
        "p95_twist_angle_degrees": float(np.quantile(twist, 0.95))
        if twist.size
        else np.nan,
        "max_twist_angle_degrees": float(np.max(twist)) if twist.size else np.nan,
    }


def compare_frames(
    observed: CrossSectionFrame,
    expected: CrossSectionFrame,
) -> pd.DataFrame:
    """Compare two frames point-wise by axis and tangent agreement.

    The two frames must have the same number of ordered points.
    """

    if observed.n_points != expected.n_points:
        raise ValueError("observed and expected frames must have the same n_points.")

    primary_dot = np.abs(np.sum(observed.primary_axis * expected.primary_axis, axis=1))
    secondary_dot = np.abs(
        np.sum(observed.secondary_axis * expected.secondary_axis, axis=1)
    )
    tangent_dot = np.abs(np.sum(observed.tangents * expected.tangents, axis=1))

    primary_dot = np.clip(primary_dot, 0.0, 1.0)
    secondary_dot = np.clip(secondary_dot, 0.0, 1.0)
    tangent_dot = np.clip(tangent_dot, 0.0, 1.0)

    return pd.DataFrame(
        {
            "frame_index": np.arange(observed.n_points, dtype=int),
            "observed_valid": observed.valid,
            "expected_valid": expected.valid,
            "primary_axis_angle_degrees": np.degrees(np.arccos(primary_dot)),
            "secondary_axis_angle_degrees": np.degrees(np.arccos(secondary_dot)),
            "tangent_angle_degrees": np.degrees(np.arccos(tangent_dot)),
            "observed_twist_angle_degrees": observed.twist_angle_degrees,
            "expected_twist_angle_degrees": expected.twist_angle_degrees,
        }
    )


def _project_to_plane(
    vector: NDArray[np.floating], normal: NDArray[np.floating]
) -> FloatArray:
    v = np.asarray(vector, dtype=float)
    n = np.asarray(normal, dtype=float)
    return v - np.dot(v, n) * n


def _angle_degrees(a: NDArray[np.floating], b: NDArray[np.floating]) -> float:
    dot = float(np.dot(a, b))
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))
