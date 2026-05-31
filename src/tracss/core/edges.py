"""Profile-level edge detection for TraCSS.

This module defines explicit edge-selection strategies for one-dimensional
cross-sectional profiles sampled around a skeleton point.

Important terminology
---------------------
These functions detect *profile edges*, not complete anatomical tract-boundary
surfaces. A profile edge is an operational left/right location selected from a
sampled signed profile.

Implemented strategies
----------------------
``valid_extent``
    Select the most negative and most positive valid support samples.

``gradient_peak``
    Select side-specific strongest scalar transitions adjacent to the profile
    centre. This is a scalar-transition edge strategy.

``threshold_crossing``
    Select side-specific crossing points at a fraction between the centre value
    and the side endpoint value.

``half_max``
    Special case of ``threshold_crossing`` using a 0.5 fraction.

The separation between support-boundary, scalar-transition, and threshold
definitions is deliberate. It prevents the term "edge" from being overloaded in
methods text and validation analyses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]

ProfileEdgeStrategy = Literal[
    "valid_extent",
    "gradient_peak",
    "threshold_crossing",
    "half_max",
]


@dataclass(frozen=True)
class ProfileEdgePoint:
    """One selected profile-edge point."""

    side: Literal["left", "right"]
    offset_mm: float
    value: float
    sample_index: int
    gradient: float
    confidence: float
    status: str


@dataclass(frozen=True)
class ProfileEdges:
    """Detected left/right profile edges."""

    left: ProfileEdgePoint | None
    right: ProfileEdgePoint | None
    strategy: str
    status: str
    threshold_fraction: float | None = None

    @property
    def ok(self) -> bool:
        """Return True when both left and right edges were detected."""

        return self.left is not None and self.right is not None and self.status == "ok"

    @property
    def width_mm(self) -> float:
        """Signed right-left profile width in millimetres."""

        if self.left is None or self.right is None:
            return float("nan")
        return float(self.right.offset_mm - self.left.offset_mm)

    @property
    def mean_confidence(self) -> float:
        """Mean confidence across available edge points."""

        confidences = [
            edge.confidence
            for edge in (self.left, self.right)
            if edge is not None and np.isfinite(edge.confidence)
        ]
        if not confidences:
            return float("nan")
        return float(np.mean(confidences))

    def as_dict(self, *, prefix: str = "") -> dict[str, float | int | str | None]:
        """Return JSON/table-friendly edge metadata."""

        left = self.left
        right = self.right
        return {
            f"{prefix}edge_strategy": self.strategy,
            f"{prefix}edge_status": self.status,
            f"{prefix}edge_threshold_fraction": self.threshold_fraction,
            f"{prefix}edge_confidence": self.mean_confidence,
            f"{prefix}left_edge_offset_mm": left.offset_mm if left else np.nan,
            f"{prefix}left_edge_value": left.value if left else np.nan,
            f"{prefix}left_edge_sample_index": left.sample_index if left else -1,
            f"{prefix}left_edge_gradient": left.gradient if left else np.nan,
            f"{prefix}left_edge_confidence": left.confidence if left else np.nan,
            f"{prefix}right_edge_offset_mm": right.offset_mm if right else np.nan,
            f"{prefix}right_edge_value": right.value if right else np.nan,
            f"{prefix}right_edge_sample_index": right.sample_index if right else -1,
            f"{prefix}right_edge_gradient": right.gradient if right else np.nan,
            f"{prefix}right_edge_confidence": right.confidence if right else np.nan,
            f"{prefix}profile_width_mm": self.width_mm,
        }


def detect_profile_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    strategy: ProfileEdgeStrategy = "valid_extent",
    threshold_fraction: float = 0.5,
    eps: float = 1e-12,
) -> ProfileEdges:
    """Detect left and right profile edges using a named strategy."""

    vals, valids, offsets = validate_profile_edge_inputs(
        values,
        valid,
        offsets_mm,
    )
    if strategy == "valid_extent":
        return detect_valid_extent_edges(vals, valids, offsets, eps=eps)
    if strategy == "gradient_peak":
        return detect_gradient_peak_edges(vals, valids, offsets, eps=eps)
    if strategy == "threshold_crossing":
        return detect_threshold_crossing_edges(
            vals,
            valids,
            offsets,
            threshold_fraction=threshold_fraction,
            eps=eps,
        )
    if strategy == "half_max":
        return detect_threshold_crossing_edges(
            vals,
            valids,
            offsets,
            threshold_fraction=0.5,
            eps=eps,
            strategy_name="half_max",
        )
    raise ValueError(f"Unknown profile-edge strategy: {strategy!r}.")


def validate_profile_edge_inputs(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> tuple[FloatArray, BoolArray, FloatArray]:
    """Validate and coerce 1D profile arrays for edge detection."""

    vals, valids, offsets = _validate_profile_arrays_minimal(
        values,
        valid,
        offsets_mm,
    )
    if vals.size < 3:
        raise ValueError("At least three profile samples are required.")
    return vals, valids, offsets


def _validate_profile_arrays_minimal(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> tuple[FloatArray, BoolArray, FloatArray]:
    """Validate and coerce 1D profile arrays without edge-specific length rules."""

    vals = np.asarray(values, dtype=float).reshape(-1)
    valids = np.asarray(valid, dtype=bool).reshape(-1)
    offsets = np.asarray(offsets_mm, dtype=float).reshape(-1)

    if vals.ndim != 1 or valids.ndim != 1 or offsets.ndim != 1:
        raise ValueError("values, valid, and offsets_mm must be one-dimensional.")
    if not (vals.shape == valids.shape == offsets.shape):
        raise ValueError("values, valid, and offsets_mm must have matching shapes.")
    if vals.size == 0:
        raise ValueError("At least one profile sample is required.")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("offsets_mm contains non-finite values.")
    if not np.all(np.diff(offsets) > 0):
        raise ValueError("offsets_mm must be strictly increasing.")

    finite = np.isfinite(vals)
    return vals, valids & finite, offsets


def detect_valid_extent_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    eps: float = 1e-12,
) -> ProfileEdges:
    """Select the most negative and most positive valid side samples."""

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    left_indices, right_indices = valid_side_indices(valids, offsets)

    if left_indices.size == 0 or right_indices.size == 0:
        return _failed_edges("valid_extent", "missing_left_or_right_edge")

    left_idx = int(left_indices[np.argmin(offsets[left_indices])])
    right_idx = int(right_indices[np.argmax(offsets[right_indices])])
    scale = _profile_dynamic_range(vals, valids, eps=eps)

    return ProfileEdges(
        left=_edge_point(
            "left",
            left_idx,
            vals,
            offsets,
            gradient=_local_gradient(vals, offsets, left_idx),
            confidence=_value_separation_confidence(vals, valids, left_idx, eps=scale),
        ),
        right=_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradient=_local_gradient(vals, offsets, right_idx),
            confidence=_value_separation_confidence(vals, valids, right_idx, eps=scale),
        ),
        strategy="valid_extent",
        status="ok",
    )


def detect_gradient_peak_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    eps: float = 1e-12,
) -> ProfileEdges:
    """Detect side-specific strongest scalar-transition edges.

    The selected sample is the side sample adjacent to the interval with largest
    absolute derivative on that side of the centre. For the left side, this
    means the negative-offset sample immediately outside the strongest
    left-side transition. For the right side, this means the positive-offset
    sample immediately outside the strongest right-side transition.
    """

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    if np.sum(valids) < 3:
        return _failed_edges("gradient_peak", "insufficient_valid_samples")

    left_candidates = []
    right_candidates = []

    for idx in range(vals.size - 1):
        if not (valids[idx] and valids[idx + 1]):
            continue

        x0 = offsets[idx]
        x1 = offsets[idx + 1]
        if x1 <= x0:
            continue

        derivative = (vals[idx + 1] - vals[idx]) / (x1 - x0)
        magnitude = abs(float(derivative))

        if x0 < 0 <= x1 or x1 <= 0:
            sample_idx = idx
            if offsets[sample_idx] < 0:
                left_candidates.append((magnitude, abs(derivative), sample_idx))

        if x0 <= 0 < x1 or x0 >= 0:
            sample_idx = idx + 1
            if offsets[sample_idx] > 0:
                right_candidates.append((magnitude, abs(derivative), sample_idx))

    if not left_candidates or not right_candidates:
        return _failed_edges("gradient_peak", "missing_left_or_right_edge")

    left_idx = int(max(left_candidates, key=lambda item: item[0])[2])
    right_idx = int(max(right_candidates, key=lambda item: item[0])[2])

    scale = max(_profile_dynamic_range(vals, valids, eps=eps), eps)
    left_grad = _local_gradient(vals, offsets, left_idx)
    right_grad = _local_gradient(vals, offsets, right_idx)

    return ProfileEdges(
        left=_edge_point(
            "left",
            left_idx,
            vals,
            offsets,
            gradient=left_grad,
            confidence=min(abs(left_grad) / scale, 1.0),
        ),
        right=_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradient=right_grad,
            confidence=min(abs(right_grad) / scale, 1.0),
        ),
        strategy="gradient_peak",
        status="ok",
    )


def detect_threshold_crossing_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    threshold_fraction: float = 0.5,
    eps: float = 1e-12,
    strategy_name: str = "threshold_crossing",
) -> ProfileEdges:
    """Detect edges by side-specific centre-to-endpoint threshold crossings.

    For each side, this identifies the valid sample whose value is closest to
    the target value:

    ``target = centre + threshold_fraction * (side_endpoint - centre)``

    where the side endpoint is the valid-support edge on that side.
    """

    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction <= 1:
        raise ValueError("threshold_fraction must lie in [0, 1].")

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    support_edges = detect_valid_extent_edges(vals, valids, offsets, eps=eps)
    if not support_edges.ok:
        return _failed_edges(strategy_name, support_edges.status)

    centre = interpolate_profile_centre(vals, valids, offsets)
    if not np.isfinite(centre):
        return _failed_edges(strategy_name, "missing_centre_value")

    left_indices, right_indices = valid_side_indices(valids, offsets)
    left_target = centre + threshold_fraction * (support_edges.left.value - centre)
    right_target = centre + threshold_fraction * (support_edges.right.value - centre)

    left_idx = _closest_value_index(vals, left_indices, target=left_target)
    right_idx = _closest_value_index(vals, right_indices, target=right_target)
    if left_idx is None or right_idx is None:
        return _failed_edges(strategy_name, "missing_left_or_right_edge")

    scale = _profile_dynamic_range(vals, valids, eps=eps)

    return ProfileEdges(
        left=_edge_point(
            "left",
            left_idx,
            vals,
            offsets,
            gradient=_local_gradient(vals, offsets, left_idx),
            confidence=_threshold_confidence(vals[left_idx], left_target, scale),
        ),
        right=_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradient=_local_gradient(vals, offsets, right_idx),
            confidence=_threshold_confidence(vals[right_idx], right_target, scale),
        ),
        strategy=strategy_name,
        status="ok",
        threshold_fraction=float(threshold_fraction),
    )


def valid_side_indices(
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
    """Return valid negative-offset and positive-offset sample indices."""

    valids = np.asarray(valid, dtype=bool).reshape(-1)
    offsets = np.asarray(offsets_mm, dtype=float).reshape(-1)
    if valids.shape != offsets.shape:
        raise ValueError("valid and offsets_mm must have matching shapes.")
    left = np.flatnonzero(valids & (offsets < 0))
    right = np.flatnonzero(valids & (offsets > 0))
    return left, right


def interpolate_profile_centre(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> float:
    """Interpolate profile value at signed offset zero.

    Centre interpolation is intentionally less restrictive than edge detection:
    it only requires at least one finite valid sample at zero, or two finite
    valid samples that straddle zero.
    """

    vals, valids, offsets = _validate_profile_arrays_minimal(
        values,
        valid,
        offsets_mm,
    )
    valid_offsets = offsets[valids]
    valid_values = vals[valids]

    if valid_offsets.size == 0:
        return float("nan")

    zero_match = np.isclose(valid_offsets, 0.0)
    if np.any(zero_match):
        return float(valid_values[np.flatnonzero(zero_match)[0]])

    if valid_offsets.size < 2:
        return float("nan")
    if np.min(valid_offsets) > 0 or np.max(valid_offsets) < 0:
        return float("nan")

    order = np.argsort(valid_offsets)
    return float(np.interp(0.0, valid_offsets[order], valid_values[order]))


def edge_table_from_profiles(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    strategy: ProfileEdgeStrategy = "valid_extent",
    threshold_fraction: float = 0.5,
) -> pd.DataFrame:
    """Return one-row-per-profile edge metadata from profile matrices."""

    vals = np.asarray(values, dtype=float)
    valids = np.asarray(valid, dtype=bool)
    offsets = np.asarray(offsets_mm, dtype=float).reshape(-1)

    if vals.ndim != 2:
        raise ValueError("values must have shape (n_profiles, n_offsets).")
    if valids.shape != vals.shape:
        raise ValueError("valid must match values shape.")
    if offsets.shape != (vals.shape[1],):
        raise ValueError("offsets_mm length must match profile width.")

    rows = []
    for profile_index in range(vals.shape[0]):
        edges = detect_profile_edges(
            vals[profile_index],
            valids[profile_index],
            offsets,
            strategy=strategy,
            threshold_fraction=threshold_fraction,
        )
        rows.append(
            {
                "profile_row": profile_index,
                **edges.as_dict(),
            }
        )
    return pd.DataFrame.from_records(rows)


def _edge_point(
    side: Literal["left", "right"],
    index: int,
    values: FloatArray,
    offsets: FloatArray,
    *,
    gradient: float,
    confidence: float,
) -> ProfileEdgePoint:
    return ProfileEdgePoint(
        side=side,
        offset_mm=float(offsets[index]),
        value=float(values[index]),
        sample_index=int(index),
        gradient=float(gradient),
        confidence=float(confidence),
        status="ok",
    )


def _failed_edges(strategy: str, status: str) -> ProfileEdges:
    return ProfileEdges(
        left=None,
        right=None,
        strategy=strategy,
        status=status,
    )


def _profile_dynamic_range(
    values: FloatArray,
    valid: BoolArray,
    *,
    eps: float,
) -> float:
    vals = values[valid]
    if vals.size == 0:
        return float(eps)
    dynamic_range = float(np.nanmax(vals) - np.nanmin(vals))
    return max(dynamic_range, float(eps))


def _local_gradient(values: FloatArray, offsets: FloatArray, index: int) -> float:
    if index <= 0:
        return float((values[1] - values[0]) / (offsets[1] - offsets[0]))
    if index >= values.size - 1:
        return float((values[-1] - values[-2]) / (offsets[-1] - offsets[-2]))
    return float(
        (values[index + 1] - values[index - 1])
        / (offsets[index + 1] - offsets[index - 1])
    )


def _value_separation_confidence(
    values: FloatArray,
    valid: BoolArray,
    index: int,
    *,
    eps: float,
) -> float:
    centre = np.nanmedian(values[valid])
    return float(min(abs(values[index] - centre) / max(eps, 1e-12), 1.0))


def _threshold_confidence(value: float, target: float, scale: float) -> float:
    if scale <= 0 or not np.isfinite(scale):
        return float("nan")
    error = abs(value - target) / scale
    return float(max(0.0, 1.0 - error))


def _closest_value_index(
    values: FloatArray,
    indices: NDArray[np.integer],
    *,
    target: float,
) -> int | None:
    if indices.size == 0:
        return None
    distance = np.abs(values[indices] - target)
    if not np.all(np.isfinite(distance)):
        finite = np.isfinite(distance)
        if not np.any(finite):
            return None
        indices = indices[finite]
        distance = distance[finite]
    return int(indices[np.argmin(distance)])
