"""Profile-level edge detection for TraCSS.

These functions detect *profile edges*, not complete anatomical tract-boundary
 surfaces.A profile edge is an operational left/right location selected from a
 sampled signed profile.

Implemented strategies
----------------------
``valid_extent``
    Select the most negative and most positive valid support samples. This is a mask/
     support-boundary strategy.

``gradient_peak``
    Select the side-specific strongest single first-difference transition. This is a
     simple scalar-transition baseline and is NOT the main tissue-boundary detector.

``threshold_crossing``
    Select side-specific crossing points at a fraction between the centre value and the
     side endpoint value.

``half_max``
    Special case of ``threshold_crossing`` using a 0.5 fraction.

``boundary_change_point``
    Select side-specific candidate boundaries that maximise a local two-window
     regime-change score. This is intended to approximate a visually interpretable
     tissue-contrast edge: a stable transition between aninner profile regime and an
     outer profile regime, not merely an isolated spike.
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
    "boundary_change_point",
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

    def as_dict(self, prefix: str | None = None) -> dict[str, object]:
        """Return this edge point as a flat dictionary."""

        name = prefix or f"{self.side}_edge"
        return {
            f"{name}_offset_mm": self.offset_mm,
            f"{name}_value": self.value,
            f"{name}_sample_index": self.sample_index,
            f"{name}_gradient": self.gradient,
            f"{name}_confidence": self.confidence,
            f"{name}_status": self.status,
        }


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
        """Distance between detected left and right edges."""

        if not self.ok or self.left is None or self.right is None:
            return float("nan")
        return float(self.right.offset_mm - self.left.offset_mm)

    def _edge_confidence(self) -> float:
        """Return mean confidence across detected left/right edges."""

        confidences = [
            point.confidence
            for point in (self.left, self.right)
            if point is not None and np.isfinite(point.confidence)
        ]
        if not confidences:
            return float("nan")
        return float(np.mean(confidences))

    def as_dict(self) -> dict[str, object]:
        """Return detected edges using the public feature-table schema."""

        row: dict[str, object] = {
            "edge_strategy": self.strategy,
            "edge_status": self.status,
            "edge_threshold_fraction": self.threshold_fraction,
            "edge_confidence": self._edge_confidence(),
            "profile_width_mm": self.width_mm,
        }

        for side_name, point in (("left_edge", self.left), ("right_edge", self.right)):
            if point is None:
                row.update(
                    {
                        f"{side_name}_offset_mm": np.nan,
                        f"{side_name}_value": np.nan,
                        f"{side_name}_sample_index": pd.NA,
                        f"{side_name}_gradient": np.nan,
                        f"{side_name}_confidence": np.nan,
                        f"{side_name}_status": "missing",
                    }
                )
            else:
                row.update(point.as_dict(prefix=side_name))

        return row


def validate_profile_edge_inputs(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> tuple[FloatArray, BoolArray, FloatArray]:
    """Validate and coerce 1D profile arrays."""

    vals = np.asarray(values, dtype=float).reshape(-1)
    valids = np.asarray(valid, dtype=bool).reshape(-1)
    offsets = np.asarray(offsets_mm, dtype=float).reshape(-1)

    if vals.ndim != 1 or valids.ndim != 1 or offsets.ndim != 1:
        raise ValueError("values, valid, and offsets_mm must be one-dimensional.")
    if not (vals.shape == valids.shape == offsets.shape):
        raise ValueError("values, valid, and offsets_mm must have matching shapes.")
    if vals.size < 2:
        raise ValueError("At least two profile samples are required.")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("offsets_mm must be finite.")
    if not np.all(np.diff(offsets) > 0):
        raise ValueError("offsets_mm must be strictly increasing.")

    valids = valids & np.isfinite(vals)
    return vals, valids, offsets


def valid_side_indices(
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
    """Return valid negative- and positive-offset sample indices."""

    valids = np.asarray(valid, dtype=bool).reshape(-1)
    offsets = np.asarray(offsets_mm, dtype=float).reshape(-1)
    if valids.shape != offsets.shape:
        raise ValueError("valid and offsets_mm must have matching shapes.")

    left = np.flatnonzero(valids & (offsets < 0))
    right = np.flatnonzero(valids & (offsets > 0))
    return left.astype(int), right.astype(int)


def interpolate_profile_centre(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> float:
    """Return profile value at offset 0, interpolating if zero is absent."""

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    exact_zero = np.flatnonzero(valids & np.isclose(offsets, 0.0))
    if exact_zero.size:
        return float(vals[int(exact_zero[0])])

    usable = valids & np.isfinite(vals)
    if not np.any(offsets[usable] < 0) or not np.any(offsets[usable] > 0):
        raise ValueError("Valid samples must span zero to interpolate centre value.")

    return float(np.interp(0.0, offsets[usable], vals[usable]))


def detect_valid_extent_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> ProfileEdges:
    """Detect mask/support-boundary edges."""

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    left, right = valid_side_indices(valids, offsets)
    if left.size == 0 or right.size == 0:
        return ProfileEdges(None, None, "valid_extent", "missing_left_or_right_edge")

    gradients = _sample_gradients(vals, offsets)
    left_idx = int(left[0])
    right_idx = int(right[-1])

    return ProfileEdges(
        left=_make_edge_point("left", left_idx, vals, offsets, gradients, 1.0, "ok"),
        right=_make_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradients,
            1.0,
            "ok",
        ),
        strategy="valid_extent",
        status="ok",
    )


def detect_gradient_peak_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
) -> ProfileEdges:
    """Detect strongest single-transition edges on each side.

    This is retained as a simple scalar-transition baseline. It is intentionally
    less robust than ``boundary_change_point`` because it can select isolated
    spikes.
    """

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    left_idx = _strongest_transition_index(vals, valids, offsets, side="left")
    right_idx = _strongest_transition_index(vals, valids, offsets, side="right")
    if left_idx is None or right_idx is None:
        return ProfileEdges(None, None, "gradient_peak", "missing_left_or_right_edge")

    gradients = _sample_gradients(vals, offsets)
    max_grad = np.nanmax(np.abs(gradients[valids]))
    denom = max(float(max_grad), 1e-12)

    return ProfileEdges(
        left=_make_edge_point(
            "left",
            left_idx,
            vals,
            offsets,
            gradients,
            abs(float(gradients[left_idx])) / denom,
            "ok",
        ),
        right=_make_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradients,
            abs(float(gradients[right_idx])) / denom,
            "ok",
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
) -> ProfileEdges:
    """Detect side-specific fractional transition edges."""

    if not np.isfinite(threshold_fraction) or not (0 <= threshold_fraction <= 1):
        raise ValueError("threshold_fraction must lie in [0, 1].")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)
    left, right = valid_side_indices(valids, offsets)
    if left.size == 0 or right.size == 0:
        return ProfileEdges(
            None,
            None,
            "threshold_crossing",
            "missing_left_or_right_edge",
            threshold_fraction,
        )

    centre = interpolate_profile_centre(vals, valids, offsets)
    left_endpoint = vals[int(left[0])]
    right_endpoint = vals[int(right[-1])]
    left_target = centre + threshold_fraction * (left_endpoint - centre)
    right_target = centre + threshold_fraction * (right_endpoint - centre)

    left_idx = _closest_value_index(vals, left, target=left_target)
    right_idx = _closest_value_index(vals, right, target=right_target)
    if left_idx is None or right_idx is None:
        return ProfileEdges(
            None,
            None,
            "threshold_crossing",
            "missing_left_or_right_edge",
            threshold_fraction,
        )

    gradients = _sample_gradients(vals, offsets)
    return ProfileEdges(
        left=_make_edge_point("left", left_idx, vals, offsets, gradients, 1.0, "ok"),
        right=_make_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradients,
            1.0,
            "ok",
        ),
        strategy="threshold_crossing",
        status="ok",
        threshold_fraction=threshold_fraction,
    )


def detect_boundary_change_point_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    min_window_samples: int = 1,
    smoothness_weight: float = 0.25,
) -> ProfileEdges:
    """Detect scalar-derived tissue-boundary candidates by local change point.

    For each candidate sample on each side of the profile centre, the method
    compares an inner window nearer the skeleton with an outer window farther
    from the skeleton. The score rewards a large standardised mean difference,
    penalises isolated non-smooth spikes, and requires support on both sides of
    the candidate.
    """

    if min_window_samples < 1:
        raise ValueError("min_window_samples must be positive.")
    if not np.isfinite(smoothness_weight) or smoothness_weight < 0:
        raise ValueError("smoothness_weight must be finite and non-negative.")

    vals, valids, offsets = validate_profile_edge_inputs(values, valid, offsets_mm)

    left_idx, left_conf = _best_change_point_index(
        vals,
        valids,
        offsets,
        side="left",
        min_window_samples=min_window_samples,
        smoothness_weight=smoothness_weight,
    )
    right_idx, right_conf = _best_change_point_index(
        vals,
        valids,
        offsets,
        side="right",
        min_window_samples=min_window_samples,
        smoothness_weight=smoothness_weight,
    )

    if left_idx is None or right_idx is None:
        return ProfileEdges(
            None,
            None,
            "boundary_change_point",
            "missing_left_or_right_edge",
        )

    gradients = _sample_gradients(vals, offsets)
    return ProfileEdges(
        left=_make_edge_point(
            "left",
            left_idx,
            vals,
            offsets,
            gradients,
            left_conf,
            "ok",
        ),
        right=_make_edge_point(
            "right",
            right_idx,
            vals,
            offsets,
            gradients,
            right_conf,
            "ok",
        ),
        strategy="boundary_change_point",
        status="ok",
    )


def detect_profile_edges(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    strategy: ProfileEdgeStrategy = "valid_extent",
    threshold_fraction: float = 0.5,
    eps: float = 1e-12,
) -> ProfileEdges:
    """Dispatch profile-edge detection by strategy."""

    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")

    if strategy == "valid_extent":
        return detect_valid_extent_edges(values, valid, offsets_mm)
    if strategy == "gradient_peak":
        return detect_gradient_peak_edges(values, valid, offsets_mm)
    if strategy == "threshold_crossing":
        return detect_threshold_crossing_edges(
            values,
            valid,
            offsets_mm,
            threshold_fraction=threshold_fraction,
            eps=eps,
        )
    if strategy == "half_max":
        edges = detect_threshold_crossing_edges(
            values,
            valid,
            offsets_mm,
            threshold_fraction=0.5,
        )
        return ProfileEdges(
            left=edges.left,
            right=edges.right,
            strategy="half_max",
            status=edges.status,
            threshold_fraction=0.5,
        )
    if strategy == "boundary_change_point":
        return detect_boundary_change_point_edges(values, valid, offsets_mm)

    raise ValueError(f"Unknown edge strategy: {strategy!r}.")


def edge_table_from_profiles(
    values: ArrayLike,
    valid: ArrayLike,
    offsets_mm: ArrayLike,
    *,
    strategy: ProfileEdgeStrategy = "valid_extent",
    threshold_fraction: float = 0.5,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Return one edge-summary row per sampled profile."""

    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")

    vals = np.asarray(values, dtype=float)
    valids = np.asarray(valid, dtype=bool)
    offsets = np.asarray(offsets_mm, dtype=float)

    if vals.ndim != 2 or valids.ndim != 2:
        raise ValueError("values and valid must be two-dimensional.")
    if vals.shape != valids.shape:
        raise ValueError("values and valid must have matching shapes.")
    if vals.shape[1] != offsets.size:
        raise ValueError("offsets_mm length must match profile width.")

    rows = []
    for idx in range(vals.shape[0]):
        edges = detect_profile_edges(
            vals[idx],
            valids[idx],
            offsets,
            strategy=strategy,
            threshold_fraction=threshold_fraction,
            eps=eps,
        )
        rows.append(_edge_row(idx, edges))

    return pd.DataFrame.from_records(rows)


def _edge_row(profile_index: int, edges: ProfileEdges) -> dict[str, object]:
    row: dict[str, object] = {
        "profile_index": int(profile_index),
        "edge_strategy": edges.strategy,
        "edge_status": edges.status,
        "edge_threshold_fraction": edges.threshold_fraction,
        "profile_width_mm": edges.width_mm,
    }
    for side in ("left", "right"):
        point = getattr(edges, side)
        prefix = f"{side}_edge"
        row[f"{prefix}_offset_mm"] = point.offset_mm if point is not None else np.nan
        row[f"{prefix}_value"] = point.value if point is not None else np.nan
        row[f"{prefix}_sample_index"] = (
            point.sample_index if point is not None else pd.NA
        )
        row[f"{prefix}_gradient"] = point.gradient if point is not None else np.nan
        row[f"{prefix}_confidence"] = point.confidence if point is not None else np.nan
    return row


def _make_edge_point(
    side: Literal["left", "right"],
    index: int,
    values: FloatArray,
    offsets: FloatArray,
    gradients: FloatArray,
    confidence: float,
    status: str,
) -> ProfileEdgePoint:
    return ProfileEdgePoint(
        side=side,
        offset_mm=float(offsets[index]),
        value=float(values[index]),
        sample_index=int(index),
        gradient=float(gradients[index]),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        status=status,
    )


def _sample_gradients(values: FloatArray, offsets: FloatArray) -> FloatArray:
    if values.size == 2:
        grad = np.diff(values) / np.diff(offsets)
        return np.repeat(grad, 2).astype(float)
    return np.gradient(values, offsets).astype(float)


def _strongest_transition_index(
    values: FloatArray,
    valid: BoolArray,
    offsets: FloatArray,
    *,
    side: Literal["left", "right"],
) -> int | None:
    candidates: list[tuple[float, int]] = []
    for left_idx in range(values.size - 1):
        right_idx = left_idx + 1
        if not (valid[left_idx] and valid[right_idx]):
            continue
        if side == "left" and not (offsets[left_idx] < 0 and offsets[right_idx] <= 0):
            continue
        if side == "right" and not (offsets[left_idx] >= 0 and offsets[right_idx] > 0):
            continue

        step = offsets[right_idx] - offsets[left_idx]
        if step <= 0:
            continue
        gradient = abs((values[right_idx] - values[left_idx]) / step)
        chosen = left_idx if side == "left" else right_idx
        candidates.append((float(gradient), int(chosen)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], -abs(offsets[item[1]])))
    return int(candidates[-1][1])


def _best_change_point_index(
    values: FloatArray,
    valid: BoolArray,
    offsets: FloatArray,
    *,
    side: Literal["left", "right"],
    min_window_samples: int,
    smoothness_weight: float,
) -> tuple[int | None, float]:
    side_indices = _ordered_side_indices(valid, offsets, side=side)
    if side_indices.size < (2 * min_window_samples + 1):
        return None, 0.0

    scores: list[tuple[float, int]] = []
    for pos in range(min_window_samples, side_indices.size - min_window_samples):
        idx = int(side_indices[pos])
        inner = side_indices[pos - min_window_samples : pos]
        outer = side_indices[pos + 1 : pos + 1 + min_window_samples]

        inner_values = values[inner]
        outer_values = values[outer]
        pooled_sd = _pooled_sd(inner_values, outer_values)
        contrast = abs(float(np.mean(outer_values) - np.mean(inner_values)))
        standardised = contrast / max(pooled_sd, 1e-12)

        spike_penalty = _local_spike_penalty(values, side_indices, pos)
        score = standardised / (1.0 + smoothness_weight * spike_penalty)
        if np.isfinite(score):
            scores.append((float(score), idx))

    if not scores:
        return None, 0.0

    scores.sort(key=lambda item: (item[0], -abs(offsets[item[1]])))
    best_score, best_idx = scores[-1]
    confidence = best_score / (1.0 + best_score)
    return int(best_idx), float(confidence)


def _ordered_side_indices(
    valid: BoolArray,
    offsets: FloatArray,
    *,
    side: Literal["left", "right"],
) -> NDArray[np.integer]:
    """Return centre-outward valid indices for one profile side."""

    if side == "left":
        indices = np.flatnonzero(valid & (offsets <= 0))
        return indices[::-1].astype(int)

    indices = np.flatnonzero(valid & (offsets >= 0))
    return indices.astype(int)


def _pooled_sd(a: FloatArray, b: FloatArray) -> float:
    if a.size + b.size <= 2:
        return 0.0
    centred = np.concatenate([a - np.mean(a), b - np.mean(b)])
    return float(np.sqrt(np.mean(centred * centred)))


def _local_spike_penalty(
    values: FloatArray,
    side_indices: NDArray[np.integer],
    pos: int,
) -> float:
    lo = max(0, pos - 2)
    hi = min(side_indices.size, pos + 3)
    local = values[side_indices[lo:hi]]
    if local.size < 3:
        return 0.0
    second = np.diff(local, n=2)
    return float(np.nanmean(np.abs(second)))


def _closest_value_index(
    values: FloatArray,
    indices: NDArray[np.integer],
    *,
    target: float,
) -> int | None:
    if indices.size == 0:
        return None
    distance = np.abs(values[indices] - target)
    finite = np.isfinite(distance)
    if not np.any(finite):
        return None
    indices = indices[finite]
    distance = distance[finite]
    return int(indices[np.argmin(distance)])
