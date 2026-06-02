"""Feature extraction from TraCSS cross-sectional profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tracss.core.edges import (
    ProfileEdgeStrategy,
    detect_profile_edges,
    interpolate_profile_centre,
)
from tracss.core.profiles import ProfileSamples

EdgeStrategy = ProfileEdgeStrategy


@dataclass(frozen=True)
class FeatureExtractionConfig:
    """Configuration for profile-feature extraction."""

    edge_strategy: EdgeStrategy = "valid_extent"
    min_valid_fraction: float = 0.5
    eps: float = 1e-12
    include_distribution_features: bool = True
    include_polarity_features: bool = True
    edge_threshold_fraction: float = 0.5

    def __post_init__(self) -> None:
        valid_strategies = {
            "valid_extent",
            "gradient_peak",
            "threshold_crossing",
            "half_max",
            "boundary_change_point",
        }
        if self.edge_strategy not in valid_strategies:
            raise ValueError(f"Unknown edge strategy: {self.edge_strategy!r}.")
        if not np.isfinite(self.min_valid_fraction) or not (
            0 <= self.min_valid_fraction <= 1
        ):
            raise ValueError("min_valid_fraction must lie in [0, 1].")
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive.")
        if not np.isfinite(self.edge_threshold_fraction) or not (
            0 <= self.edge_threshold_fraction <= 1
        ):
            raise ValueError("edge_threshold_fraction must lie in [0, 1].")


def extract_profile_features(
    profiles: ProfileSamples,
    *,
    config: FeatureExtractionConfig | None = None,
    map_name: str | None = None,
) -> pd.DataFrame:
    """Extract one row of compressed features per sampled profile."""

    cfg = FeatureExtractionConfig() if config is None else config
    rows = []
    for profile_row in range(profiles.n_profiles):
        rows.append(
            _features_for_single_profile(
                profiles,
                profile_row=profile_row,
                config=cfg,
                map_name=map_name,
            )
        )
    return pd.DataFrame.from_records(rows)


def extract_features_for_maps(
    profiles_by_map: Mapping[str, ProfileSamples],
    *,
    config: FeatureExtractionConfig | None = None,
) -> pd.DataFrame:
    """Extract features for several named scalar maps."""

    if not profiles_by_map:
        raise ValueError("profiles_by_map is empty.")

    frames = [
        extract_profile_features(profiles, config=config, map_name=map_name)
        for map_name, profiles in profiles_by_map.items()
    ]
    return pd.concat(frames, axis=0, ignore_index=True)


def feature_columns(
    table: pd.DataFrame,
    *,
    exclude_qc: bool = True,
) -> list[str]:
    """Return numeric feature columns suitable for compression/statistics."""

    excluded = {
        "subject_id",
        "case",
        "phantom_kind",
        "map_name",
        "tract",
        "skeleton_index",
        "profile_row",
        "i",
        "j",
        "k",
        "valid_fraction",
        "n_valid",
        "n_offsets",
        "qc_pass",
        "qc_reason",
        "edge_strategy",
        "edge_status",
        "left_edge_sample_index",
        "right_edge_sample_index",
    }
    if exclude_qc:
        excluded |= {col for col in table.columns if col.startswith("qc_")}

    cols = []
    for col in table.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(table[col]):
            cols.append(col)
    return cols


def _features_for_single_profile(
    profiles: ProfileSamples,
    *,
    profile_row: int,
    config: FeatureExtractionConfig,
    map_name: str | None,
) -> dict[str, object]:
    values = np.asarray(profiles.values[profile_row], dtype=float)
    valid = np.asarray(profiles.valid[profile_row], dtype=bool)
    offsets = np.asarray(profiles.offsets_mm, dtype=float)

    finite_valid = valid & np.isfinite(values) & np.isfinite(offsets)
    n_offsets = int(values.size)
    n_valid = int(np.sum(finite_valid))
    valid_fraction = float(n_valid / n_offsets) if n_offsets else 0.0

    coord = np.asarray(profiles.skeleton_coordinates[profile_row], dtype=int)
    skeleton_index = int(profiles.skeleton_index[profile_row])

    base = {
        "map_name": map_name,
        "skeleton_index": skeleton_index,
        "profile_row": int(profile_row),
        "i": int(coord[0]),
        "j": int(coord[1]),
        "k": int(coord[2]),
        "n_offsets": n_offsets,
        "n_valid": n_valid,
        "valid_fraction": valid_fraction,
    }

    if valid_fraction < config.min_valid_fraction:
        return {
            **base,
            **_nan_feature_values(),
            "qc_pass": False,
            "qc_reason": "insufficient_valid_fraction",
        }

    centre_value = interpolate_profile_centre(values, finite_valid, offsets)
    if not np.isfinite(centre_value):
        return {
            **base,
            **_nan_feature_values(),
            "qc_pass": False,
            "qc_reason": "missing_centre_value",
        }

    edges = detect_profile_edges(
        values,
        finite_valid,
        offsets,
        strategy=config.edge_strategy,
        threshold_fraction=config.edge_threshold_fraction,
        eps=config.eps,
    )
    edge_dict = edges.as_dict()

    if not edges.ok:
        return {
            **base,
            **_nan_feature_values(),
            **edge_dict,
            "centre_value": float(centre_value),
            "qc_pass": False,
            "qc_reason": edges.status,
        }

    left = edges.left
    right = edges.right
    if left is None or right is None:  # pragma: no cover - guarded by edges.ok
        return {
            **base,
            **_nan_feature_values(),
            **edge_dict,
            "centre_value": float(centre_value),
            "qc_pass": False,
            "qc_reason": "missing_left_or_right_edge",
        }

    profile_width = float(edges.width_mm)
    if not np.isfinite(profile_width) or profile_width <= config.eps:
        return {
            **base,
            **_nan_feature_values(),
            **edge_dict,
            "centre_value": float(centre_value),
            "qc_pass": False,
            "qc_reason": "invalid_profile_width",
        }

    left_edge_value = float(left.value)
    right_edge_value = float(right.value)
    edge_mean = float((left_edge_value + right_edge_value) / 2.0)
    centre_to_edge_contrast = float(centre_value - edge_mean)
    signed_gradient = float((right_edge_value - left_edge_value) / profile_width)
    absolute_gradient = float(abs(signed_gradient))

    asymmetry_denominator = abs(right_edge_value) + abs(left_edge_value)
    if asymmetry_denominator <= config.eps:
        asymmetry = 0.0
    else:
        asymmetry = float((right_edge_value - left_edge_value) / asymmetry_denominator)

    row: dict[str, object] = {
        **base,
        **edge_dict,
        "centre_value": float(centre_value),
        "edge_mean": edge_mean,
        "centre_to_edge_contrast": centre_to_edge_contrast,
        "signed_gradient": signed_gradient,
        "absolute_gradient": absolute_gradient,
        "asymmetry": asymmetry,
        "qc_pass": True,
        "qc_reason": "ok",
    }

    finite_values = values[finite_valid]
    finite_offsets = offsets[finite_valid]

    if config.include_distribution_features:
        row.update(_distribution_features(finite_values, finite_offsets))

    if config.include_polarity_features:
        row.update(_polarity_features(finite_values, finite_offsets))

    return row


def _nan_feature_values() -> dict[str, float | int | str]:
    """Return feature columns populated with NaN/default failed values."""

    return {
        "edge_strategy": "",
        "edge_status": "",
        "edge_threshold_fraction": np.nan,
        "edge_confidence": np.nan,
        "left_edge_offset_mm": np.nan,
        "left_edge_value": np.nan,
        "left_edge_sample_index": -1,
        "left_edge_gradient": np.nan,
        "left_edge_confidence": np.nan,
        "right_edge_offset_mm": np.nan,
        "right_edge_value": np.nan,
        "right_edge_sample_index": -1,
        "right_edge_gradient": np.nan,
        "right_edge_confidence": np.nan,
        "profile_width_mm": np.nan,
        "centre_value": np.nan,
        "edge_mean": np.nan,
        "centre_to_edge_contrast": np.nan,
        "signed_gradient": np.nan,
        "absolute_gradient": np.nan,
        "asymmetry": np.nan,
        "profile_mean": np.nan,
        "profile_std": np.nan,
        "profile_median": np.nan,
        "profile_min": np.nan,
        "profile_max": np.nan,
        "profile_auc": np.nan,
        "positive_max": np.nan,
        "positive_mean": np.nan,
        "positive_auc": np.nan,
        "negative_min": np.nan,
        "negative_mean": np.nan,
        "negative_auc": np.nan,
    }


def _distribution_features(
    values: np.ndarray,
    offsets: np.ndarray,
) -> dict[str, float]:
    if values.size == 0:
        return {
            "profile_mean": np.nan,
            "profile_std": np.nan,
            "profile_median": np.nan,
            "profile_min": np.nan,
            "profile_max": np.nan,
            "profile_auc": np.nan,
        }

    order = np.argsort(offsets)
    return {
        "profile_mean": float(np.mean(values)),
        "profile_std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "profile_median": float(np.median(values)),
        "profile_min": float(np.min(values)),
        "profile_max": float(np.max(values)),
        "profile_auc": _trapezoid_integral(values[order], offsets[order]),
    }


def _polarity_features(
    values: np.ndarray,
    offsets: np.ndarray,
) -> dict[str, float]:
    positive = np.where(values > 0, values, 0.0)
    negative = np.where(values < 0, values, 0.0)
    order = np.argsort(offsets)

    positive_values = values[values > 0]
    negative_values = values[values < 0]

    return {
        "positive_max": float(np.max(positive_values)) if positive_values.size else 0.0,
        "positive_mean": float(np.mean(positive_values))
        if positive_values.size
        else 0.0,
        "positive_auc": _trapezoid_integral(positive[order], offsets[order]),
        "negative_min": float(np.min(negative_values)) if negative_values.size else 0.0,
        "negative_mean": float(np.mean(negative_values))
        if negative_values.size
        else 0.0,
        "negative_auc": _trapezoid_integral(negative[order], offsets[order]),
    }


def _trapezoid_integral(values: np.ndarray, offsets: np.ndarray) -> float:
    """Numerically integrate a profile using NumPy's supported trapezoid API."""

    return float(np.trapezoid(values, offsets))
