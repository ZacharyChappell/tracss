"""Configuration loading and conversion for TraCSS workflows."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from tracss.core import FeatureExtractionConfig
from tracss.qc import QCThresholds
from tracss.synthetic import PhantomConfig, ScalarProfile
from tracss.workflows import (
    GroupWorkflowConfig,
    SubjectWorkflowConfig,
    SyntheticValidationCase,
    SyntheticValidationConfig,
)

ConfigDict = dict[str, Any]


def read_yaml(path: str | Path) -> ConfigDict:
    """Read a YAML file as a dictionary."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file does not exist: {p}")

    with p.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {p}.")
    return dict(data)


def write_yaml(
    payload: Mapping[str, Any],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a dictionary to YAML."""

    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite config file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)

    with p.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            _yaml_safe(payload),
            handle,
            sort_keys=False,
            default_flow_style=False,
        )

    return p


def deep_update(base: Mapping[str, Any], update: Mapping[str, Any]) -> ConfigDict:
    """Return a recursive dictionary update without mutating inputs."""

    out = deepcopy(dict(base))
    for key, value in update.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(
    path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> ConfigDict:
    """Load a YAML config and optionally apply recursive overrides."""

    config = read_yaml(path)
    if overrides:
        config = deep_update(config, overrides)
    return config


def feature_config_from_dict(
    config: Mapping[str, Any] | None,
) -> FeatureExtractionConfig:
    """Build ``FeatureExtractionConfig`` from a dictionary."""

    if config is None:
        return FeatureExtractionConfig()
    allowed = {
        "edge_strategy",
        "min_valid_fraction",
        "eps",
        "include_distribution_features",
        "include_polarity_features",
        "edge_threshold_fraction",
    }
    _reject_unknown(config, allowed, context="feature_config")
    return FeatureExtractionConfig(**dict(config))


def qc_thresholds_from_dict(config: Mapping[str, Any] | None) -> QCThresholds:
    """Build ``QCThresholds`` from a dictionary."""

    if config is None:
        return QCThresholds()
    allowed = {
        "min_valid_fraction",
        "min_profile_width_mm",
        "min_boundary_distance_mm",
        "min_normal_norm",
        "max_unit_normal_deviation",
        "warn_endpoint_fraction",
        "warn_junction_fraction",
        "warn_feature_failure_fraction",
    }
    _reject_unknown(config, allowed, context="qc_thresholds")
    return QCThresholds(**dict(config))


def subject_workflow_config_from_dict(
    config: Mapping[str, Any] | None,
) -> SubjectWorkflowConfig:
    """Build ``SubjectWorkflowConfig`` from a dictionary."""

    if config is None:
        return SubjectWorkflowConfig()

    cfg = dict(config)
    feature_cfg = feature_config_from_dict(cfg.pop("feature_config", None))
    qc_cfg = qc_thresholds_from_dict(cfg.pop("qc_thresholds", None))

    allowed = {
        "skeleton_strategy",
        "normal_strategy",
        "sampling_radius_mm",
        "sampling_step_mm",
        "interpolation_order",
        "skeleton_threshold",
        "skeleton_min_distance_mm",
        "normal_sigma_mm",
        "min_gradient",
        "min_curvature",
        "frame_reference_axes",
        "max_frame_twist_degrees",
        "graph_connectivity",
        "graph_exclude_junction_samples",
        "graph_min_sample_nodes",
        "write_outputs",
        "write_qc_outputs",
    }
    _reject_unknown(cfg, allowed, context="subject_config")

    return SubjectWorkflowConfig(
        **cfg,
        feature_config=feature_cfg,
        qc_thresholds=qc_cfg,
    )


def group_workflow_config_from_dict(
    config: Mapping[str, Any] | None,
) -> GroupWorkflowConfig:
    """Build ``GroupWorkflowConfig`` from a dictionary."""

    if config is None:
        return GroupWorkflowConfig()

    cfg = dict(config)
    subject_cfg = subject_workflow_config_from_dict(cfg.pop("subject_config", None))

    allowed = {
        "on_error",
        "write_group_outputs",
    }
    _reject_unknown(cfg, allowed, context="group_config")

    return GroupWorkflowConfig(
        **cfg,
        subject_config=subject_cfg,
    )


def scalar_profile_from_dict(config: Mapping[str, Any] | None) -> ScalarProfile:
    """Build ``ScalarProfile`` from a dictionary."""

    if config is None:
        return ScalarProfile()

    allowed = {
        "kind",
        "centre_value",
        "edge_value",
        "background_value",
        "radius_mm",
        "asymmetry",
        "gaussian_sigma_fraction",
        "edge_width_fraction",
    }
    _reject_unknown(config, allowed, context="scalar_profile")
    return ScalarProfile(**dict(config))


def phantom_config_from_dict(config: Mapping[str, Any] | None) -> PhantomConfig:
    """Build ``PhantomConfig`` from a dictionary."""

    if config is None:
        return PhantomConfig()

    cfg = dict(config)
    profile = scalar_profile_from_dict(cfg.pop("profile", None))

    allowed = {
        "kind",
        "shape",
        "spacing",
        "radius_mm",
        "length_fraction",
        "centre",
        "curve_amplitude_mm",
        "curve_periods",
        "width_amplitude_fraction",
        "crossing_angle_degrees",
        "reference_centre_value",
        "reference_edge_value",
    }
    _reject_unknown(cfg, allowed, context="phantom_config")

    if "shape" in cfg:
        cfg["shape"] = tuple(cfg["shape"])
    if "spacing" in cfg:
        cfg["spacing"] = tuple(cfg["spacing"])
    if "centre" in cfg and cfg["centre"] is not None:
        cfg["centre"] = tuple(cfg["centre"])

    return PhantomConfig(**cfg, profile=profile)


def synthetic_validation_case_from_dict(
    config: Mapping[str, Any],
) -> SyntheticValidationCase:
    """Build ``SyntheticValidationCase`` from a dictionary."""

    cfg = dict(config)
    if "name" not in cfg:
        raise ValueError("Synthetic validation case is missing required key 'name'.")

    phantom_cfg = phantom_config_from_dict(cfg.pop("phantom_config", None))
    allowed = {
        "name",
        "noise_sigma",
        "shift_voxels",
        "seed",
    }
    _reject_unknown(cfg, allowed, context="synthetic_validation_case")

    if "shift_voxels" in cfg:
        cfg["shift_voxels"] = tuple(cfg["shift_voxels"])

    return SyntheticValidationCase(
        **cfg,
        phantom_config=phantom_cfg,
    )


def synthetic_validation_config_from_dict(
    config: Mapping[str, Any] | None,
) -> SyntheticValidationConfig:
    """Build ``SyntheticValidationConfig`` from a dictionary."""

    if config is None:
        return SyntheticValidationConfig()

    cfg = dict(config)
    feature_cfg = feature_config_from_dict(cfg.pop("feature_config", None))

    allowed = {
        "sampling_radius_mm",
        "sampling_step_mm",
        "interpolation_order",
        "write_outputs",
    }
    _reject_unknown(cfg, allowed, context="synthetic_validation_config")

    return SyntheticValidationConfig(**cfg, feature_config=feature_cfg)


def synthetic_validation_cases_from_config(
    config: Mapping[str, Any],
) -> tuple[SyntheticValidationCase, ...] | None:
    """Extract synthetic validation cases from a loaded config."""

    cases = config.get("cases")
    if cases is None:
        return None
    if not isinstance(cases, list):
        raise ValueError("'cases' must be a list when provided.")
    return tuple(synthetic_validation_case_from_dict(case) for case in cases)


def example_subject_config() -> ConfigDict:
    """Return a public-safe subject workflow config template."""

    return {
        "workflow": "subject",
        "subject": {
            "manifest": "examples/example_manifest.tsv",
            "subject_index": 0,
            "output_root": "outputs/tracss_subject",
            "overwrite": True,
            "subject_config": {
                "skeleton_strategy": "mask",
                "normal_strategy": "reference",
                "sampling_radius_mm": 6.0,
                "sampling_step_mm": 0.5,
                "interpolation_order": 1,
                "normal_sigma_mm": 1.0,
                "write_outputs": True,
                "write_qc_outputs": True,
                "feature_config": {
                    "edge_strategy": "valid_extent",
                    "min_valid_fraction": 0.5,
                },
                "qc_thresholds": {
                    "min_valid_fraction": 0.80,
                    "warn_feature_failure_fraction": 0.10,
                },
            },
        },
    }


def example_group_config() -> ConfigDict:
    """Return a public-safe group workflow config template."""

    return {
        "workflow": "group",
        "group": {
            "manifest": "examples/example_manifest.tsv",
            "output_root": "outputs/tracss_group",
            "overwrite": True,
            "group_config": {
                "on_error": "raise",
                "write_group_outputs": True,
                "subject_config": {
                    "skeleton_strategy": "mask",
                    "normal_strategy": "reference",
                    "sampling_radius_mm": 6.0,
                    "sampling_step_mm": 0.5,
                    "write_outputs": True,
                    "write_qc_outputs": True,
                },
            },
        },
    }


def example_synthetic_validation_config() -> ConfigDict:
    """Return a public-safe synthetic validation config template."""

    return {
        "workflow": "synthetic-validation",
        "synthetic_validation": {
            "output_root": "outputs/synthetic_validation",
            "overwrite": True,
            "validation_config": {
                "sampling_radius_mm": 5.0,
                "sampling_step_mm": 1.0,
                "interpolation_order": 1,
                "write_outputs": True,
                "feature_config": {
                    "edge_strategy": "valid_extent",
                    "min_valid_fraction": 0.5,
                },
            },
            "cases": [
                {
                    "name": "straight_linear",
                    "noise_sigma": 0.0,
                    "shift_voxels": [0.0, 0.0, 0.0],
                    "seed": 123,
                    "phantom_config": {
                        "kind": "straight_cylinder",
                        "shape": [48, 48, 48],
                        "spacing": [1.0, 1.0, 1.0],
                        "radius_mm": 5.0,
                        "profile": {
                            "kind": "linear_radial_decay",
                            "radius_mm": 5.0,
                            "centre_value": 1.0,
                            "edge_value": 0.2,
                        },
                    },
                },
                {
                    "name": "curved_noisy",
                    "noise_sigma": 0.03,
                    "shift_voxels": [0.0, 0.0, 0.0],
                    "seed": 456,
                    "phantom_config": {
                        "kind": "curved_cylinder",
                        "shape": [48, 48, 48],
                        "radius_mm": 5.0,
                        "curve_amplitude_mm": 5.0,
                        "profile": {
                            "kind": "linear_radial_decay",
                            "radius_mm": 5.0,
                            "centre_value": 1.0,
                            "edge_value": 0.2,
                        },
                    },
                },
            ],
        },
    }


def example_config(kind: str) -> ConfigDict:
    """Return a named example config."""

    if kind == "subject":
        return example_subject_config()
    if kind == "group":
        return example_group_config()
    if kind in {"synthetic", "synthetic-validation", "validation"}:
        return example_synthetic_validation_config()
    raise ValueError("kind must be 'subject', 'group', or 'synthetic-validation'.")


def _reject_unknown(
    config: Mapping[str, Any],
    allowed: set[str],
    *,
    context: str,
) -> None:
    unknown = sorted(set(config).difference(allowed))
    if unknown:
        raise ValueError(f"Unknown keys in {context}: {unknown}")


def _yaml_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _yaml_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value
