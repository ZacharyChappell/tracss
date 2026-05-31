"""Synthetic validation workflows for TraCSS."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tracss.core import (
    FeatureExtractionConfig,
    extract_profile_features,
    make_offsets_mm,
    sample_profiles,
)
from tracss.io import provenance_payload, write_json, write_table
from tracss.synthetic import (
    PhantomConfig,
    ScalarProfile,
    add_gaussian_noise,
    make_phantom,
    shift_image,
)


@dataclass(frozen=True)
class SyntheticValidationCase:
    """One synthetic validation case."""

    name: str
    phantom_config: PhantomConfig
    noise_sigma: float = 0.0
    shift_voxels: tuple[float, float, float] = (0.0, 0.0, 0.0)
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Validation case name cannot be empty.")
        if not np.isfinite(self.noise_sigma) or self.noise_sigma < 0:
            raise ValueError("noise_sigma must be finite and non-negative.")
        shift = tuple(float(x) for x in self.shift_voxels)
        if len(shift) != 3 or not all(np.isfinite(x) for x in shift):
            raise ValueError("shift_voxels must contain three finite values.")
        object.__setattr__(self, "shift_voxels", shift)


@dataclass(frozen=True)
class SyntheticValidationConfig:
    """Configuration for synthetic validation execution."""

    sampling_radius_mm: float = 6.0
    sampling_step_mm: float = 0.5
    interpolation_order: int = 1
    feature_config: FeatureExtractionConfig = FeatureExtractionConfig()
    write_outputs: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.sampling_radius_mm) or self.sampling_radius_mm < 0:
            raise ValueError("sampling_radius_mm must be finite and non-negative.")
        if not np.isfinite(self.sampling_step_mm) or self.sampling_step_mm <= 0:
            raise ValueError("sampling_step_mm must be finite and positive.")
        if self.interpolation_order not in {0, 1, 2, 3, 4, 5}:
            raise ValueError("interpolation_order must be between 0 and 5.")


@dataclass(frozen=True)
class SyntheticValidationResult:
    """Synthetic validation outputs."""

    case_table: pd.DataFrame
    feature_table: pd.DataFrame
    profile_table: pd.DataFrame
    metadata: dict


def default_validation_cases() -> tuple[SyntheticValidationCase, ...]:
    """Return a compact default synthetic validation set."""

    base_profile = ScalarProfile(
        kind="linear_radial_decay",
        radius_mm=5.0,
        centre_value=1.0,
        edge_value=0.2,
    )
    asymmetric_profile = ScalarProfile(
        kind="asymmetric_linear",
        radius_mm=5.0,
        centre_value=1.0,
        edge_value=0.2,
        asymmetry=0.25,
    )

    return (
        SyntheticValidationCase(
            name="straight_linear",
            phantom_config=PhantomConfig(
                kind="straight_cylinder",
                shape=(48, 48, 48),
                radius_mm=5.0,
                profile=base_profile,
            ),
        ),
        SyntheticValidationCase(
            name="curved_linear_noise",
            phantom_config=PhantomConfig(
                kind="curved_cylinder",
                shape=(48, 48, 48),
                radius_mm=5.0,
                curve_amplitude_mm=5.0,
                profile=base_profile,
            ),
            noise_sigma=0.03,
            seed=123,
        ),
        SyntheticValidationCase(
            name="variable_width",
            phantom_config=PhantomConfig(
                kind="variable_width_cylinder",
                shape=(48, 48, 48),
                radius_mm=5.0,
                width_amplitude_fraction=0.35,
                profile=base_profile,
            ),
        ),
        SyntheticValidationCase(
            name="asymmetric_shifted",
            phantom_config=PhantomConfig(
                kind="straight_cylinder",
                shape=(48, 48, 48),
                radius_mm=5.0,
                profile=asymmetric_profile,
            ),
            shift_voxels=(0.5, 0.0, 0.0),
        ),
    )


def run_synthetic_validation(
    cases: Iterable[SyntheticValidationCase] | None = None,
    *,
    output_root: str | Path | None = None,
    config: SyntheticValidationConfig | None = None,
    overwrite: bool = False,
) -> SyntheticValidationResult:
    """Run synthetic phantom validation cases."""

    cfg = SyntheticValidationConfig() if config is None else config
    case_list = tuple(default_validation_cases() if cases is None else cases)
    if not case_list:
        raise ValueError("At least one validation case is required.")

    feature_frames: list[pd.DataFrame] = []
    profile_frames: list[pd.DataFrame] = []
    case_rows = []

    for case in case_list:
        phantom = make_phantom(case.phantom_config)

        if case.noise_sigma > 0:
            phantom = add_gaussian_noise(
                phantom,
                sigma=case.noise_sigma,
                seed=case.seed,
            )

        if any(abs(x) > 0 for x in case.shift_voxels):
            phantom = shift_image(
                phantom,
                shift_voxels=case.shift_voxels,
                scalar_only=True,
            )

        offsets_mm = make_offsets_mm(
            radius_mm=cfg.sampling_radius_mm,
            step_mm=cfg.sampling_step_mm,
        )

        profiles = sample_profiles(
            phantom.scalar,
            skeleton_coordinates=phantom.ground_truth.skeleton_coordinates,
            normals=phantom.ground_truth.normals,
            offsets_mm=offsets_mm,
            spacing=phantom.spacing,
            mask=phantom.mask,
            order=cfg.interpolation_order,
        )

        feature_table = extract_profile_features(
            profiles,
            config=cfg.feature_config,
            map_name="synthetic_scalar",
        )
        feature_table.insert(0, "case", case.name)
        feature_table.insert(1, "phantom_kind", case.phantom_config.kind)

        profile_table = _profile_table_for_case(
            profiles,
            case_name=case.name,
            phantom_kind=case.phantom_config.kind,
        )

        metrics = _case_metrics(
            feature_table,
            profile=case.phantom_config.profile,
            radius_mm=case.phantom_config.radius_mm,
        )
        case_rows.append(
            {
                "case": case.name,
                "phantom_kind": case.phantom_config.kind,
                "noise_sigma": case.noise_sigma,
                "shift_i_vox": case.shift_voxels[0],
                "shift_j_vox": case.shift_voxels[1],
                "shift_k_vox": case.shift_voxels[2],
                "n_skeleton_points": int(
                    phantom.ground_truth.skeleton_coordinates.shape[0]
                ),
                **metrics,
            }
        )

        feature_frames.append(feature_table)
        profile_frames.append(profile_table)

    case_table = pd.DataFrame.from_records(case_rows)
    feature_table = pd.concat(feature_frames, axis=0, ignore_index=True)
    profile_table = pd.concat(profile_frames, axis=0, ignore_index=True)

    metadata = provenance_payload(
        config={
            "workflow": "synthetic_validation",
            "validation_config": {
                **asdict(cfg),
                "feature_config": asdict(cfg.feature_config),
            },
            "cases": [_case_to_dict(case) for case in case_list],
        },
        extra={
            "n_cases": len(case_list),
            "n_feature_rows": int(len(feature_table)),
            "n_profile_rows": int(len(profile_table)),
        },
    )

    if cfg.write_outputs:
        if output_root is None:
            raise ValueError("output_root is required when write_outputs=True.")
        root = Path(output_root)
        tables_dir = root / "tables"
        metadata_dir = root / "metadata"
        tables_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        write_table(case_table, tables_dir / "case_metrics.tsv", overwrite=overwrite)
        write_table(feature_table, tables_dir / "features.tsv", overwrite=overwrite)
        write_table(profile_table, tables_dir / "profiles.tsv", overwrite=overwrite)
        write_json(
            metadata,
            metadata_dir / "synthetic_validation_metadata.json",
            overwrite=overwrite,
        )

    return SyntheticValidationResult(
        case_table=case_table,
        feature_table=feature_table,
        profile_table=profile_table,
        metadata=metadata,
    )


def _profile_table_for_case(
    profiles,
    *,
    case_name: str,
    phantom_kind: str,
) -> pd.DataFrame:
    from tracss.core import profiles_to_long_dataframe

    table = profiles_to_long_dataframe(profiles, value_name="value")
    table.insert(0, "case", case_name)
    table.insert(1, "phantom_kind", phantom_kind)
    table.insert(2, "map_name", "synthetic_scalar")
    return table


def _case_metrics(
    feature_table: pd.DataFrame,
    *,
    profile: ScalarProfile,
    radius_mm: float,
) -> dict[str, float]:
    passed = feature_table.loc[feature_table["qc_pass"].astype(bool)].copy()

    if passed.empty:
        return {
            "qc_pass_fraction": 0.0,
            "centre_mae": np.nan,
            "left_edge_mae": np.nan,
            "right_edge_mae": np.nan,
            "mean_profile_width_mm": np.nan,
            "mean_valid_fraction": float(feature_table["valid_fraction"].mean()),
        }

    expected_centre = _expected_profile_value(profile, 0.0, signed_axis_mm=0.0)
    expected_left_edge = _expected_profile_value(
        profile,
        radius_mm,
        signed_axis_mm=-radius_mm,
    )
    expected_right_edge = _expected_profile_value(
        profile,
        radius_mm,
        signed_axis_mm=radius_mm,
    )

    return {
        "qc_pass_fraction": float(feature_table["qc_pass"].mean()),
        "centre_mae": float(np.mean(np.abs(passed["centre_value"] - expected_centre))),
        "left_edge_mae": float(
            np.mean(np.abs(passed["left_edge_value"] - expected_left_edge))
        ),
        "right_edge_mae": float(
            np.mean(np.abs(passed["right_edge_value"] - expected_right_edge))
        ),
        "mean_profile_width_mm": float(passed["profile_width_mm"].mean()),
        "mean_valid_fraction": float(feature_table["valid_fraction"].mean()),
    }


def _expected_profile_value(
    profile: ScalarProfile,
    radial_distance_mm: float,
    *,
    signed_axis_mm: float,
) -> float:
    if profile.kind == "asymmetric_linear":
        values = profile.evaluate(
            np.asarray([radial_distance_mm], dtype=float),
            signed_axis_mm=np.asarray([signed_axis_mm], dtype=float),
        )
    else:
        values = profile.evaluate(np.asarray([radial_distance_mm], dtype=float))
    return float(values[0])


def _case_to_dict(case: SyntheticValidationCase) -> dict:
    return {
        "name": case.name,
        "noise_sigma": case.noise_sigma,
        "shift_voxels": case.shift_voxels,
        "seed": case.seed,
        "phantom_config": {
            **asdict(case.phantom_config),
            "profile": asdict(case.phantom_config.profile)
            if case.phantom_config.profile is not None
            else None,
        },
    }
