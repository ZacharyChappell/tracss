"""Legacy diagnostic for Hessian/reference normal-axis instability.

This is not canonical TraCSS geometry validation. I've retained it only so as to inspect the failure mode that motivated graph-frame geometry.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from tracss.config import load_config
from tracss.core import (
    estimate_normals_from_reference,
    normalise_vectors,
    skeleton_from_mask,
)
from tracss.io import write_json, write_table
from tracss.synthetic import add_gaussian_noise, make_phantom, shift_image
from validation.synthetic.scripts.run_synthetic_grid import build_validation_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TraCSS geometry validation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "geometry_validation")

    output_root = (
        Path(args.output_root)
        if args.output_root
        else Path(section["output_root"]) / "legacy_normal_axis_diagnostic"
    )
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)
    normal_sigmas = [float(x) for x in section.get("normal_sigma_mm", [1.0])]
    tolerance = float(section.get("skeleton_distance_tolerance_mm", 1.5))

    metric_rows = []
    point_frames = []

    for case in cases:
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

        skeleton = skeleton_from_mask(
            phantom.mask,
            spacing=phantom.spacing,
            reference=phantom.reference,
        )

        for sigma in normal_sigmas:
            normals = estimate_normals_from_reference(
                phantom.reference,
                spacing=phantom.spacing,
                mask=phantom.mask,
                skeleton=skeleton.skeleton,
                sigma_mm=sigma,
                prefer="hessian",
            )
            metrics, point_errors = geometry_metrics_for_case(
                case_name=case.name,
                phantom_kind=case.phantom_config.kind,
                spacing=phantom.spacing,
                estimated_coords=skeleton.coordinates,
                estimated_normals=normals.normals,
                normal_valid=normals.valid,
                true_coords=phantom.ground_truth.skeleton_coordinates,
                true_normals=phantom.ground_truth.normals,
                sigma_mm=sigma,
                tolerance_mm=tolerance,
            )
            metric_rows.append(metrics)
            point_frames.append(point_errors)

    metrics = pd.DataFrame.from_records(metric_rows)
    point_errors = pd.concat(point_frames, axis=0, ignore_index=True)

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(metrics, tables_dir / "geometry_metrics.tsv", overwrite=overwrite)
    write_table(
        point_errors,
        tables_dir / "geometry_point_errors.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "normal_sigma_mm": normal_sigmas,
            "skeleton_distance_tolerance_mm": tolerance,
        },
        metadata_dir / "geometry_validation_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote geometry validation outputs to: {output_root}")
    print(metrics.head().to_string(index=False))
    return 0


def geometry_metrics_for_case(
    *,
    case_name: str,
    phantom_kind: str,
    spacing: tuple[float, float, float],
    estimated_coords: np.ndarray,
    estimated_normals: np.ndarray,
    normal_valid: np.ndarray,
    true_coords: np.ndarray,
    true_normals: np.ndarray,
    sigma_mm: float,
    tolerance_mm: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    spacing_arr = np.asarray(spacing, dtype=float)
    est_mm = np.asarray(estimated_coords, dtype=float) * spacing_arr
    true_mm = np.asarray(true_coords, dtype=float) * spacing_arr

    est_tree = cKDTree(est_mm)
    true_tree = cKDTree(true_mm)

    true_to_est_distance, true_to_est_index = est_tree.query(true_mm, k=1)
    est_to_true_distance, est_to_true_index = true_tree.query(est_mm, k=1)

    est_vectors = estimated_normals[tuple(np.asarray(estimated_coords).T)]
    est_vectors = normalise_vectors(est_vectors)
    matched_true_normals = true_normals[est_to_true_index]
    matched_true_normals = normalise_vectors(matched_true_normals)

    true_tangents = estimate_ordered_tangents(true_coords, spacing)
    matched_true_tangents = true_tangents[est_to_true_index]
    matched_true_tangents = normalise_vectors(matched_true_tangents)

    dot_normal = np.sum(est_vectors * matched_true_normals, axis=1)
    dot_normal = np.clip(np.abs(dot_normal), 0.0, 1.0)
    normal_axis_angles = np.degrees(np.arccos(dot_normal))

    tangent_leakage = np.abs(np.sum(est_vectors * matched_true_tangents, axis=1))
    tangent_leakage = np.clip(tangent_leakage, 0.0, 1.0)
    perpendicularity_error = np.degrees(np.arcsin(tangent_leakage))

    coords_tuple = tuple(np.asarray(estimated_coords).T)
    valid = normal_valid[coords_tuple].astype(bool)
    finite_normal_axis_angles = normal_axis_angles[
        np.isfinite(normal_axis_angles) & valid
    ]
    finite_perpendicularity_error = perpendicularity_error[
        np.isfinite(perpendicularity_error) & valid
    ]
    finite_tangent_leakage = tangent_leakage[np.isfinite(tangent_leakage) & valid]

    metrics = {
        "case": case_name,
        "phantom_kind": phantom_kind,
        "normal_sigma_mm": sigma_mm,
        "n_true_skeleton_points": int(true_coords.shape[0]),
        "n_estimated_skeleton_points": int(estimated_coords.shape[0]),
        "true_to_est_mean_distance_mm": float(np.mean(true_to_est_distance)),
        "true_to_est_median_distance_mm": float(np.median(true_to_est_distance)),
        "true_to_est_max_distance_mm": float(np.max(true_to_est_distance)),
        "est_to_true_mean_distance_mm": float(np.mean(est_to_true_distance)),
        "est_to_true_median_distance_mm": float(np.median(est_to_true_distance)),
        "est_to_true_max_distance_mm": float(np.max(est_to_true_distance)),
        "true_skeleton_covered_fraction": float(
            np.mean(true_to_est_distance <= tolerance_mm)
        ),
        "estimated_skeleton_within_tolerance_fraction": float(
            np.mean(est_to_true_distance <= tolerance_mm)
        ),
        "normal_valid_fraction": float(np.mean(valid)) if len(valid) else np.nan,
        "normal_mean_angular_error_degrees": float(np.mean(finite_normal_axis_angles))
        if finite_normal_axis_angles.size
        else np.nan,
        "normal_median_angular_error_degrees": float(
            np.median(finite_normal_axis_angles)
        )
        if finite_normal_axis_angles.size
        else np.nan,
        "normal_p95_angular_error_degrees": float(
            np.quantile(finite_normal_axis_angles, 0.95)
        )
        if finite_normal_axis_angles.size
        else np.nan,
        "normal_mean_perpendicularity_error_degrees": float(
            np.mean(finite_perpendicularity_error)
        )
        if finite_perpendicularity_error.size
        else np.nan,
        "normal_median_perpendicularity_error_degrees": float(
            np.median(finite_perpendicularity_error)
        )
        if finite_perpendicularity_error.size
        else np.nan,
        "normal_p95_perpendicularity_error_degrees": float(
            np.quantile(finite_perpendicularity_error, 0.95)
        )
        if finite_perpendicularity_error.size
        else np.nan,
        "normal_mean_tangent_leakage": float(np.mean(finite_tangent_leakage))
        if finite_tangent_leakage.size
        else np.nan,
        "normal_p95_tangent_leakage": float(np.quantile(finite_tangent_leakage, 0.95))
        if finite_tangent_leakage.size
        else np.nan,
    }

    point_errors = pd.DataFrame(
        {
            "case": case_name,
            "phantom_kind": phantom_kind,
            "normal_sigma_mm": sigma_mm,
            "estimated_i": estimated_coords[:, 0],
            "estimated_j": estimated_coords[:, 1],
            "estimated_k": estimated_coords[:, 2],
            "est_to_true_distance_mm": est_to_true_distance,
            "normal_valid": valid,
            "normal_angular_error_degrees": normal_axis_angles,
            "normal_perpendicularity_error_degrees": perpendicularity_error,
            "normal_tangent_leakage": tangent_leakage,
        }
    )

    return metrics, point_errors


def estimate_ordered_tangents(
    coordinates: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Estimate tangents from ordered skeleton coordinates.

    Synthetic ground-truth skeleton coordinates are generated in tract order.
    Central differences give a local tangent; endpoint tangents use one-sided
    differences.
    """

    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coordinates must have shape (n_points, 3).")
    if coords.shape[0] < 2:
        raise ValueError("At least two coordinates are required.")

    spacing_arr = np.asarray(spacing, dtype=float)
    coords_mm = coords * spacing_arr

    tangents = np.zeros_like(coords_mm)
    tangents[0] = coords_mm[1] - coords_mm[0]
    tangents[-1] = coords_mm[-1] - coords_mm[-2]
    if coords.shape[0] > 2:
        tangents[1:-1] = coords_mm[2:] - coords_mm[:-2]

    return normalise_vectors(tangents)


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
