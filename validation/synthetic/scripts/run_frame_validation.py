"""Validate stable cross-sectional frame construction on synthetic phantoms."""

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

from tracss.config import load_config
from tracss.core import (
    build_reference_guided_frame,
    estimate_normals_from_reference,
    frame_quality_summary,
    normalise_vectors,
)
from tracss.io import write_json, write_table
from tracss.synthetic import add_gaussian_noise, make_phantom, shift_image
from validation.synthetic.scripts.run_synthetic_grid import build_validation_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TraCSS stable-frame validation on synthetic phantoms."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = required_section(config, "geometry_validation")

    output_root = Path(args.output_root or section["output_root"]) / "frames"
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)
    normal_sigmas = [float(x) for x in section.get("normal_sigma_mm", [1.0])]

    frame_rows = []
    comparison_frames = []
    normal_rows = []

    for case in cases:
        phantom = make_phantom(case.phantom_config)
        if case.noise_sigma > 0:
            phantom = add_gaussian_noise(
                phantom, sigma=case.noise_sigma, seed=case.seed
            )
        if any(abs(x) > 0 for x in case.shift_voxels):
            phantom = shift_image(
                phantom, shift_voxels=case.shift_voxels, scalar_only=True
            )

        true_coords = phantom.ground_truth.skeleton_coordinates
        true_frame = build_reference_guided_frame(
            true_coords,
            spacing=phantom.spacing,
            reference_axes=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        )

        frame_summary = frame_quality_summary(true_frame)
        frame_rows.append(
            {
                "case": case.name,
                "phantom_kind": case.phantom_config.kind,
                "frame_source": "ground_truth_coordinates",
                **frame_summary,
            }
        )

        # Compare the new frame primary axis to the historical arbitrary
        # synthetic normal. This quantifies axis-definition differences without
        # treating them all as perpendicularity failures.
        ground_truth_normal_dot = np.abs(
            np.sum(true_frame.primary_axis * phantom.ground_truth.normals, axis=1)
        )
        ground_truth_normal_dot = np.clip(ground_truth_normal_dot, 0.0, 1.0)
        ground_truth_normal_angle = np.degrees(np.arccos(ground_truth_normal_dot))
        comparison_frames.append(
            pd.DataFrame(
                {
                    "case": case.name,
                    "phantom_kind": case.phantom_config.kind,
                    "frame_index": np.arange(true_frame.n_points, dtype=int),
                    "stable_frame_vs_stored_normal_angle_degrees": (
                        ground_truth_normal_angle
                    ),
                    "stable_frame_twist_angle_degrees": true_frame.twist_angle_degrees,
                    "stable_frame_valid": true_frame.valid,
                    "selected_reference_axis": true_frame.selected_reference_axis,
                }
            )
        )

        # Compare Hessian/reference normals to the stable frame primary axis.
        for sigma in normal_sigmas:
            normal_result = estimate_normals_from_reference(
                phantom.reference,
                spacing=phantom.spacing,
                mask=phantom.mask,
                skeleton=phantom.ground_truth.skeleton_mask,
                sigma_mm=sigma,
                prefer="hessian",
            )
            coords = np.asarray(true_coords, dtype=int)
            estimated_normals = normal_result.normals[tuple(coords.T)]
            estimated_normals = normalise_vectors(estimated_normals)

            primary_dot = np.abs(
                np.sum(estimated_normals * true_frame.primary_axis, axis=1)
            )
            tangent_dot = np.abs(
                np.sum(estimated_normals * true_frame.tangents, axis=1)
            )
            primary_dot = np.clip(primary_dot, 0.0, 1.0)
            tangent_dot = np.clip(tangent_dot, 0.0, 1.0)

            primary_angle = np.degrees(np.arccos(primary_dot))
            perpendicularity_error = np.degrees(
                np.arcsin(np.clip(tangent_dot, 0.0, 1.0))
            )
            valid = normal_result.valid[tuple(coords.T)].astype(bool)

            normal_rows.append(
                {
                    "case": case.name,
                    "phantom_kind": case.phantom_config.kind,
                    "normal_sigma_mm": sigma,
                    "n_points": int(len(coords)),
                    "normal_valid_fraction": float(np.mean(valid)),
                    "hessian_vs_stable_primary_mean_angle_degrees": float(
                        np.mean(primary_angle[valid])
                    )
                    if np.any(valid)
                    else np.nan,
                    "hessian_vs_stable_primary_median_angle_degrees": float(
                        np.median(primary_angle[valid])
                    )
                    if np.any(valid)
                    else np.nan,
                    "hessian_vs_stable_primary_p95_angle_degrees": float(
                        np.quantile(primary_angle[valid], 0.95)
                    )
                    if np.any(valid)
                    else np.nan,
                    "hessian_mean_perpendicularity_error_degrees": float(
                        np.mean(perpendicularity_error[valid])
                    )
                    if np.any(valid)
                    else np.nan,
                    "hessian_p95_perpendicularity_error_degrees": float(
                        np.quantile(perpendicularity_error[valid], 0.95)
                    )
                    if np.any(valid)
                    else np.nan,
                }
            )

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(
        pd.DataFrame.from_records(frame_rows),
        tables_dir / "frame_summary.tsv",
        overwrite=overwrite,
    )
    write_table(
        pd.concat(comparison_frames, axis=0, ignore_index=True),
        tables_dir / "frame_point_comparison.tsv",
        overwrite=overwrite,
    )
    write_table(
        pd.DataFrame.from_records(normal_rows),
        tables_dir / "hessian_vs_stable_frame.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "normal_sigma_mm": normal_sigmas,
            "reference_axes": [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            "interpretation": (
                "Stable frames are anchored to reference axes projected into the "
                "normal plane and continuity-regularised along ordered skeletons."
            ),
        },
        metadata_dir / "frame_validation_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote frame validation outputs to: {output_root}")
    print(pd.DataFrame.from_records(frame_rows).round(4).to_string(index=False))
    print(pd.DataFrame.from_records(normal_rows).round(4).to_string(index=False))
    return 0


def required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} is missing or not a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
