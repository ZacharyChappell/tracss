"""Run grid-based synthetic TraCSS validation experiments.

This script expands a compact YAML case grid into explicit synthetic validation
cases and then calls the public TraCSS workflow layer. It is intended for
methods-paper validation runs, not for private data processing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from tracss.config import (
    load_config,
    synthetic_validation_case_from_dict,
    synthetic_validation_config_from_dict,
)
from tracss.io import safe_name, write_json, write_table
from tracss.synthetic import PhantomConfig, ScalarProfile
from tracss.workflows import SyntheticValidationCase, run_synthetic_validation


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""

    parser = argparse.ArgumentParser(
        description="Run a TraCSS synthetic-validation case grid."
    )
    parser.add_argument("--config", required=True, help="Validation YAML config.")
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output root from config.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the synthetic validation grid."""

    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    section = _required_section(config, "synthetic_validation")
    output_root = Path(
        args.output_root or section.get("output_root", "outputs/synthetic_validation")
    )
    overwrite = bool(args.overwrite or section.get("overwrite", False))

    validation_config = synthetic_validation_config_from_dict(
        section.get("validation_config")
    )

    cases = build_validation_cases(section)
    if not cases:
        raise ValueError("No validation cases were produced from config.")

    result = run_synthetic_validation(
        cases,
        output_root=output_root,
        config=validation_config,
        overwrite=overwrite,
    )

    manifest = case_manifest(cases)
    write_table(
        manifest,
        output_root / "tables" / "case_manifest.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "cases": [case_to_dict(case) for case in cases],
            "validation_config": asdict(validation_config),
        },
        output_root / "metadata" / "expanded_validation_grid.json",
        overwrite=overwrite,
    )

    print(f"Completed synthetic validation grid: {len(result.case_table)} case(s)")
    print(f"Output root: {output_root}")
    print(result.case_table.to_string(index=False))
    return 0


def build_validation_cases(
    section: dict[str, Any],
) -> tuple[SyntheticValidationCase, ...]:
    """Build explicit validation cases from config section."""

    cases: list[SyntheticValidationCase] = []

    for case_cfg in section.get("cases", []) or []:
        cases.append(synthetic_validation_case_from_dict(case_cfg))

    grid = section.get("case_grid")
    if grid is not None:
        cases.extend(expand_case_grid(grid))

    return tuple(cases)


def expand_case_grid(grid: dict[str, Any]) -> list[SyntheticValidationCase]:
    """Expand compact case-grid YAML into validation cases."""

    phantom_kinds = list(grid.get("phantom_kinds", ["straight_cylinder"]))
    radii_mm = list(grid.get("radii_mm", [5.0]))
    noise_sigma = list(grid.get("noise_sigma", [0.0]))
    shift_voxels = list(grid.get("shift_voxels", [[0.0, 0.0, 0.0]]))
    profiles = list(
        grid.get(
            "profiles",
            [
                {
                    "kind": "linear_radial_decay",
                    "centre_value": 1.0,
                    "edge_value": 0.2,
                }
            ],
        )
    )

    phantom_defaults = dict(grid.get("phantom_defaults", {}))
    if "shape" in phantom_defaults:
        phantom_defaults["shape"] = tuple(phantom_defaults["shape"])
    if "spacing" in phantom_defaults:
        phantom_defaults["spacing"] = tuple(phantom_defaults["spacing"])
    if "centre" in phantom_defaults and phantom_defaults["centre"] is not None:
        phantom_defaults["centre"] = tuple(phantom_defaults["centre"])

    cases: list[SyntheticValidationCase] = []

    for kind in phantom_kinds:
        for radius in radii_mm:
            for profile_cfg in profiles:
                profile = _make_profile(profile_cfg, radius_mm=float(radius))
                for noise in noise_sigma:
                    for shift in shift_voxels:
                        phantom_config = PhantomConfig(
                            **phantom_defaults,
                            kind=kind,
                            radius_mm=float(radius),
                            profile=profile,
                        )
                        name = make_case_name(
                            kind=kind,
                            profile=profile.kind,
                            radius_mm=float(radius),
                            noise_sigma=float(noise),
                            shift_voxels=tuple(float(x) for x in shift),
                        )
                        cases.append(
                            SyntheticValidationCase(
                                name=name,
                                phantom_config=phantom_config,
                                noise_sigma=float(noise),
                                shift_voxels=tuple(float(x) for x in shift),
                                seed=int(grid.get("seed", 12345)),
                            )
                        )

    return cases


def case_manifest(cases: tuple[SyntheticValidationCase, ...]) -> pd.DataFrame:
    """Return one-row-per-case metadata table."""

    rows = []
    for case in cases:
        phantom = case.phantom_config
        profile = phantom.profile
        rows.append(
            {
                "case": case.name,
                "phantom_kind": phantom.kind,
                "shape": "x".join(str(x) for x in phantom.shape),
                "spacing": "x".join(str(x) for x in phantom.spacing),
                "radius_mm": phantom.radius_mm,
                "profile_kind": profile.kind if profile is not None else None,
                "centre_value": profile.centre_value if profile is not None else None,
                "edge_value": profile.edge_value if profile is not None else None,
                "asymmetry": profile.asymmetry if profile is not None else None,
                "noise_sigma": case.noise_sigma,
                "shift_i_vox": case.shift_voxels[0],
                "shift_j_vox": case.shift_voxels[1],
                "shift_k_vox": case.shift_voxels[2],
                "seed": case.seed,
            }
        )
    return pd.DataFrame.from_records(rows)


def case_to_dict(case: SyntheticValidationCase) -> dict[str, Any]:
    """Convert a validation case to JSON-safe metadata."""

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


def make_case_name(
    *,
    kind: str,
    profile: str,
    radius_mm: float,
    noise_sigma: float,
    shift_voxels: tuple[float, float, float],
) -> str:
    """Create a compact safe case name."""

    shift = "_".join(f"{value:g}" for value in shift_voxels)
    raw = f"{kind}__{profile}__r{radius_mm:g}__noise{noise_sigma:g}__shift{shift}"
    return safe_name(raw)


def _make_profile(profile_cfg: dict[str, Any], *, radius_mm: float) -> ScalarProfile:
    cfg = dict(profile_cfg)
    cfg["radius_mm"] = radius_mm
    return ScalarProfile(**cfg)


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
