"""Run simple benchmark comparators on synthetic TraCSS cases.

This script computes ROI, centreline-only, voxelwise, and TBSS-like skeleton
ingestion baselines directly from synthetic phantoms.
TBSS-like output here is not FSL TBSS; it is only an ingestion-format smoke-
test using the known synthetic skeleton.
External FSL/TBSS benchmarking should be run separately and then ingested
through ``tracss.benchmarks.tbss``.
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

from tracss.benchmarks import (
    add_benchmark_errors,
    benchmark_expected_table,
    centreline_benchmark_for_maps,
    expected_values_from_profile,
    harmonise_benchmark_tables,
    roi_benchmark_for_maps,
    summarise_benchmark_errors,
    summarise_centreline_benchmark,
    summarise_tbss_table,
    tbss_skeleton_table_from_arrays,
    voxelwise_benchmark_for_maps,
)
from tracss.config import load_config
from tracss.io import write_json, write_table
from tracss.synthetic import make_phantom
from validation.synthetic.scripts.run_synthetic_grid import build_validation_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run benchmark comparators for synthetic TraCSS cases."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = _required_section(config, "synthetic_validation")

    output_root = Path(
        args.output_root
        or section.get("benchmark_output_root")
        or Path(
            section.get("output_root", "validation/synthetic/results/core_validation")
        )
        / "benchmarks"
    )
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)
    if not cases:
        raise ValueError("No cases were produced from synthetic_validation config.")

    benchmark_tables = []
    expected = {}

    for case in cases:
        phantom = make_phantom(case.phantom_config)
        images = {"synthetic_scalar": phantom.scalar}

        roi = roi_benchmark_for_maps(
            images,
            phantom.mask,
            case=case.name,
            roi_name="tract_mask",
        )
        centreline = centreline_benchmark_for_maps(
            images,
            phantom.ground_truth.skeleton_coordinates,
            mask=phantom.mask,
            case=case.name,
        )
        centreline_summary = summarise_centreline_benchmark(centreline)
        voxelwise = voxelwise_benchmark_for_maps(
            images,
            phantom.mask,
            spacing=phantom.spacing,
            smoothing_sigma_mm=0.0,
            case=case.name,
        )

        tbss_like = tbss_skeleton_table_from_arrays(
            phantom.scalar,
            phantom.ground_truth.skeleton_mask,
            case=case.name,
            map_name="synthetic_scalar",
            method_name="synthetic_tbss_like_skeleton_ingestion",
        )
        tbss_summary = summarise_tbss_table(tbss_like)

        benchmark_tables.extend([roi, centreline_summary, voxelwise, tbss_summary])

        if case.phantom_config.profile is not None:
            expected[case.name] = expected_values_from_profile(
                case.phantom_config.profile,
                radius_mm=case.phantom_config.radius_mm,
            )

    combined = harmonise_benchmark_tables(benchmark_tables)
    expected_table = benchmark_expected_table(expected)
    errors = add_benchmark_errors(combined, expected_table)
    error_summary = summarise_benchmark_errors(errors)

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(combined, tables_dir / "benchmark_estimates.tsv", overwrite=overwrite)
    write_table(expected_table, tables_dir / "expected_values.tsv", overwrite=overwrite)
    write_table(errors, tables_dir / "benchmark_errors.tsv", overwrite=overwrite)
    write_table(
        error_summary,
        tables_dir / "benchmark_error_summary.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "n_benchmark_rows": len(combined),
            "note": (
                "synthetic_tbss_like_skeleton_ingestion is not FSL TBSS; it only "
                "tests the TBSS-output ingestion table format on synthetic skeletons."
            ),
        },
        metadata_dir / "benchmark_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote benchmark outputs to: {output_root}")
    print(error_summary.to_string(index=False))
    return 0


def _required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
