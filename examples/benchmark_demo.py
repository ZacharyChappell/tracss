"""Benchmark-comparator demo for TraCSS.

This example compares simple baselines against a synthetic tract phantom:
ROI mean, centreline-only values, voxelwise masked summary, and a TBSS-like
skeleton-table ingestion smoke test.

It does not require private data or FSL.
"""

from __future__ import annotations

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
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder


def main() -> None:
    profile = ScalarProfile(
        kind="linear_radial_decay",
        radius_mm=4.0,
        centre_value=1.0,
        edge_value=0.2,
    )
    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=4.0,
            profile=profile,
        )
    )
    images = {"synthetic_scalar": phantom.scalar}

    roi = roi_benchmark_for_maps(images, phantom.mask, case="demo")
    centreline = centreline_benchmark_for_maps(
        images,
        phantom.ground_truth.skeleton_coordinates,
        mask=phantom.mask,
        case="demo",
    )
    centreline_summary = summarise_centreline_benchmark(centreline)
    voxelwise = voxelwise_benchmark_for_maps(
        images,
        phantom.mask,
        spacing=phantom.spacing,
        case="demo",
    )
    tbss_like = tbss_skeleton_table_from_arrays(
        phantom.scalar,
        phantom.ground_truth.skeleton_mask,
        case="demo",
        map_name="synthetic_scalar",
        method_name="synthetic_tbss_like_skeleton_ingestion",
    )
    tbss_summary = summarise_tbss_table(tbss_like)

    benchmarks = harmonise_benchmark_tables(
        [roi, centreline_summary, voxelwise, tbss_summary]
    )
    expected = benchmark_expected_table(
        {"demo": expected_values_from_profile(profile, radius_mm=4.0)}
    )
    errors = add_benchmark_errors(benchmarks, expected)
    summary = summarise_benchmark_errors(errors)

    print("Benchmark estimates")
    print(benchmarks)
    print("\nBenchmark errors")
    print(errors)
    print("\nError summary")
    print(summary)


if __name__ == "__main__":
    main()
