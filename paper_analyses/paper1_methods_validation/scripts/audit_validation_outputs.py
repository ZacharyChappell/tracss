"""Audit TraCSS paper-1 validation outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOTS = {
    "core": Path("validation/synthetic/results/core_validation"),
    "edge": Path("validation/synthetic/results/edge_strategy_validation"),
    "benchmarks": Path("validation/synthetic/results/core_validation/benchmarks"),
    "effect": Path("validation/synthetic/results/effect_injection_validation"),
    "sampling": Path("validation/synthetic/results/sampling_sensitivity"),
    "noise": Path("validation/synthetic/results/noise_replicates"),
    "graph_frames": Path(
        "validation/synthetic/results/geometry_validation/graph_frames"
    ),
}


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[missing] {path}")
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


def main() -> int:
    print("\n=== TraCSS validation audit ===\n")
    audit_core()
    audit_edge()
    audit_benchmarks()
    audit_effects()
    audit_sampling()
    audit_noise()
    audit_graph_frames()
    print("\nDone.")
    return 0


def audit_core() -> None:
    print("\n--- Core synthetic validation ---")
    table = read_tsv(ROOTS["core"] / "tables" / "case_metrics.tsv")
    if table.empty:
        return

    cols = [
        col
        for col in (
            "centre_mae",
            "left_edge_mae",
            "right_edge_mae",
            "mean_valid_fraction",
            "qc_pass_fraction",
        )
        if col in table.columns
    ]
    print(table[cols].describe().round(4))

    if "centre_mae" in table.columns:
        worst = table.sort_values("centre_mae", ascending=False).head(8)
        display_cols = [
            col for col in ("case", "phantom_kind", *cols) if col in worst.columns
        ]
        print("\nWorst centre recovery cases:")
        print(worst[display_cols].to_string(index=False))


def audit_edge() -> None:
    print("\n--- Edge strategy validation ---")
    table = read_tsv(ROOTS["edge"] / "tables" / "edge_error_summary.tsv")
    if table.empty:
        return

    metrics = [
        col
        for col in (
            "left_edge_offset_mm_mae",
            "right_edge_offset_mm_mae",
            "left_edge_value_mae",
            "right_edge_value_mae",
            "profile_width_mm_mae",
            "asymmetry_mae",
            "qc_pass_fraction",
            "edge_status_ok_fraction",
        )
        if col in table.columns
    ]
    if not metrics:
        print("No recognised edge metrics found.")
        return

    summary = (
        table.groupby("edge_strategy_run", dropna=False)[metrics]
        .mean()
        .reset_index()
        .sort_values(metrics[0])
    )
    print(summary.round(4).to_string(index=False))


def audit_benchmarks() -> None:
    print("\n--- Benchmark comparators ---")
    table = read_tsv(ROOTS["benchmarks"] / "tables" / "benchmark_error_summary.tsv")
    if table.empty:
        return

    cols = [
        col
        for col in (
            "method",
            "benchmark_feature",
            "n",
            "mean_error",
            "mean_absolute_error",
            "median_absolute_error",
            "max_absolute_error",
        )
        if col in table.columns
    ]
    print(
        table[cols]
        .sort_values("mean_absolute_error", na_position="last")
        .round(4)
        .to_string(index=False)
    )


def audit_effects() -> None:
    print("\n--- Known-effect injection: TraCSS features ---")
    table = read_tsv(
        ROOTS["effect"] / "tables" / "effect_feature_group_differences.tsv"
    )
    if table.empty:
        return

    key_features = [
        "centre_value",
        "left_edge_value",
        "right_edge_value",
        "edge_mean",
        "profile_width_mm",
        "asymmetry",
        "centre_to_edge_contrast",
    ]
    sub = table.loc[table["feature"].isin(key_features)].copy()
    cols = [
        "effect_id",
        "feature",
        "control_mean",
        "case_mean",
        "case_minus_control",
    ]
    print(
        sub[cols].sort_values(["effect_id", "feature"]).round(4).to_string(index=False)
    )

    print("\n--- Known-effect injection: benchmark comparators ---")
    bench = read_tsv(
        ROOTS["effect"] / "tables" / "effect_benchmark_group_differences.tsv"
    )
    if bench.empty:
        return

    bench_cols = [
        col
        for col in (
            "effect_id",
            "method",
            "benchmark_feature",
            "feature",
            "control_mean",
            "case_mean",
            "case_minus_control",
        )
        if col in bench.columns
    ]
    print(
        bench[bench_cols]
        .sort_values(["effect_id", "method", "benchmark_feature"])
        .round(4)
        .to_string(index=False)
    )


def audit_sampling() -> None:
    print("\n--- Sampling sensitivity ---")
    table = read_tsv(ROOTS["sampling"] / "tables" / "sampling_summary.tsv")
    if table.empty:
        return

    cols = [
        col
        for col in (
            "sampling_radius_mm",
            "sampling_step_mm",
            "centre_mae",
            "left_edge_mae",
            "right_edge_mae",
            "feature_qc_pass_fraction",
            "feature_mean_valid_fraction",
        )
        if col in table.columns
    ]
    print(table[cols].round(4).to_string(index=False))


def audit_noise() -> None:
    print("\n--- Noise replicates ---")
    table = read_tsv(ROOTS["noise"] / "tables" / "noise_summary.tsv")
    if table.empty:
        return

    cols = [
        col
        for col in (
            "phantom_kind_design",
            "profile_kind_design",
            "noise_sigma_design",
            "centre_mae_mean",
            "left_edge_mae_mean",
            "right_edge_mae_mean",
            "qc_pass_fraction_mean",
        )
        if col in table.columns
    ]
    print(table[cols].round(4).to_string(index=False))


def audit_graph_frames() -> None:
    print("\n--- Geometry validation: graph-frame skeleton segmentation ---")
    table = read_tsv(ROOTS["graph_frames"] / "tables" / "graph_frame_summary.tsv")
    if table.empty:
        return

    cols = [
        col
        for col in (
            "case",
            "phantom_kind",
            "n_graph_nodes",
            "n_graph_edges",
            "n_segments",
            "n_sample_nodes",
            "n_endpoints",
            "n_junctions",
            "has_junctions",
            "sample_fraction",
            "max_segment_twist_degrees",
        )
        if col in table.columns
    ]
    print(table[cols].round(4).to_string(index=False))

    if "n_junctions" in table.columns:
        no_junction_crossings = table.loc[
            table["phantom_kind"].astype(str).str.contains("crossing")
            & (table["n_junctions"] == 0)
        ]
        if not no_junction_crossings.empty:
            print(
                "\nWARNING: crossing-labelled cases have no graph junctions in the "
                "current skeleton support. Add explicit topology phantoms before "
                "claiming crossing/junction validation."
            )


if __name__ == "__main__":
    raise SystemExit(main())
