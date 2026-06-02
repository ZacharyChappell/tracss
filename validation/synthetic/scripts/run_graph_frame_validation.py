"""Validate graph-based skeleton segmentation and frame construction."""

from __future__ import annotations

# ruff: noqa: E402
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
from tracss.core import build_graph_segment_frames
from tracss.io import write_json, write_table
from tracss.synthetic import (
    TopologyPhantomConfig,
    add_gaussian_noise,
    make_phantom,
    make_topology_phantom,
    shift_image,
)
from validation.synthetic.scripts.run_synthetic_grid import build_validation_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run graph-frame validation on synthetic skeletons."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    section = required_section(config, "geometry_validation")

    output_root = Path(args.output_root or section["output_root"]) / "graph_frames"
    overwrite = bool(args.overwrite or section.get("overwrite", False))
    output_root.mkdir(parents=True, exist_ok=True)

    cases = build_validation_cases(section)

    summary_rows = []
    segment_frames = []
    frame_frames = []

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

        append_graph_frame_result(
            case_name=case.name,
            phantom_kind=case.phantom_config.kind,
            skeleton_mask=phantom.ground_truth.skeleton_mask,
            spacing=phantom.spacing,
            summary_rows=summary_rows,
            segment_frames=segment_frames,
            frame_frames=frame_frames,
        )

    for case_name, phantom_kind, skeleton_mask, spacing in topology_validation_cases():
        append_graph_frame_result(
            case_name=case_name,
            phantom_kind=phantom_kind,
            skeleton_mask=skeleton_mask,
            spacing=spacing,
            summary_rows=summary_rows,
            segment_frames=segment_frames,
            frame_frames=frame_frames,
            connectivity=6,
        )

    tables_dir = output_root / "tables"
    metadata_dir = output_root / "metadata"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    write_table(
        pd.DataFrame.from_records(summary_rows),
        tables_dir / "graph_frame_summary.tsv",
        overwrite=overwrite,
    )
    write_table(
        pd.concat(segment_frames, axis=0, ignore_index=True),
        tables_dir / "graph_frame_segments.tsv",
        overwrite=overwrite,
    )
    write_table(
        pd.concat(frame_frames, axis=0, ignore_index=True),
        tables_dir / "graph_frame_points.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "source_config": str(Path(args.config)),
            "n_cases": len(cases),
            "interpretation": (
                "Whole skeletons are segmented into unbranched graph paths. "
                "Signed frame axes are built per segment; junction nodes are "
                "excluded from signed sampling by default."
            ),
        },
        metadata_dir / "graph_frame_validation_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote graph-frame validation outputs to: {output_root}")
    print(pd.DataFrame.from_records(summary_rows).round(4).to_string(index=False))
    return 0


def append_graph_frame_result(
    *,
    case_name: str,
    phantom_kind: str,
    skeleton_mask: np.ndarray,
    spacing: tuple[float, float, float],
    summary_rows: list[dict[str, object]],
    segment_frames: list[pd.DataFrame],
    frame_frames: list[pd.DataFrame],
    connectivity: int = 26,
) -> None:
    result = build_graph_segment_frames(
        skeleton_mask,
        spacing=spacing,
        connectivity=connectivity,
        exclude_junction_samples=True,
        min_sample_nodes=2,
        max_twist_degrees=45.0,
    )

    summary_rows.append(
        {
            "case": case_name,
            "phantom_kind": phantom_kind,
            "connectivity": connectivity,
            **result.summary,
        }
    )

    segment_table = result.segment_table.copy()
    segment_table.insert(0, "case", case_name)
    segment_table.insert(1, "phantom_kind", phantom_kind)
    segment_table.insert(2, "connectivity", connectivity)
    segment_frames.append(segment_table)

    frame_table = result.frame_table.copy()
    frame_table.insert(0, "case", case_name)
    frame_table.insert(1, "phantom_kind", phantom_kind)
    frame_table.insert(2, "connectivity", connectivity)
    frame_frames.append(frame_table)


def topology_validation_cases() -> list[
    tuple[str, str, np.ndarray, tuple[float, float, float]]
]:
    """Return topology-rich synthetic skeletons for junction validation."""

    kinds = [
        "topology_line",
        "topology_curve",
        "topology_y_junction",
        "topology_t_junction",
        "topology_plus_junction",
        "topology_x_crossing",
        "topology_parallel",
        "topology_short_branch",
    ]
    out = []
    for kind in kinds:
        phantom = make_topology_phantom(
            TopologyPhantomConfig(kind=kind, shape=(48, 48, 48), radius_mm=4.0)
        )
        out.append(
            (
                kind,
                kind,
                phantom.ground_truth.skeleton_mask,
                phantom.spacing,
            )
        )
    return out


def required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} is missing or not a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
