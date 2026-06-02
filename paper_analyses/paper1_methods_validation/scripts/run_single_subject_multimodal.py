"""single-subject multimodal TraCSS demo.

This script is manifest-driven.
It expects already aligned, post-processed scalar maps and
 does not reconstruct diffusion or GRE/QSM maps.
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import yaml

from tracss.config import (
    feature_config_from_dict,
    qc_thresholds_from_dict,
)
from tracss.io import read_manifest, write_json, write_table
from tracss.plotting import (
    plot_feature_along_skeleton,
    plot_profile_samples,
    plot_qc_flag_fractions,
)
from tracss.workflows import SubjectWorkflowConfig, run_subject_tracss


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run private single-subject multimodal TraCSS demo."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--subject-index", type=int, default=0)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Load config and manifest only; do not run TraCSS.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = read_yaml(args.config)

    input_section = required_section(config, "input")
    output_section = required_section(config, "output")
    workflow_section = required_section(config, "workflow")

    manifest_path = input_section["manifest"]

    if args.validate_only:
        try:
            manifest = read_manifest(manifest_path, require_exists=True)
        except FileNotFoundError as exc:
            print(f"Validation failed: {exc}")
            return 1

        print(f"Loaded config: {args.config}")
        print(f"Loaded manifest: {manifest_path}")
        print(f"Scalar maps: {manifest.scalar_map_names()}")
        return 0

    manifest = read_manifest(manifest_path, require_exists=True)

    if args.subject_index < 0 or args.subject_index >= len(manifest.records):
        raise ValueError(
            f"subject-index {args.subject_index} is invalid for "
            f"{len(manifest.records)} manifest row(s)."
        )

    output_root = Path(args.output_root or output_section["root"])
    overwrite = bool(args.overwrite or output_section.get("overwrite", False))

    workflow_config = subject_config_from_section(workflow_section)
    result = run_subject_tracss(
        manifest.records[args.subject_index],
        output_root=output_root,
        config=workflow_config,
        overwrite=overwrite,
    )

    figures_enabled = bool(config.get("figures", {}).get("enabled", True))
    formats = list(config.get("figures", {}).get("formats", ["png"]))
    if figures_enabled:
        make_demo_figures(
            result=result,
            output_dir=output_root / result.subject_id / "figures",
            formats=formats,
            overwrite=overwrite,
        )

    write_table(
        result.feature_table,
        output_root / result.subject_id / "paper_feature_table.tsv",
        overwrite=overwrite,
    )
    write_table(
        result.profile_table,
        output_root / result.subject_id / "paper_profile_table.tsv",
        overwrite=overwrite,
    )
    write_json(
        {
            "analysis": "single_subject_multimodal_demo",
            "subject_id": result.subject_id,
            "n_feature_rows": int(len(result.feature_table)),
            "n_profile_rows": int(len(result.profile_table)),
            "qc_passed": bool(result.qc_report.passed),
            "scalar_maps": sorted(result.feature_table["map_name"].unique().tolist())
            if "map_name" in result.feature_table
            else [],
            "note": (
                "Technical demonstration only. Do not treat as biological evidence or \
                  publish private image-derived outputs without review."
            ),
        },
        output_root / result.subject_id / "single_subject_demo_metadata.json",
        overwrite=overwrite,
    )

    print(f"Wrote single-subject demonstration to: {output_root / result.subject_id}")
    print(f"QC passed: {result.qc_report.passed}")
    return 0


def read_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {p}.")
    return data


def required_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} is missing or not a mapping.")
    return section


def subject_config_from_section(section: dict[str, Any]) -> SubjectWorkflowConfig:
    cfg = dict(section)
    feature_cfg = feature_config_from_dict(cfg.pop("feature_config", None))
    qc_cfg = qc_thresholds_from_dict(cfg.pop("qc_thresholds", None))
    return SubjectWorkflowConfig(
        **cfg,
        feature_config=feature_cfg,
        qc_thresholds=qc_cfg,
    )


def make_demo_figures(
    *,
    result,
    output_dir: Path,
    formats: list[str],
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = []

    if not result.profile_table.empty:
        first_map = str(result.profile_table["map_name"].iloc[0])
        profile_subset = result.profile_table.loc[
            result.profile_table["map_name"] == first_map
        ]
        figures.append(
            (
                f"profile_samples_{first_map}",
                plot_profile_samples(profile_subset, max_profiles=12)[0],
            )
        )

    for feature in ("centre_value", "profile_width_mm", "asymmetry"):
        if feature in result.feature_table.columns:
            for map_name, sub in result.feature_table.groupby("map_name"):
                figures.append(
                    (
                        f"{map_name}_{feature}_along_skeleton",
                        plot_feature_along_skeleton(sub, feature=feature)[0],
                    )
                )

    qc_report = result.qc_report
    if qc_report.skeleton_flag_summary is not None:
        figures.append(
            (
                "qc_skeleton_flag_fractions",
                plot_qc_flag_fractions(qc_report.skeleton_flag_summary)[0],
            )
        )

    for stem, fig in figures:
        for fmt in formats:
            path = output_dir / f"{stem}.{fmt.lower().lstrip('.')}"
            if path.exists() and not overwrite:
                raise FileExistsError(f"Refusing to overwrite figure: {path}")
            fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
