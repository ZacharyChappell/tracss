#!/usr/bin/env python3
# ruff: noqa: E501
"""Build Paper 1 inventories, manifests, and readiness notes.

The script does not rerun analyses. It audits outputs already present in:
- validation/synthetic/results/
- validation/synthetic/results/core_validation/benchmarks/
- paper_analyses/paper1_methods_validation/outputs/single_subject_multimodal/

It writes:
- paper/figure_manifest.tsv
- paper/table_manifest.tsv
- paper/tables/paper1_output_inventory.tsv
- paper/tables/paper1_table_inventory.tsv
- paper/tables/paper1_numeric_column_summary.tsv
- paper/paper1_results_readiness.md
- optionally copied figures under paper/figures/auto/
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

TABLE_SUFFIXES = {".tsv", ".csv"}
FIGURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}
METADATA_SUFFIXES = {".json", ".yml", ".yaml", ".txt", ".log"}

PRIVATE_PATTERNS = (
    "/mnt/",
    "/home/",
    "/scratch/",
    "/users/",
    "C:\\",
    "D:\\",
    "UK Biobank",
    "UKB",
    "password",
    "passwd",
    "secret",
    "credential",
    "token",
    "PRIVATE KEY",
)


@dataclass(frozen=True)
class AnalysisRoot:
    analysis_id: str
    description: str
    root: Path
    expected: bool = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create TraCSS Paper 1 readiness outputs."
    )
    parser.add_argument(
        "--copy-figures",
        action="store_true",
        help="Copy discovered figures into paper/figures/auto/ with stable names.",
    )
    parser.add_argument(
        "--allow-private-paths",
        action="store_true",
        help="Do not fail when private-looking paths are detected in paper-facing files.",
    )
    parser.add_argument(
        "--paper-dir",
        default="paper",
        help="Paper directory to update.",
    )
    parser.add_argument(
        "--single-subject-root",
        default="paper_analyses/paper1_methods_validation/outputs/single_subject_multimodal",
        help="Optional real-data demonstration output root.",
    )
    return parser


def analysis_roots(single_subject_root: Path) -> list[AnalysisRoot]:
    return [
        AnalysisRoot(
            "core_validation",
            "Synthetic known-truth feature recovery",
            REPO_ROOT / "validation/synthetic/results/core_validation",
        ),
        AnalysisRoot(
            "benchmarks",
            "Comparator methods: ROI, centreline, voxelwise, TBSS-like summaries",
            REPO_ROOT / "validation/synthetic/results/core_validation/benchmarks",
        ),
        AnalysisRoot(
            "edge_strategy_validation",
            "Edge-detection and edge-feature strategy validation",
            REPO_ROOT / "validation/synthetic/results/edge_strategy_validation",
        ),
        AnalysisRoot(
            "effect_injection_validation",
            "Known-effect injection and group-difference recovery",
            REPO_ROOT / "validation/synthetic/results/effect_injection_validation",
        ),
        AnalysisRoot(
            "geometry_validation",
            "Skeleton, ordering, frame, and normal-vector geometry validation",
            REPO_ROOT / "validation/synthetic/results/geometry_validation",
        ),
        AnalysisRoot(
            "noise_replicates",
            "Noise robustness validation",
            REPO_ROOT / "validation/synthetic/results/noise_replicates",
        ),
        AnalysisRoot(
            "sampling_sensitivity",
            "Sampling-radius and sampling-step sensitivity validation",
            REPO_ROOT / "validation/synthetic/results/sampling_sensitivity",
        ),
        AnalysisRoot(
            "single_subject_multimodal",
            "Private single-subject multimodal real-data demonstration",
            single_subject_root,
            expected=False,
        ),
    ]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def iter_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file())


def classify_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TABLE_SUFFIXES:
        return "table"
    if suffix in FIGURE_SUFFIXES:
        return "figure"
    if suffix in METADATA_SUFFIXES:
        return "metadata"
    return "other"


def count_table_rows(path: Path) -> int | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(
                handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
            )
            rows = list(reader)
    except Exception:
        return None
    return max(len(rows) - 1, 0)


def table_header(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(
                handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
            )
            return next(reader, [])
    except Exception:
        return []


def safe_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def numeric_summary(path: Path, analysis_id: str) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix not in TABLE_SUFFIXES:
        return []

    delimiter = "\t" if suffix == ".tsv" else ","
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            values: dict[str, list[float]] = defaultdict(list)
            for row in reader:
                for column, value in row.items():
                    parsed = safe_float(value)
                    if parsed is not None:
                        values[column].append(parsed)
    except Exception:
        return []

    rows: list[dict[str, str]] = []
    for column, nums in sorted(values.items()):
        if not nums:
            continue
        nums_sorted = sorted(nums)
        mid = len(nums_sorted) // 2
        median = (
            nums_sorted[mid]
            if len(nums_sorted) % 2
            else 0.5 * (nums_sorted[mid - 1] + nums_sorted[mid])
        )
        rows.append(
            {
                "analysis_id": analysis_id,
                "table_path": rel(path),
                "column": column,
                "n": str(len(nums)),
                "mean": f"{sum(nums) / len(nums):.8g}",
                "median": f"{median:.8g}",
                "min": f"{nums_sorted[0]:.8g}",
                "max": f"{nums_sorted[-1]:.8g}",
            }
        )
    return rows


def scan_private_patterns(path: Path) -> list[str]:
    if not path.exists() or path.stat().st_size > 2_000_000:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    hits = [pattern for pattern in PRIVATE_PATTERNS if pattern in text]
    return sorted(set(hits))


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def make_figure_id(analysis_id: str, path: Path) -> str:
    stem = path.stem.lower()
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_")
    return f"fig_{analysis_id}_{cleaned}"


def make_table_id(analysis_id: str, path: Path) -> str:
    stem = path.stem.lower()
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_")
    return f"tab_{analysis_id}_{cleaned}"


def source_script_for(analysis_id: str) -> str:
    mapping = {
        "core_validation": "validation/synthetic/scripts/run_synthetic_grid.py",
        "benchmarks": "validation/benchmarks/scripts/run_synthetic_benchmarks.py",
        "edge_strategy_validation": "validation/synthetic/scripts/run_edge_strategy_validation.py",
        "effect_injection_validation": "validation/synthetic/scripts/run_effect_injection_validation.py",
        "geometry_validation": "validation/synthetic/scripts/run_geometry_validation.py",
        "noise_replicates": "validation/synthetic/scripts/run_noise_replicates.py",
        "sampling_sensitivity": "validation/synthetic/scripts/run_sampling_sensitivity.py",
        "single_subject_multimodal": (
            "paper_analyses/paper1_methods_validation/scripts/"
            "run_single_subject_multimodal.py"
        ),
    }
    return mapping.get(analysis_id, "")


def source_config_for(analysis_id: str) -> str:
    mapping = {
        "core_validation": "validation/synthetic/configs/core_validation.yml",
        "edge_strategy_validation": "validation/synthetic/configs/edge_strategy_validation.yml",
        "effect_injection_validation": "validation/synthetic/configs/effect_injection_validation.yml",
        "geometry_validation": "validation/synthetic/configs/geometry_validation.yml",
        "noise_replicates": "validation/synthetic/configs/noise_replicates.yml",
        "sampling_sensitivity": "validation/synthetic/configs/sampling_sensitivity.yml",
        "single_subject_multimodal": "local/single_subject_multimodal.yml",
    }
    return mapping.get(analysis_id, "")


def copy_figure_to_paper(path: Path, analysis_id: str, paper_dir: Path) -> Path:
    target_dir = paper_dir / "figures" / "auto"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{analysis_id}__{path.name}"
    shutil.copy2(path, target)
    return target


def build_readiness_markdown(
    *,
    roots: list[AnalysisRoot],
    output_rows: list[dict[str, str]],
    figure_rows: list[dict[str, str]],
    table_rows: list[dict[str, str]],
    private_hits: list[dict[str, str]],
) -> str:
    counts_by_analysis: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for row in output_rows:
        counts_by_analysis[row["analysis_id"]][row["file_type"]] += 1

    lines: list[str] = []
    lines.append("# TraCSS Paper 1 readiness report")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This report inventories analysis outputs that are ready to support the "
        "TraCSS methods/validation manuscript."
    )
    lines.append("")
    lines.append("## Analysis status")
    lines.append("")
    lines.append(
        "| Analysis | Expected | Exists | Tables | Figures | Metadata | Other |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for root in roots:
        counts = counts_by_analysis[root.analysis_id]
        exists = "yes" if root.root.exists() else "no"
        lines.append(
            "| "
            f"{root.analysis_id} | "
            f"{'yes' if root.expected else 'optional'} | "
            f"{exists} | "
            f"{counts.get('table', 0)} | "
            f"{counts.get('figure', 0)} | "
            f"{counts.get('metadata', 0)} | "
            f"{counts.get('other', 0)} |"
        )

    lines.append("")
    lines.append("## Manuscript sections")
    lines.append("")
    lines.append(
        "1. Introduction — write from rationale, limitations of voxelwise/TBSS/ROI summaries, and the need for tract-centred profiles."
    )
    lines.append(
        "2. Methods — use the package modules and docs as source material; do not duplicate reusable method code in paper analyses."
    )
    lines.append(
        "3. Synthetic validation — use `core_validation`, `geometry_validation`, `edge_strategy_validation`, `noise_replicates`, and `sampling_sensitivity`."
    )
    lines.append(
        "4. Benchmark comparisons — use the benchmark outputs under `core_validation/benchmarks`."
    )
    lines.append(
        "5. Real-data demonstration — use `single_subject_multimodal` only after the private manifest/config has been generated and the run has completed."
    )
    lines.append(
        "6. Discussion — frame the single-subject case as feasibility/QC/interoperability, not biological inference."
    )
    lines.append("")
    lines.append("## Figure manifest")
    lines.append("")
    lines.append(f"- Figure rows written: {len(figure_rows)}")
    lines.append("- Manifest path: `paper/figure_manifest.tsv`")
    lines.append("")
    lines.append("## Table manifest")
    lines.append("")
    lines.append(f"- Table rows written: {len(table_rows)}")
    lines.append("- Manifest path: `paper/table_manifest.tsv`")
    lines.append("")
    lines.append("## Private-path scan")
    lines.append("")
    if private_hits:
        lines.append(
            "Private-looking strings were found in paper-facing files. Review before committing:"
        )
        lines.append("")
        lines.append("| Path | Patterns |")
        lines.append("|---|---|")
        for hit in private_hits:
            lines.append(f"| `{hit['path']}` | `{hit['patterns']}` |")
    else:
        lines.append(
            "No private-looking strings were detected in the generated paper-facing files."
        )
    lines.append("")
    lines.append("## Immediate writing targets")
    lines.append("")
    lines.append("- `paper/outline.md` — expand into the manuscript skeleton.")
    lines.append(
        "- `paper/paper1_results_readiness.md` — use this report as the results checklist."
    )
    lines.append(
        "- `paper/figure_manifest.tsv` — decide which auto-discovered figures become main, extended-data, or supplement figures."
    )
    lines.append(
        "- `paper/table_manifest.tsv` — decide which tables become main, supplementary, or audit-only."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paper_dir = REPO_ROOT / args.paper_dir
    single_subject_root = REPO_ROOT / args.single_subject_root
    roots = analysis_roots(single_subject_root)

    output_rows: list[dict[str, str]] = []
    figure_rows: list[dict[str, str]] = []
    table_rows: list[dict[str, str]] = []
    numeric_rows: list[dict[str, str]] = []

    for root in roots:
        for path in iter_files(root.root):
            file_type = classify_file(path)
            row_count = count_table_rows(path) if file_type == "table" else None
            columns = table_header(path) if file_type == "table" else []
            output_rows.append(
                {
                    "analysis_id": root.analysis_id,
                    "analysis_description": root.description,
                    "file_type": file_type,
                    "path": rel(path),
                    "size_bytes": str(path.stat().st_size),
                    "row_count": "" if row_count is None else str(row_count),
                    "n_columns": "" if not columns else str(len(columns)),
                }
            )

            if file_type == "figure":
                figure_path = path
                if args.copy_figures:
                    figure_path = copy_figure_to_paper(
                        path, root.analysis_id, paper_dir
                    )

                figure_rows.append(
                    {
                        "figure_id": make_figure_id(root.analysis_id, path),
                        "description": root.description,
                        "source_script": source_script_for(root.analysis_id),
                        "source_config": source_config_for(root.analysis_id),
                        "output_path": rel(figure_path),
                        "status": "candidate",
                    }
                )

            if file_type == "table":
                table_rows.append(
                    {
                        "table_id": make_table_id(root.analysis_id, path),
                        "description": root.description,
                        "source_script": source_script_for(root.analysis_id),
                        "source_config": source_config_for(root.analysis_id),
                        "output_path": rel(path),
                        "status": "candidate",
                    }
                )
                numeric_rows.extend(numeric_summary(path, root.analysis_id))

    write_tsv(
        paper_dir / "tables" / "paper1_output_inventory.tsv",
        output_rows,
        [
            "analysis_id",
            "analysis_description",
            "file_type",
            "path",
            "size_bytes",
            "row_count",
            "n_columns",
        ],
    )
    write_tsv(
        paper_dir / "tables" / "paper1_table_inventory.tsv",
        table_rows,
        [
            "table_id",
            "description",
            "source_script",
            "source_config",
            "output_path",
            "status",
        ],
    )
    write_tsv(
        paper_dir / "tables" / "paper1_numeric_column_summary.tsv",
        numeric_rows,
        ["analysis_id", "table_path", "column", "n", "mean", "median", "min", "max"],
    )
    write_tsv(
        paper_dir / "figure_manifest.tsv",
        figure_rows,
        [
            "figure_id",
            "description",
            "source_script",
            "source_config",
            "output_path",
            "status",
        ],
    )
    write_tsv(
        paper_dir / "table_manifest.tsv",
        table_rows,
        [
            "table_id",
            "description",
            "source_script",
            "source_config",
            "output_path",
            "status",
        ],
    )

    generated_paths = [
        paper_dir / "figure_manifest.tsv",
        paper_dir / "table_manifest.tsv",
        paper_dir / "tables" / "paper1_output_inventory.tsv",
        paper_dir / "tables" / "paper1_table_inventory.tsv",
        paper_dir / "tables" / "paper1_numeric_column_summary.tsv",
    ]
    private_hits: list[dict[str, str]] = []
    for path in generated_paths:
        hits = scan_private_patterns(path)
        if hits:
            private_hits.append({"path": rel(path), "patterns": ", ".join(hits)})

    readiness = build_readiness_markdown(
        roots=roots,
        output_rows=output_rows,
        figure_rows=figure_rows,
        table_rows=table_rows,
        private_hits=private_hits,
    )
    readiness_path = paper_dir / "paper1_results_readiness.md"
    readiness_path.write_text(readiness, encoding="utf-8")

    if private_hits and not args.allow_private_paths:
        print(readiness)
        raise RuntimeError(
            "Private-looking paths detected in generated paper-facing files. "
            "Review them or rerun with --allow-private-paths after inspection."
        )

    print(f"Wrote {rel(readiness_path)}")
    print(f"Wrote {rel(paper_dir / 'figure_manifest.tsv')}")
    print(f"Wrote {rel(paper_dir / 'table_manifest.tsv')}")
    print(f"Candidate figures: {len(figure_rows)}")
    print(f"Candidate tables:  {len(table_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
