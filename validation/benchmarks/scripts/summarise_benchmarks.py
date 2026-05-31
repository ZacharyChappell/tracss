"""Summarise synthetic benchmark comparator outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from tracss.benchmarks import summarise_benchmark_errors
from tracss.io import read_table, write_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarise TraCSS benchmark errors.")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_root)
    out_dir = Path(args.output_dir) if args.output_dir else root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    errors = read_table(root / "tables" / "benchmark_errors.tsv")

    summary_by_method = summarise_benchmark_errors(
        errors,
        groupby=("method", "benchmark_feature"),
    )
    summary_by_case = summarise_benchmark_errors(
        errors,
        groupby=("case", "method", "benchmark_feature"),
    )

    write_table(
        summary_by_method,
        out_dir / "benchmark_error_summary_by_method.tsv",
        overwrite=args.overwrite,
    )
    write_table(
        summary_by_case,
        out_dir / "benchmark_error_summary_by_case.tsv",
        overwrite=args.overwrite,
    )

    print(f"Wrote benchmark summaries to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
