"""Command-line interface for TraCSS."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tracss import __version__
from tracss.config import (
    example_config,
    group_workflow_config_from_dict,
    load_config,
    subject_workflow_config_from_dict,
    synthetic_validation_cases_from_config,
    synthetic_validation_config_from_dict,
    write_yaml,
)
from tracss.io import (
    read_manifest,
    scan_manifest_for_public_safety,
    validate_manifest_images,
)
from tracss.workflows import (
    run_group_tracss,
    run_subject_tracss,
    run_synthetic_validation,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the TraCSS CLI parser."""

    parser = argparse.ArgumentParser(
        prog="tracss",
        description="TraCSS: tract-centred compressed spatial statistics.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"tracss {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    write_config = subparsers.add_parser(
        "write-example-config",
        help="Write an example YAML configuration.",
    )
    write_config.add_argument(
        "--kind",
        choices=["subject", "group", "synthetic-validation"],
        required=True,
    )
    write_config.add_argument("--output", required=True)
    write_config.add_argument("--overwrite", action="store_true")

    validate_manifest = subparsers.add_parser(
        "validate-manifest",
        help="Validate manifest paths, image grids, and public-safety warnings.",
    )
    validate_manifest.add_argument("--manifest", required=True)
    validate_manifest.add_argument("--no-image-check", action="store_true")
    validate_manifest.add_argument("--allow-warnings", action="store_true")

    run_subject = subparsers.add_parser(
        "run-subject",
        help="Run TraCSS for one subject from a YAML config.",
    )
    run_subject.add_argument("--config", required=True)
    run_subject.add_argument("--subject-index", type=int, default=None)
    run_subject.add_argument("--output-root", default=None)
    run_subject.add_argument("--overwrite", action="store_true")

    run_group = subparsers.add_parser(
        "run-group",
        help="Run TraCSS for all subjects in a manifest from a YAML config.",
    )
    run_group.add_argument("--config", required=True)
    run_group.add_argument("--output-root", default=None)
    run_group.add_argument("--overwrite", action="store_true")

    run_validation = subparsers.add_parser(
        "run-synthetic-validation",
        aliases=["validate-synthetic"],
        help="Run synthetic TraCSS validation from a YAML config.",
    )
    run_validation.add_argument("--config", required=True)
    run_validation.add_argument("--output-root", default=None)
    run_validation.add_argument("--overwrite", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "write-example-config":
            return _cmd_write_example_config(args)
        if args.command == "validate-manifest":
            return _cmd_validate_manifest(args)
        if args.command == "run-subject":
            return _cmd_run_subject(args)
        if args.command == "run-group":
            return _cmd_run_group(args)
        if args.command in {"run-synthetic-validation", "validate-synthetic"}:
            return _cmd_run_synthetic_validation(args)
    except Exception as exc:  # noqa: BLE001
        print(f"tracss: error: {exc}", file=sys.stderr)
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 2


def _cmd_write_example_config(args: argparse.Namespace) -> int:
    payload = example_config(args.kind)
    path = write_yaml(payload, args.output, overwrite=args.overwrite)
    print(f"Wrote example {args.kind} config: {path}")
    return 0


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    manifest = read_manifest(args.manifest, require_exists=True)
    status = 0

    safety = scan_manifest_for_public_safety(manifest)
    if safety.warnings():
        print("Public-safety warnings:")
        for issue in safety.warnings():
            print(f"  [{issue.severity}] {issue.location}: {issue.message}")
        if not args.allow_warnings:
            status = 1

    if not args.no_image_check:
        report = validate_manifest_images(manifest)
        if report.issues:
            print("Image validation issues:")
            for issue in report.issues:
                print(f"  [{issue.severity}] {issue.location}: {issue.message}")
        if not report.passed:
            status = 1

    if status == 0:
        print(
            "Manifest validation passed: "
            f"{len(manifest.records)} subject(s), "
            f"scalar maps={manifest.scalar_map_names()}"
        )

    return status


def _cmd_run_subject(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    subject_section = _required_section(cfg, "subject")

    manifest_path = subject_section.get("manifest")
    if manifest_path is None:
        raise ValueError("subject config requires 'manifest'.")

    subject_index = (
        args.subject_index
        if args.subject_index is not None
        else int(subject_section.get("subject_index", 0))
    )
    output_root = args.output_root or subject_section.get("output_root")
    if output_root is None:
        raise ValueError("subject config requires 'output_root'.")

    overwrite = bool(args.overwrite or subject_section.get("overwrite", False))
    workflow_config = subject_workflow_config_from_dict(
        subject_section.get("subject_config")
    )

    manifest = read_manifest(manifest_path, require_exists=True)
    if subject_index < 0 or subject_index >= len(manifest.records):
        raise ValueError(
            f"subject_index {subject_index} is out of range for "
            f"{len(manifest.records)} subject(s)."
        )

    result = run_subject_tracss(
        manifest.records[subject_index],
        output_root=output_root,
        config=workflow_config,
        overwrite=overwrite,
    )

    print(f"Completed subject: {result.subject_id}")
    if result.output_layout is not None:
        print(f"Output directory: {result.output_layout.subject_dir}")
    print(f"Feature rows: {len(result.feature_table)}")
    print(f"Profile rows: {len(result.profile_table)}")
    print(f"QC passed: {result.qc_report.passed}")
    return 0


def _cmd_run_group(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    group_section = _required_section(cfg, "group")

    manifest_path = group_section.get("manifest")
    if manifest_path is None:
        raise ValueError("group config requires 'manifest'.")

    output_root = args.output_root or group_section.get("output_root")
    if output_root is None:
        raise ValueError("group config requires 'output_root'.")

    overwrite = bool(args.overwrite or group_section.get("overwrite", False))
    workflow_config = group_workflow_config_from_dict(group_section.get("group_config"))
    manifest = read_manifest(manifest_path, require_exists=True)

    result = run_group_tracss(
        manifest,
        output_root=output_root,
        config=workflow_config,
        overwrite=overwrite,
    )

    print(f"Completed group workflow: {len(result.subject_results)} subject(s)")
    print(f"Failures: {len(result.failures)}")
    print(f"Output root: {result.output_root}")
    return 0 if not result.failures else 1


def _cmd_run_synthetic_validation(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    validation_section = _required_section(cfg, "synthetic_validation")

    output_root = args.output_root or validation_section.get("output_root")
    if output_root is None:
        raise ValueError("synthetic_validation config requires 'output_root'.")

    overwrite = bool(args.overwrite or validation_section.get("overwrite", False))
    validation_config = synthetic_validation_config_from_dict(
        validation_section.get("validation_config")
    )
    cases = synthetic_validation_cases_from_config(validation_section)

    result = run_synthetic_validation(
        cases,
        output_root=output_root,
        config=validation_config,
        overwrite=overwrite,
    )

    print(f"Completed synthetic validation: {len(result.case_table)} case(s)")
    print(f"Output root: {Path(output_root)}")
    print(result.case_table.to_string(index=False))
    return 0


def _required_section(config: dict, name: str) -> dict:
    section = config.get(name)
    if section is None:
        raise ValueError(f"Config is missing required section {name!r}.")
    if not isinstance(section, dict):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return section


if __name__ == "__main__":
    raise SystemExit(main())
