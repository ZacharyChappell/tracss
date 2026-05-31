"""Validation helpers for TraCSS I/O objects and public-safety checks."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tracss.io.images import ImageMetadata, LoadedImage, assert_same_grid, load_nifti
from tracss.io.manifests import SubjectRecord, TraCSSManifest

DEFAULT_SENSITIVE_PATTERNS = (
    r"/scratch/",
    r"/home/",
    r"/users/",
    r"/mnt/",
    r"[A-Za-z]:\\",
    r"UK\s*Biobank",
    r"\bUKB\b",
    r"password",
    r"passwd",
    r"secret",
    r"api[_-]?key",
    r"credential",
    r"token",
    r"PRIVATE KEY",
)


@dataclass(frozen=True)
class ValidationIssue:
    """One validation issue."""

    severity: str
    location: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Validation report with convenience helpers."""

    issues: tuple[ValidationIssue, ...]

    @property
    def passed(self) -> bool:
        """Return True if no error-level issues are present."""

        return not any(issue.severity == "error" for issue in self.issues)

    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return error-level issues."""

        return tuple(issue for issue in self.issues if issue.severity == "error")

    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return warning-level issues."""

        return tuple(issue for issue in self.issues if issue.severity == "warning")

    def raise_for_errors(self) -> None:
        """Raise a ValueError if the report contains errors."""

        if self.passed:
            return
        messages = "\n".join(
            f"[{issue.severity}] {issue.location}: {issue.message}"
            for issue in self.errors()
        )
        raise ValueError(messages)


def validate_subject_record_images(
    record: SubjectRecord,
    *,
    require_same_grid: bool = True,
    allow_nan: bool = True,
) -> ValidationReport:
    """Validate image existence, loadability, and grid compatibility."""

    issues: list[ValidationIssue] = []
    loaded_metadata: list[ImageMetadata] = []

    image_paths = {
        "reference_image": record.reference_image,
        "mask_image": record.mask_image,
        **{f"scalar:{name}": path for name, path in record.scalar_maps.items()},
    }

    for label, path in image_paths.items():
        try:
            image = load_nifti(path, allow_nan=allow_nan)
            loaded_metadata.append(image.metadata)
        except Exception as exc:  # noqa: BLE001 - report all load failures
            issues.append(
                ValidationIssue(
                    severity="error",
                    location=f"{record.subject_id}:{label}",
                    message=str(exc),
                )
            )

    if require_same_grid and len(loaded_metadata) > 1:
        try:
            assert_same_grid(loaded_metadata)
        except Exception as exc:  # noqa: BLE001
            issues.append(
                ValidationIssue(
                    severity="error",
                    location=record.subject_id,
                    message=f"Image grid mismatch: {exc}",
                )
            )

    return ValidationReport(tuple(issues))


def validate_manifest_images(
    manifest: TraCSSManifest,
    *,
    require_same_grid: bool = True,
    allow_nan: bool = True,
) -> ValidationReport:
    """Validate all image paths referenced by a manifest."""

    issues: list[ValidationIssue] = []
    for record in manifest.records:
        report = validate_subject_record_images(
            record,
            require_same_grid=require_same_grid,
            allow_nan=allow_nan,
        )
        issues.extend(report.issues)
    return ValidationReport(tuple(issues))


def validate_loaded_images_same_grid(
    images: Iterable[LoadedImage | ImageMetadata],
) -> ValidationReport:
    """Return a report for in-memory image-grid compatibility."""

    try:
        assert_same_grid(images)
    except Exception as exc:  # noqa: BLE001
        return ValidationReport(
            (
                ValidationIssue(
                    severity="error",
                    location="loaded_images",
                    message=str(exc),
                ),
            )
        )
    return ValidationReport(())


def scan_paths_for_public_safety(
    paths: Iterable[str | Path],
    *,
    patterns: Iterable[str] = DEFAULT_SENSITIVE_PATTERNS,
) -> ValidationReport:
    """Scan path strings for obvious private-path or secret-like substrings."""

    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    issues: list[ValidationIssue] = []

    for value in paths:
        text = str(value)
        for pattern in compiled:
            if pattern.search(text):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        location=text,
                        message=f"Matched public-safety pattern: {pattern.pattern}",
                    )
                )
                break

    return ValidationReport(tuple(issues))


def scan_manifest_for_public_safety(manifest: TraCSSManifest) -> ValidationReport:
    """Scan manifest paths for obvious private/public-release risks."""

    paths: list[Path] = []
    for record in manifest.records:
        paths.extend(
            [
                record.reference_image,
                record.mask_image,
                *record.scalar_maps.values(),
            ]
        )
        for optional in (
            record.skeleton_image,
            record.normal_i_image,
            record.normal_j_image,
            record.normal_k_image,
        ):
            if optional is not None:
                paths.append(optional)

    return scan_paths_for_public_safety(paths)


def validate_output_directory(path: str | Path, *, create: bool = False) -> Path:
    """Validate or create an output directory."""

    p = Path(path)
    if p.exists() and not p.is_dir():
        raise NotADirectoryError(f"Output path exists but is not a directory: {p}")
    if not p.exists():
        if not create:
            raise FileNotFoundError(f"Output directory does not exist: {p}")
        p.mkdir(parents=True, exist_ok=True)
    return p
